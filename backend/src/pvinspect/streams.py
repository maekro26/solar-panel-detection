"""Live streams.

pull: the service opens a URL (RTSP / RTMP / SRT / HTTP: a drone's video feed, an IP camera, the bundled MediaMTX
      relay) and keeps reading it, reconnecting when it drops.
push: a client sends JPEG frames over a WebSocket (a browser camera, a script next to the drone's ground station).

Either way each processed frame goes to everyone watching: the annotated picture as MJPEG and the detections as
WebSocket events. Viewers only ever get the newest frame; a slow viewer skips frames instead of piling them up."""

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .config import Settings
from .detection import Detection, DetectorRegistry
from .errors import CapacityExceeded, NotFound, PVError, SourceError
from .imaging import Modality, decode_image, encode_jpeg
from .pipeline import FramePipeline, PipelineOptions
from .sources import FrameSource, OpenCVSource, Resolver, redact_url, resolve_host, validate_stream_url
from .tracking import Tracker

logger = logging.getLogger(__name__)

_END = object()
STOP_TIMEOUT_S = 15.0


class Subscription[T]:
    """One viewer's place in a Broadcaster. Registered from the moment it is made; close() it when done."""

    def __init__(self, queues: "set[asyncio.Queue[object]]") -> None:
        self._queue: asyncio.Queue[object] = asyncio.Queue(maxsize=1)
        self._queues = queues

    def __aiter__(self) -> "Subscription[T]":
        return self

    async def __anext__(self) -> T:
        item = await self._queue.get()
        if item is _END:
            self.close()
            _offer(self._queue, _END)  # stay ended if asked again
            raise StopAsyncIteration
        return item  # type: ignore[return-value]

    def close(self) -> None:
        self._queues.discard(self._queue)


class Broadcaster[T]:
    """Newest-value fan-out on one event loop: a slow viewer skips frames instead of queueing them."""

    def __init__(self) -> None:
        self._queues: set[asyncio.Queue[object]] = set()
        self._closed = False

    @property
    def subscribers(self) -> int:
        return len(self._queues)

    def publish(self, item: T) -> None:
        for queue in self._queues:
            _offer(queue, item)

    def close(self) -> None:
        """Ends every subscription, now and later."""
        self._closed = True
        for queue in self._queues:
            _offer(queue, _END)

    def subscribe(self) -> Subscription[T]:
        subscription: Subscription[T] = Subscription(self._queues)
        if self._closed:
            _offer(subscription._queue, _END)
        else:
            self._queues.add(subscription._queue)
        return subscription


def _offer(queue: asyncio.Queue[object], item: object) -> None:
    """Put, replacing whatever was still waiting."""
    with contextlib.suppress(asyncio.QueueEmpty):
        queue.get_nowait()
    queue.put_nowait(item)


class StreamState(StrEnum):
    starting = "starting"
    running = "running"
    reconnecting = "reconnecting"
    idle = "idle"  # a push stream with nobody sending
    ended = "ended"
    error = "error"
    stopped = "stopped"


FINISHED = (StreamState.ended, StreamState.error, StreamState.stopped)


@dataclass
class StreamFrame:
    index: int
    ts: float
    modality: Modality
    width: int
    height: int
    detections: list[Detection]
    jpeg: bytes  # the annotated frame

    def event(self) -> dict[str, object]:
        return {
            "type": "frame",
            "index": self.index,
            "ts": self.ts,
            "modality": self.modality,
            "width": self.width,
            "height": self.height,
            "detections": [d.model_dump() for d in self.detections],
        }


class StreamInfo(BaseModel):
    id: str
    kind: Literal["pull", "push"]
    name: str
    source: str | None  # the URL without credentials; None for push streams
    state: StreamState
    options: PipelineOptions
    modality: Modality | None
    frames_in: int
    frames_processed: int
    last_detections: int
    last_error: str | None
    created_at: float
    last_frame_at: float | None
    viewers: int


class StreamSession:
    def __init__(
        self,
        *,
        stream_id: str,
        kind: Literal["pull", "push"],
        name: str,
        source: str | None,
        pipeline: FramePipeline,
        settings: Settings,
        opener: Callable[[], FrameSource] | None = None,
    ):
        self.id, self.kind, self.name, self.source = stream_id, kind, name, source
        self._pipeline, self._settings, self._opener = pipeline, settings, opener
        self.state = StreamState.starting if kind == "pull" else StreamState.idle
        self.broadcaster: Broadcaster[StreamFrame] = Broadcaster()
        self.frames_in = self.frames_processed = self.last_detections = 0
        self.last_error: str | None = None
        self.last_frame_at: float | None = None
        self.created_at = time.time()
        self.pushing = False  # an ingest connection is attached
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._busy = asyncio.Lock()  # frames of one stream are processed in order

    def info(self) -> StreamInfo:
        return StreamInfo(
            id=self.id,
            kind=self.kind,
            name=self.name,
            source=self.source,
            state=self.state,
            options=self._pipeline.options,
            modality=self._pipeline.modality,
            frames_in=self.frames_in,
            frames_processed=self.frames_processed,
            last_detections=self.last_detections,
            last_error=self.last_error,
            created_at=self.created_at,
            last_frame_at=self.last_frame_at,
            viewers=self.broadcaster.subscribers,
        )

    @property
    def finished(self) -> bool:
        return self.state in FINISHED

    # ---- shared --------------------------------------------------------------------------------------------------

    def _render(self, bgr: np.ndarray, index: int) -> StreamFrame:
        result = self._pipeline.process(bgr, index)
        jpeg = encode_jpeg(result.annotated(), self._settings.jpeg_quality)
        return StreamFrame(index, time.time(), result.modality, bgr.shape[1], bgr.shape[0], result.detections, jpeg)

    async def _process(self, bgr: np.ndarray) -> StreamFrame:
        async with self._busy:
            frame = await asyncio.to_thread(self._render, bgr, self.frames_processed)
            self.frames_processed += 1
            self.last_frame_at, self.last_detections = frame.ts, len(frame.detections)
            self.broadcaster.publish(frame)
            return frame

    # ---- push ----------------------------------------------------------------------------------------------------

    async def submit(self, data: bytes) -> StreamFrame:
        """One pushed frame (an encoded image) -> its result."""
        if self.finished:
            raise SourceError("this stream has been stopped")
        bgr = await asyncio.to_thread(decode_image, data, max_side=self._settings.max_video_side)
        self.frames_in += 1
        self.state = StreamState.running
        return await self._process(bgr)

    def attach(self) -> None:
        self.pushing = True

    def detach(self) -> None:
        self.pushing = False
        if not self.finished:
            self.state = StreamState.idle

    # ---- pull ----------------------------------------------------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        assert self._opener is not None
        failures = 0
        try:
            while not self._stop.is_set():
                finite = False
                try:
                    source = await asyncio.to_thread(self._opener)
                except SourceError as exc:
                    failures += 1
                    self.last_error = str(exc)
                else:
                    self.state, finite = StreamState.running, source.frame_count > 0
                    try:
                        if await self._pump(source):
                            failures = 0
                    finally:
                        await asyncio.to_thread(source.release)
                    failures += 1
                    self.last_error = None if finite else "the stream ended or dropped"
                if finite or self._stop.is_set() or failures > self._settings.stream_max_retries:
                    break
                self.state = StreamState.reconnecting
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), self._settings.stream_retry_delay_s * min(failures, 5))
            if self._stop.is_set():
                self.state = StreamState.stopped
            else:
                self.state = StreamState.ended if self.frames_processed else StreamState.error
        except PVError as exc:  # the model cannot run (missing weights, wrong input kind): retrying will not help
            self.state, self.last_error = StreamState.error, str(exc)
        except Exception:
            logger.exception("stream %s failed", self.id)
            self.state, self.last_error = StreamState.error, "internal error while processing the stream"
        finally:
            self.broadcaster.close()

    async def _pump(self, source: FrameSource) -> bool:
        """Read until the source ends or stop is asked. True if at least one frame was processed.

        Reading and detecting run side by side and only the newest frame is kept: when the model is slower than the
        camera, frames are skipped rather than delayed."""
        newest: list[np.ndarray] = []
        wake = asyncio.Event()
        done = abort = False

        async def reader() -> None:
            nonlocal done
            try:
                while not (self._stop.is_set() or abort):
                    frame = await asyncio.to_thread(source.read)
                    if frame is None:
                        break
                    self.frames_in += 1
                    newest[:] = [frame]
                    wake.set()
            finally:
                done = True
                wake.set()

        task = asyncio.create_task(reader())
        interval = 1.0 / self._settings.stream_max_fps
        processed = False
        try:
            while True:
                await wake.wait()
                wake.clear()
                if newest and not self._stop.is_set():
                    started = time.monotonic()
                    await self._process(newest.pop())
                    processed = True
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._stop.wait(), max(interval - (time.monotonic() - started), 0))
                    if newest:
                        wake.set()
                if done and (not newest or self._stop.is_set()):
                    return processed
        finally:
            abort = True
            await task

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            # A read that is stuck in FFmpeg cannot be interrupted; it ends at the read timeout. Do not wait longer.
            await asyncio.wait([self._task], timeout=STOP_TIMEOUT_S)
        self.state = StreamState.stopped
        self.broadcaster.close()


class StreamManager:
    def __init__(
        self,
        registry: DetectorRegistry,
        settings: Settings,
        *,
        source_factory: Callable[[str], FrameSource] | None = None,
        resolver: Resolver | None = None,
    ):
        self._registry, self._settings = registry, settings
        self._source_factory = source_factory or (lambda url: OpenCVSource.open_url(url, settings))
        self._resolver = resolver or resolve_host
        self._sessions: dict[str, StreamSession] = {}

    def create_pull(self, url: str, options: PipelineOptions, name: str | None = None) -> StreamSession:
        url = validate_stream_url(url, self._settings, resolver=self._resolver)
        factory = self._source_factory
        session = self._new("pull", options, name, redact_url(url), lambda: factory(url))
        session.start()
        return session

    def create_push(self, options: PipelineOptions, name: str | None = None) -> StreamSession:
        return self._new("push", options, name, None, None)

    def get(self, stream_id: str) -> StreamSession:
        try:
            return self._sessions[stream_id]
        except KeyError:
            raise NotFound(f"no stream {stream_id!r}") from None

    def list(self) -> list[StreamSession]:
        return sorted(self._sessions.values(), key=lambda s: s.created_at, reverse=True)

    async def stop(self, stream_id: str) -> None:
        session = self.get(stream_id)
        del self._sessions[stream_id]
        await session.stop()

    async def shutdown(self) -> None:
        for stream_id in list(self._sessions):
            await self.stop(stream_id)

    def _new(
        self,
        kind: Literal["pull", "push"],
        options: PipelineOptions,
        name: str | None,
        source: str | None,
        opener: Callable[[], FrameSource] | None,
    ) -> StreamSession:
        self._registry.require(options.detector, None if options.modality == "auto" else options.modality)
        if len(self._sessions) >= self._settings.max_streams:
            finished = sorted((s for s in self._sessions.values() if s.finished), key=lambda s: s.created_at)
            if not finished:
                raise CapacityExceeded(f"{self._settings.max_streams} streams are already open; stop one first")
            del self._sessions[finished[0].id]
        stream_id = secrets.token_hex(8)
        # Tracks are forgotten once stale: a stream has no end, so nothing may grow with it.
        pipeline = FramePipeline(self._registry, options, tracker=Tracker(retain=False))
        session = StreamSession(
            stream_id=stream_id,
            kind=kind,
            name=(name or "").strip()[:80] or f"{kind}-{stream_id[:4]}",
            source=source,
            pipeline=pipeline,
            settings=self._settings,
            opener=opener,
        )
        self._sessions[stream_id] = session
        return session
