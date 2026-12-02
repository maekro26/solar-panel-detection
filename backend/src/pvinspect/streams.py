"""Live streams.

pull: the service opens a URL (RTSP / RTMP / SRT / HTTP: a drone's video feed, an IP camera, the bundled MediaMTX
      relay) and keeps reading it, reconnecting when it drops.
push: a client sends JPEG frames over a WebSocket (a browser camera, a script next to the drone's ground station).
file: an uploaded video, played at its own speed as if it were live. It ends by itself and then has totals.

Either way each processed frame goes to everyone watching: the annotated picture as MJPEG and the detections as
WebSocket events. Viewers only ever get the newest frame; a slow viewer skips frames instead of piling them up."""

import asyncio
import contextlib
import logging
import secrets
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .config import Settings
from .detection import Detection, DetectorRegistry
from .errors import CapacityExceeded, NotFound, PVError, SourceError
from .imaging import Modality, decode_image, encode_jpeg, fit_within
from .pipeline import FramePipeline, PipelineOptions
from .sources import FrameSource, OpenCVSource, Resolver, redact_url, resolve_host, validate_stream_url
from .summary import ClassCounter, ClassSummary, TrackLog, TrackSummary
from .tracking import Tracker

logger = logging.getLogger(__name__)

_END = object()
STOP_TIMEOUT_S = 15.0
MAX_LISTED_TRACKS = 1000  # of a video played live; all are counted
VIEWER_TIMEOUT_S = 5.0  # a video waits this long for somebody to watch before it starts

StreamKind = Literal["pull", "push", "file"]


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
        self.watched = asyncio.Event()  # somebody has subscribed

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
        self.watched.set()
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


async def _either(*events: asyncio.Event, within: float | None = None) -> None:
    """Until one of them is set, or the time is up."""
    waiting = {asyncio.create_task(event.wait()) for event in events}
    await asyncio.wait(waiting, timeout=within, return_when=asyncio.FIRST_COMPLETED)
    for task in waiting:
        task.cancel()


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
    time_s: float | None = None  # position in the video, and its length (file streams)
    duration_s: float | None = None

    def event(self) -> dict[str, object]:
        return {
            "type": "frame",
            "index": self.index,
            "ts": self.ts,
            "time_s": self.time_s,
            "duration_s": self.duration_s,
            "modality": self.modality,
            "width": self.width,
            "height": self.height,
            "detections": [d.model_dump() for d in self.detections],
        }


class FileOptions(PipelineOptions):
    min_hits: int = Field(3, ge=1, le=30)  # count a defect only if it was seen in this many processed frames


class PlayedSummary(BaseModel):
    """Totals of a video played live, over the frames that were detected."""

    fps: float
    played_s: float
    duration_s: float | None  # None: the file does not say
    frames_read: int
    frames_processed: int
    behind_s: float  # how far playback fell behind real time at worst
    cut_short: bool  # it was longer than this service plays (PV_MAX_PLAY_SECONDS)
    modality: Modality | None
    recoloured: bool
    classes: list[ClassSummary]
    tracks: list[TrackSummary]  # the first MAX_LISTED_TRACKS


class StreamInfo(BaseModel):
    id: str
    kind: StreamKind
    name: str
    source: str | None  # the URL without credentials; None for push and file streams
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
    duration_s: float | None  # file streams, once opened
    summary: PlayedSummary | None  # file streams, once finished


class StreamSession:
    def __init__(
        self,
        *,
        stream_id: str,
        kind: StreamKind,
        name: str,
        source: str | None,
        pipeline: FramePipeline,
        settings: Settings,
        opener: Callable[[], FrameSource] | None = None,
    ):
        self.id, self.kind, self.name, self.source = stream_id, kind, name, source
        self._pipeline, self._settings, self._opener = pipeline, settings, opener
        self.state = StreamState.idle if kind == "push" else StreamState.starting
        self.broadcaster: Broadcaster[StreamFrame] = Broadcaster()
        self.frames_in = self.frames_processed = self.last_detections = 0
        self.last_error: str | None = None
        self.last_frame_at: float | None = None
        self.created_at = time.time()
        self.pushing = False  # an ingest connection is attached
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._busy = asyncio.Lock()  # frames of one stream are processed in order
        self.duration_s: float | None = None
        self.summary: PlayedSummary | None = None

    def info(self, *, detail: bool = True) -> StreamInfo:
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
            duration_s=self.duration_s,
            summary=self.summary if detail else None,
        )

    @property
    def finished(self) -> bool:
        return self.state in FINISHED

    # ---- shared --------------------------------------------------------------------------------------------------

    def _render(self, bgr: np.ndarray, index: int) -> StreamFrame:
        result = self._pipeline.process(bgr, index)
        jpeg = encode_jpeg(result.annotated(), self._settings.jpeg_quality)
        return StreamFrame(index, time.time(), result.modality, bgr.shape[1], bgr.shape[0], result.detections, jpeg)

    def _index(self, number: int) -> int:
        """What a frame is called: how many were processed before it. `number` counts those read from the source."""
        return self.frames_processed

    async def _process(self, bgr: np.ndarray, number: int = 0) -> StreamFrame:
        async with self._busy:
            frame = await asyncio.to_thread(self._render, bgr, self._index(number))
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
        retries = 0 if self.kind == "file" else self._settings.stream_max_retries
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
                    finite = self.kind == "file" or source.frame_count > 0
                    try:
                        await self._opened(source)
                        self.state = StreamState.running
                        if await self._pump(source):
                            failures = 0
                    finally:
                        await asyncio.to_thread(source.release)
                    failures += 1
                    self.last_error = None if finite else "the stream ended or dropped"
                if finite or self._stop.is_set() or failures > retries:
                    break
                self.state = StreamState.reconnecting
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), self._settings.stream_retry_delay_s * min(failures, 5))
            if self._stop.is_set():
                self.state = StreamState.stopped
            else:
                self.state = StreamState.ended if self.frames_processed else StreamState.error
                if self.kind == "file" and not self.frames_processed and not self.last_error:
                    self.last_error = "no frames could be read from this video"
        except PVError as exc:  # the model cannot run (missing weights, wrong input kind): retrying will not help
            self.state, self.last_error = StreamState.error, str(exc)
        except Exception:
            logger.exception("stream %s failed", self.id)
            self.state, self.last_error = StreamState.error, "internal error while processing the stream"
        finally:
            await self._finished()
            self.broadcaster.close()

    async def _opened(self, source: FrameSource) -> None:
        """Before the first frame is read."""

    async def _finished(self) -> None:
        """After the last frame, before viewers are told."""

    async def _pace(self, number: int) -> bool:
        """Called with each frame read, before it is offered for detection. False: that is enough, stop reading."""
        return True

    def _prepare(self, bgr: np.ndarray) -> np.ndarray:
        return bgr

    @property
    def _max_fps(self) -> float:
        return self._settings.stream_max_fps

    async def _pump(self, source: FrameSource) -> bool:
        """Read until the source ends or stop is asked. True if at least one frame was processed.

        Reading and detecting run side by side and only the newest frame is kept: when the model is slower than the
        camera, frames are skipped rather than delayed."""
        newest: list[tuple[int, np.ndarray]] = []
        wake = asyncio.Event()
        done = abort = False

        async def reader() -> None:
            nonlocal done
            try:
                while not (self._stop.is_set() or abort):
                    frame = await asyncio.to_thread(source.read)
                    if frame is None:
                        break
                    number = self.frames_in
                    if not await self._pace(number):
                        break
                    self.frames_in += 1
                    newest[:] = [(number, frame)]
                    wake.set()
            finally:
                done = True
                wake.set()

        task = asyncio.create_task(reader())
        interval = 1.0 / self._max_fps
        processed = False
        try:
            while True:
                await wake.wait()
                wake.clear()
                if newest and not self._stop.is_set():
                    started = time.monotonic()
                    number, frame = newest.pop()
                    await self._process(await asyncio.to_thread(self._prepare, frame), number)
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


class FileSession(StreamSession):
    """An uploaded video played as if it were live: each frame at its time, detection on the newest one. Frames the
    model has no time for are skipped, so what is shown stays at the video's own speed."""

    def __init__(self, *, folder: Path, tracker: Tracker, log: TrackLog, **rest: Any):
        super().__init__(kind="file", source=None, **rest)
        self._folder, self._tracker, self._log = folder, tracker, log
        self._counter = ClassCounter()
        self._fps, self._started, self._behind = 25.0, 0.0, 0.0
        self._cut_short = False
        self._first_shown = asyncio.Event()

    @property
    def input_path(self) -> Path:
        return self._folder / "input"

    def prepare_folder(self) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)

    def discard(self) -> None:
        shutil.rmtree(self._folder, ignore_errors=True)

    @property
    def _max_fps(self) -> float:
        return self._settings.video_max_fps

    def _index(self, number: int) -> int:
        return number  # the place in the video: skipped frames count, for the tracker's speeds and for the time shown

    def _prepare(self, bgr: np.ndarray) -> np.ndarray:
        return fit_within(bgr, self._settings.max_video_side, even=True)

    def _render(self, bgr: np.ndarray, index: int) -> StreamFrame:
        frame = super()._render(bgr, index)
        frame.time_s, frame.duration_s = round(index / self._fps, 3), self.duration_s
        self._counter.add(frame.detections)
        return frame

    async def _opened(self, source: FrameSource) -> None:
        self._fps = source.fps
        self.duration_s = round(source.frame_count / source.fps, 3) if source.frame_count else None
        self._tracker.max_gap = max(self._tracker.max_gap, round(source.fps))  # a second: many frames may be skipped
        await _either(self.broadcaster.watched, self._stop, within=VIEWER_TIMEOUT_S)

    async def _process(self, bgr: np.ndarray, number: int = 0) -> StreamFrame:
        try:
            return await super()._process(bgr, number)
        finally:
            if not self._first_shown.is_set():
                self._started = time.monotonic()
                self._first_shown.set()

    async def _pace(self, number: int) -> bool:
        if number == 0:
            return True
        # The clock starts with the first picture: loading the model takes seconds, and the video must not run away.
        await _either(self._first_shown, self._stop)
        # Neither the frame rate nor the length a file declares is to be trusted: the position and the clock both count.
        limit, played = self._settings.max_play_seconds, time.monotonic() - self._started
        if number / self._fps >= limit or played >= limit:
            self._cut_short = True
            return False
        ahead = self._started + number / self._fps - time.monotonic()
        if ahead > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), ahead)
        else:
            self._behind = max(self._behind, -ahead)
        return True

    async def _finished(self) -> None:
        await asyncio.to_thread(self.discard)  # the upload is not kept once it has been played
        for track in self._tracker.tracks:  # those still in sight at the end
            self._log.add(track)
        if self.frames_processed:
            self.summary = PlayedSummary(
                fps=round(self._fps, 3),
                played_s=round(self.frames_in / self._fps, 3),
                duration_s=self.duration_s,
                frames_read=self.frames_in,
                frames_processed=self.frames_processed,
                behind_s=round(self._behind, 2),
                cut_short=self._cut_short,
                modality=self._pipeline.modality,
                recoloured=bool(self._pipeline.recoloured),
                classes=self._counter.classes(self._log),
                tracks=self._log.summaries(self._fps),
            )

    async def stop(self) -> None:
        await super().stop()
        await asyncio.to_thread(self.discard)  # also when it was never started


class StreamManager:
    def __init__(
        self,
        registry: DetectorRegistry,
        settings: Settings,
        *,
        source_factory: Callable[[str], FrameSource] | None = None,
        file_factory: Callable[[Path], FrameSource] = OpenCVSource.open_file,
        resolver: Resolver | None = None,
    ):
        self._registry, self._settings = registry, settings
        self._source_factory = source_factory or (lambda url: OpenCVSource.open_url(url, settings))
        self._file_factory = file_factory
        self._resolver = resolver or resolve_host
        self._sessions: dict[str, StreamSession] = {}

    def create_pull(self, url: str, options: PipelineOptions, name: str | None = None) -> StreamSession:
        url = validate_stream_url(url, self._settings, resolver=self._resolver)
        factory = self._source_factory
        self._reserve(options)
        session = self._add(
            StreamSession(
                kind="pull",
                source=redact_url(url),
                opener=lambda: factory(url),
                pipeline=self._endless(options),
                **self._common("pull", name),
            )
        )
        session.start()
        return session

    def create_push(self, options: PipelineOptions, name: str | None = None) -> StreamSession:
        self._reserve(options)
        pipeline = self._endless(options)
        return self._add(StreamSession(kind="push", source=None, pipeline=pipeline, **self._common("push", name)))

    def create_file(self, options: FileOptions, name: str | None = None) -> FileSession:
        """Reserve a stream and its folder. The caller saves the upload to session.input_path, then calls start()."""
        self._reserve(options)
        common = self._common("file", name)
        folder = self._settings.work_dir / "streams" / common["stream_id"]
        log = TrackLog(options.min_hits, MAX_LISTED_TRACKS)
        tracker = Tracker(retain=False, on_forget=log.add)  # a long video must not grow with every track it shows
        session = FileSession(
            folder=folder,
            tracker=tracker,
            log=log,
            opener=lambda: self._file_factory(folder / "input"),
            pipeline=FramePipeline(self._registry, options, tracker=tracker),
            **common,
        )
        session.prepare_folder()
        self._add(session)
        return session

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

    def _reserve(self, options: PipelineOptions) -> None:
        self._registry.require(options.detector, None if options.modality == "auto" else options.modality)
        if len(self._sessions) >= self._settings.max_streams:
            finished = sorted((s for s in self._sessions.values() if s.finished), key=lambda s: s.created_at)
            if not finished:
                raise CapacityExceeded(f"{self._settings.max_streams} streams are already open; stop one first")
            del self._sessions[finished[0].id]

    def _endless(self, options: PipelineOptions) -> FramePipeline:
        # Tracks are forgotten once stale: a stream has no end, so nothing may grow with it.
        return FramePipeline(self._registry, options, tracker=Tracker(retain=False))

    def _common(self, kind: StreamKind, name: str | None) -> dict[str, Any]:
        stream_id = secrets.token_hex(8)
        label = (name or "").strip()[:80] or f"{kind}-{stream_id[:4]}"
        return {"stream_id": stream_id, "name": label, "settings": self._settings}

    def _add[S: StreamSession](self, session: S) -> S:
        self._sessions[session.id] = session
        return session
