"""Uploaded videos: processed in the background, one at a time. Every Nth frame is detected and tracked, an annotated
MP4 is written, and the per-class summary counts each tracked defect once."""

import asyncio
import contextlib
import logging
import secrets
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from .config import Settings
from .detection import Detection, DetectorRegistry
from .encoder import Encoder, FfmpegEncoder
from .errors import CapacityExceeded, EncoderError, InvalidMedia, NotFound, PVError
from .imaging import Modality, draw_boxes, fit_within
from .pipeline import FramePipeline, PipelineOptions, caption
from .sources import FrameSource, OpenCVSource
from .tracking import Tracker

logger = logging.getLogger(__name__)


class VideoOptions(PipelineOptions):
    stride: int = Field(2, ge=1, le=30)  # detect on every Nth frame; the frames between reuse the last boxes
    max_seconds: float = Field(30.0, gt=0)  # process at most this much of the video
    min_hits: int = Field(3, ge=1, le=30)  # count a defect only if it was seen in this many processed frames


class ClassSummary(BaseModel):
    cls: str
    frames: int  # processed frames that show it
    max_at_once: int
    unique: int  # tracks with at least min_hits sightings; approximate
    mean_conf: float


class TrackSummary(BaseModel):
    id: int
    cls: str
    first_s: float
    last_s: float
    hits: int
    max_conf: float


class FrameDetections(BaseModel):
    index: int
    time_s: float
    detections: list[Detection]


class VideoResult(BaseModel):
    width: int
    height: int
    source_width: int
    source_height: int
    fps: float
    modality: Modality
    recoloured: bool
    frames_read: int
    frames_processed: int
    duration_s: float
    classes: list[ClassSummary]
    tracks: list[TrackSummary]
    frames: list[FrameDetections]
    annotated: bool
    warnings: list[str]


class JobState(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


FINISHED = (JobState.done, JobState.failed, JobState.cancelled)


class JobInfo(BaseModel):
    id: str
    filename: str
    state: JobState
    progress: float
    error: str | None
    created_at: float
    options: VideoOptions
    result: VideoResult | None = None


class JobCancelled(Exception):
    pass


EncoderFactory = Callable[[Path, int, int, float], Encoder]


def process_video(
    source: FrameSource,
    registry: DetectorRegistry,
    options: VideoOptions,
    *,
    out_path: Path,
    max_side: int = 1280,
    max_seconds: float = 120.0,
    encoder_factory: EncoderFactory = FfmpegEncoder,
    on_progress: Callable[[float], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> VideoResult:
    """Run the whole video. Blocking: call it from a worker thread."""
    fps = source.fps
    limit = int(min(options.max_seconds, max_seconds) * fps)
    if source.frame_count:
        limit = min(limit, source.frame_count)
    limit = max(limit, 1)
    tracker = Tracker(max_gap=5 * options.stride)
    pipeline = FramePipeline(registry, options, tracker=tracker)
    encoder: Encoder | None = None
    warnings: list[str] = []
    frames: list[FrameDetections] = []
    shown: list[Detection] = []
    read, size, source_size, annotated = 0, (0, 0), (0, 0), False
    try:
        for i in range(limit):
            if cancelled():
                raise JobCancelled
            raw = source.read()
            if raw is None:
                break
            frame = fit_within(raw, max_side, even=True)
            if not read:
                source_size, size = (raw.shape[1], raw.shape[0]), (frame.shape[1], frame.shape[0])
                try:
                    encoder = encoder_factory(out_path, size[0], size[1], fps)
                except EncoderError as exc:
                    warnings.append(str(exc))
            read = i + 1
            detect = i % options.stride == 0
            result = pipeline.process(frame, i, detect=detect)
            if detect:
                shown = result.detections
                frames.append(FrameDetections(index=i, time_s=round(i / fps, 3), detections=shown))
            if encoder is not None:
                try:
                    encoder.write(draw_boxes(result.image, ((d.box, d.cls, caption(d)) for d in shown)))
                except EncoderError as exc:
                    warnings.append(str(exc))
                    with contextlib.suppress(EncoderError):
                        encoder.close()
                    encoder = None
            on_progress(read / limit)
    finally:
        if encoder is not None:
            try:
                encoder.close()
                annotated = True
            except EncoderError as exc:
                warnings.append(str(exc))
    if not frames:
        raise InvalidMedia("no frames could be read from this video")
    if not annotated:
        out_path.unlink(missing_ok=True)

    counted = [t for t in tracker.tracks if t.hits >= options.min_hits]
    classes = []
    for name in sorted({d.cls for f in frames for d in f.detections}):
        per_frame = [sum(d.cls == name for d in f.detections) for f in frames]
        confs = [d.conf for f in frames for d in f.detections if d.cls == name]
        classes.append(
            ClassSummary(
                cls=name,
                frames=sum(n > 0 for n in per_frame),
                max_at_once=max(per_frame),
                unique=sum(t.cls == name for t in counted),
                mean_conf=round(sum(confs) / len(confs), 3),
            )
        )
    tracks = [
        TrackSummary(
            id=t.id,
            cls=t.cls,
            first_s=round(t.first / fps, 2),
            last_s=round(t.last / fps, 2),
            hits=t.hits,
            max_conf=round(max(t.confs), 3),
        )
        for t in sorted(counted, key=lambda t: t.first)
    ]
    assert pipeline.modality is not None and pipeline.recoloured is not None  # set by the first processed frame
    return VideoResult(
        width=size[0],
        height=size[1],
        source_width=source_size[0],
        source_height=source_size[1],
        fps=round(fps, 3),
        modality=pipeline.modality,
        recoloured=pipeline.recoloured,
        frames_read=read,
        frames_processed=len(frames),
        duration_s=round(read / fps, 3),
        classes=classes,
        tracks=tracks,
        frames=frames,
        annotated=annotated,
        warnings=warnings,
    )


@dataclass
class VideoJob:
    id: str
    filename: str
    options: VideoOptions
    dir: Path
    state: JobState = JobState.queued
    progress: float = 0.0
    error: str | None = None
    result: VideoResult | None = None
    created_at: float = field(default_factory=time.time)
    cancel: threading.Event = field(default_factory=threading.Event)
    task: asyncio.Task[None] | None = None

    @property
    def input_path(self) -> Path:
        return self.dir / "input"

    @property
    def annotated_path(self) -> Path:
        return self.dir / "annotated.mp4"

    def info(self, *, detail: bool = True) -> JobInfo:
        return JobInfo(
            id=self.id,
            filename=self.filename,
            state=self.state,
            progress=round(self.progress, 3),
            error=self.error,
            created_at=self.created_at,
            options=self.options,
            result=self.result if detail else None,
        )


class JobManager:
    def __init__(
        self,
        registry: DetectorRegistry,
        settings: Settings,
        *,
        source_factory: Callable[[Path], FrameSource] = OpenCVSource.open_file,
        encoder_factory: EncoderFactory = FfmpegEncoder,
    ):
        self._registry, self._settings = registry, settings
        self._source_factory, self._encoder_factory = source_factory, encoder_factory
        self._jobs: dict[str, VideoJob] = {}
        self._gate = asyncio.Semaphore(1)  # one video at a time: the model is the bottleneck
        self._root = settings.work_dir / "jobs"

    def create(self, filename: str, options: VideoOptions) -> VideoJob:
        """Reserve a job and its folder. The caller saves the upload to job.input_path, then calls start()."""
        self._registry.require(options.detector, None if options.modality == "auto" else options.modality)
        if len(self._jobs) >= self._settings.max_jobs:
            finished = sorted((j for j in self._jobs.values() if j.state in FINISHED), key=lambda j: j.created_at)
            if not finished:
                raise CapacityExceeded("too many videos are being processed; try again when one has finished")
            self._discard(finished[0])
        job_id = secrets.token_hex(8)
        job = VideoJob(id=job_id, filename=filename[:200], options=options, dir=self._root / job_id)
        job.dir.mkdir(parents=True, exist_ok=True)
        self._jobs[job_id] = job
        return job

    def start(self, job: VideoJob) -> None:
        job.task = asyncio.create_task(self._run(job))

    def get(self, job_id: str) -> VideoJob:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise NotFound(f"no video job {job_id!r}") from None

    def list(self) -> list[VideoJob]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    async def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        job.cancel.set()
        if job.task is not None:
            await asyncio.wait([job.task])
        self._discard(job)

    async def shutdown(self) -> None:
        for job_id in list(self._jobs):
            await self.delete(job_id)

    def _discard(self, job: VideoJob) -> None:
        self._jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    async def _run(self, job: VideoJob) -> None:
        async with self._gate:
            try:
                if job.cancel.is_set():
                    raise JobCancelled
                job.state = JobState.running
                job.result = await asyncio.to_thread(self._process, job)
                job.state, job.progress = JobState.done, 1.0
            except JobCancelled:
                job.state = JobState.cancelled
            except PVError as exc:
                job.state, job.error = JobState.failed, str(exc)
            except Exception:
                logger.exception("video job %s failed", job.id)
                job.state, job.error = JobState.failed, "internal error while processing the video"
            finally:
                job.input_path.unlink(missing_ok=True)  # the upload is not kept once it has been processed

    def _process(self, job: VideoJob) -> VideoResult:
        source = self._source_factory(job.input_path)
        try:
            return process_video(
                source,
                self._registry,
                job.options,
                out_path=job.annotated_path,
                max_side=self._settings.max_video_side,
                max_seconds=self._settings.max_video_seconds,
                encoder_factory=self._encoder_factory,
                on_progress=lambda p: setattr(job, "progress", p),
                cancelled=job.cancel.is_set,
            )
        finally:
            source.release()
