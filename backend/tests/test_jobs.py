import asyncio
import threading

import numpy as np
import pytest

from pvinspect.detection import Detection, DetectorRegistry
from pvinspect.errors import CapacityExceeded, EncoderError, InvalidMedia, NotFound, SourceError, UnknownDetector
from pvinspect.jobs import JobCancelled, JobManager, JobState, VideoOptions, process_video

from .conftest import FakeBackend, FakeSource, gray_frame, thermal_frame


class RecordingEncoder:
    """Keeps the frames instead of encoding them. `fail_on` makes one step fail like a broken ffmpeg would."""

    def __init__(self, path, width, height, fps, *, fail_on=None):
        if fail_on == "open":
            raise EncoderError("ffmpeg is not installed, so no annotated video was written")
        self.path, self.size, self.fps, self.fail_on = path, (width, height), fps, fail_on
        self.frames, self.closed = [], False
        path.write_bytes(b"video")

    def write(self, bgr):
        if self.fail_on == "write" and len(self.frames) == 2:
            raise EncoderError("ffmpeg stopped while the annotated video was being written")
        self.frames.append(bgr)

    def close(self):
        self.closed = True
        if self.fail_on == "close":
            raise EncoderError("ffmpeg failed: disk full")


def recording(encoders, **kwargs):
    def factory(path, width, height, fps):
        encoders.append(RecordingEncoder(path, width, height, fps, **kwargs))
        return encoders[-1]

    return factory


def run(registry, tmp_path, frames=None, options=None, encoders=None, **kwargs):
    source = kwargs.pop("source", None) or FakeSource(frames if frames is not None else [thermal_frame()] * 10)
    return process_video(
        source,
        registry,
        options or VideoOptions(),
        out_path=tmp_path / "annotated.mp4",
        encoder_factory=kwargs.pop("encoder_factory", recording(encoders if encoders is not None else [])),
        **kwargs,
    )


# ---- one video, start to end -------------------------------------------------------------------------------------


def test_every_nth_frame_is_detected_and_every_frame_is_written(registry, backends, tmp_path):
    encoders, progress = [], []
    result = run(registry, tmp_path, encoders=encoders, on_progress=progress.append)
    assert (result.frames_read, result.frames_processed) == (10, 5)
    assert [f.index for f in result.frames] == [0, 2, 4, 6, 8]
    assert result.frames[1].time_s == 0.2
    assert len(backends["yolov8n_ir"].calls) == 5, "the model runs on the processed frames only"
    assert len(encoders[0].frames) == 10 and encoders[0].closed
    assert not np.array_equal(encoders[0].frames[1], thermal_frame()), "frames in between carry the last boxes"
    assert (result.width, result.height, result.fps, result.duration_s) == (160, 120, 10.0, 1.0)
    assert (result.modality, result.recoloured, result.annotated, result.warnings) == ("ir", False, True, [])
    assert progress[-1] == 1.0 and progress == sorted(progress)


def test_the_summary_counts_a_tracked_defect_once(registry, tmp_path):
    result = run(registry, tmp_path, options=VideoOptions(show_all=True, min_hits=3))
    by_class = {c.cls: c for c in result.classes}
    assert set(by_class) == {"Single Hotspot", "Bird Droppings"}
    hotspot = by_class["Single Hotspot"]
    assert (hotspot.frames, hotspot.max_at_once, hotspot.unique, hotspot.mean_conf) == (5, 1, 1, 0.9)
    assert [(t.cls, t.hits, t.first_s, t.last_s, t.max_conf) for t in result.tracks] == [
        ("Bird Droppings", 5, 0.0, 0.8, 0.8),
        ("Single Hotspot", 5, 0.0, 0.8, 0.9),
    ]
    assert {d.track_id for f in result.frames for d in f.detections} == {1, 2}


def test_a_defect_seen_too_rarely_is_not_counted_as_unique(weights_dir, tmp_path):
    blip = Detection(box=(100, 60, 130, 90), cls="Large-area Hotspot", conf=0.6)

    def detections(frame, call):
        return [blip] if call == 0 else []

    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, detections))
    result = run(registry, tmp_path, options=VideoOptions(stride=1, min_hits=3))
    (summary,) = result.classes
    assert (summary.cls, summary.frames, summary.unique) == ("Large-area Hotspot", 1, 0)
    assert result.tracks == []


def test_a_video_without_detections_has_an_empty_summary(weights_dir, tmp_path):
    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, []))
    result = run(registry, tmp_path)
    assert result.classes == [] and result.tracks == []
    assert result.frames_processed == 5


def test_large_frames_are_scaled_down_to_even_sides(registry, tmp_path):
    encoders = []
    result = run(registry, tmp_path, frames=[thermal_frame(401, 301)] * 2, encoders=encoders, max_side=200)
    assert (result.source_width, result.source_height) == (401, 301)
    assert (result.width, result.height) == (200, 150)
    assert encoders[0].size == (200, 150)


def test_grayscale_thermal_video_is_recoloured(registry, tmp_path):
    encoders = []
    result = run(registry, tmp_path, frames=[gray_frame()] * 2, encoders=encoders)
    assert (result.modality, result.recoloured) == ("ir", True)
    assert np.ptp(encoders[0].frames[1], axis=2).max() > 50, "the written video shows the colour picture"


@pytest.mark.parametrize(
    ("options", "limits", "expected"),
    [
        (VideoOptions(max_seconds=0.5), {}, 5),  # the caller's limit
        (VideoOptions(max_seconds=30), {"max_seconds": 0.3}, 3),  # the server's limit wins
    ],
)
def test_only_the_first_seconds_are_processed(registry, tmp_path, options, limits, expected):
    source = FakeSource([thermal_frame()] * 10, frame_count=0)
    assert run(registry, tmp_path, source=source, options=options, **limits).frames_read == expected


def test_a_source_that_ends_early_is_fine(registry, tmp_path):
    source = FakeSource([thermal_frame()] * 3, frame_count=50)  # the header promised more frames than there are
    assert run(registry, tmp_path, source=source).frames_read == 3


def test_a_video_with_no_readable_frame_is_refused(registry, tmp_path):
    with pytest.raises(InvalidMedia, match="no frames"):
        run(registry, tmp_path, frames=[])


def test_cancelling_stops_at_the_next_frame_and_closes_the_encoder(registry, tmp_path):
    encoders, seen = [], []
    with pytest.raises(JobCancelled):
        run(registry, tmp_path, encoders=encoders, on_progress=seen.append, cancelled=lambda: len(seen) >= 3)
    assert len(seen) == 3
    assert encoders[0].closed


@pytest.mark.parametrize(
    ("fail_on", "warning", "frames_written"),
    [
        ("open", "ffmpeg is not installed", None),
        ("write", "ffmpeg stopped", 2),
        ("close", "disk full", 10),
    ],
)
def test_a_broken_encoder_costs_the_annotated_video_but_not_the_detections(
    registry, tmp_path, fail_on, warning, frames_written
):
    encoders = []
    result = run(registry, tmp_path, encoders=encoders, encoder_factory=recording(encoders, fail_on=fail_on))
    assert result.frames_processed == 5
    assert not result.annotated
    assert len(result.warnings) == 1 and warning in result.warnings[0]
    assert not (tmp_path / "annotated.mp4").exists(), "a half-written file must not be left behind"
    if frames_written is not None:
        assert len(encoders[0].frames) == frames_written


# ---- the manager -------------------------------------------------------------------------------------------------


@pytest.fixture
def manager(registry, settings):
    def make(source_factory=lambda path: FakeSource([thermal_frame()] * 4), **overrides):
        return JobManager(
            registry,
            settings.model_copy(update=overrides),
            source_factory=source_factory,
            encoder_factory=recording([]),
        )

    return make


async def finished(job):
    await asyncio.wait_for(job.task, 10)
    return job


def submit(manager, name="clip.mp4", options=None):
    job = manager.create(name, options or VideoOptions())
    job.input_path.write_bytes(b"upload")
    manager.start(job)
    return job


async def test_a_job_runs_to_done_and_the_upload_is_not_kept(manager):
    jobs = manager()
    job = submit(jobs)
    assert job.info().state == JobState.queued
    await finished(job)
    info = job.info()
    assert (info.state, info.progress, info.error) == (JobState.done, 1.0, None)
    assert info.result.frames_read == 4
    assert job.annotated_path.exists()
    assert not job.input_path.exists()
    assert job.info(detail=False).result is None
    assert jobs.get(job.id) is job
    await jobs.shutdown()
    assert not job.dir.exists()


async def test_the_source_is_released_after_processing(manager):
    sources = []

    def factory(path):
        sources.append(FakeSource([thermal_frame()] * 2))
        return sources[-1]

    jobs = manager(factory)
    await finished(submit(jobs))
    assert sources[0].released


async def test_a_video_that_cannot_be_opened_fails_with_its_reason(manager):
    def factory(path):
        raise SourceError("the source could not be opened")

    job = await finished(submit(manager(factory)))
    assert (job.state, job.error) == (JobState.failed, "the source could not be opened")
    assert not job.input_path.exists()


async def test_an_unexpected_error_fails_the_job_without_leaking_details(manager):
    def factory(path):
        raise RuntimeError("/secret/path exploded")

    job = await finished(submit(manager(factory)))
    assert (job.state, job.error) == (JobState.failed, "internal error while processing the video")


async def test_jobs_run_one_at_a_time_and_a_queued_job_can_be_cancelled(manager):
    gate = threading.Event()
    jobs = manager(lambda path: FakeSource([thermal_frame()] * 2, gate=gate))
    first, second = submit(jobs, "a.mp4"), submit(jobs, "b.mp4")
    await asyncio.sleep(0.05)
    assert (first.state, second.state) == (JobState.running, JobState.queued)
    deleting = asyncio.create_task(jobs.delete(second.id))
    await asyncio.sleep(0.01)
    gate.set()
    await deleting
    await finished(first)
    assert first.state == JobState.done
    assert second.state == JobState.cancelled
    assert [j.id for j in jobs.list()] == [first.id]
    with pytest.raises(NotFound):
        jobs.get(second.id)


async def test_deleting_a_running_job_cancels_it(manager):
    gate = threading.Event()
    jobs = manager(lambda path: FakeSource([thermal_frame()] * 50, gate=gate))
    job = submit(jobs)
    await asyncio.sleep(0.05)
    deleting = asyncio.create_task(jobs.delete(job.id))
    await asyncio.sleep(0.01)
    gate.set()
    await deleting
    assert job.state == JobState.cancelled
    assert not job.dir.exists()


async def test_when_full_the_oldest_finished_job_makes_room(manager):
    jobs = manager(max_jobs=2)
    first = await finished(submit(jobs, "a.mp4"))
    second = await finished(submit(jobs, "b.mp4"))
    third = submit(jobs, "c.mp4")
    assert {j.id for j in jobs.list()} == {second.id, third.id}
    assert not first.dir.exists()
    await finished(third)


async def test_when_full_of_unfinished_jobs_new_ones_are_refused(manager):
    gate = threading.Event()
    jobs = manager(lambda path: FakeSource([thermal_frame()], gate=gate), max_jobs=1)
    job = submit(jobs)
    with pytest.raises(CapacityExceeded):
        jobs.create("b.mp4", VideoOptions())
    gate.set()
    await finished(job)


async def test_jobs_are_listed_newest_first_and_names_are_capped(manager):
    jobs = manager()
    first = await finished(submit(jobs, "a" * 500))
    await asyncio.sleep(0.01)
    second = await finished(submit(jobs, "b.mp4"))
    assert [j.id for j in jobs.list()] == [second.id, first.id]
    assert len(first.filename) == 200


async def test_a_job_for_an_unknown_detector_is_refused_before_anything_is_stored(manager, settings):
    jobs = manager()
    with pytest.raises(UnknownDetector):
        jobs.create("a.mp4", VideoOptions(detector="nope"))
    assert jobs.list() == []
    assert not (settings.work_dir / "jobs").exists()
