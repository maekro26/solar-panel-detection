import asyncio
import time

import pytest

from pvinspect.detection import DetectorRegistry
from pvinspect.errors import (
    CapacityExceeded,
    InvalidMedia,
    InvalidSource,
    NotFound,
    SourceError,
    UnknownDetector,
    WeightsMissing,
)
from pvinspect.imaging import decode_image
from pvinspect.pipeline import PipelineOptions
from pvinspect.streams import Broadcaster, StreamManager, StreamState

from .conftest import FakeBackend, FakeSource, jpeg, thermal_frame, visible_frame

URL = "rtsp://203.0.113.7:8554/drone1"


async def ended(session, timeout=10.0):
    await asyncio.wait_for(session._task, timeout)
    return session


async def collect(subscription):
    return [item async for item in subscription]


# ---- broadcaster -------------------------------------------------------------------------------------------------


async def test_subscribers_get_what_is_published_until_close():
    hub: Broadcaster[int] = Broadcaster()
    a, b = hub.subscribe(), hub.subscribe()
    assert hub.subscribers == 2
    reading = asyncio.gather(collect(a), collect(b))
    for value in (1, 2, 3):
        hub.publish(value)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    hub.close()
    assert await reading == [[1, 2, 3], [1, 2, 3]]
    assert hub.subscribers == 0


async def test_a_slow_subscriber_gets_only_the_newest_value():
    hub: Broadcaster[int] = Broadcaster()
    subscription = hub.subscribe()
    for value in range(5):
        hub.publish(value)
    assert await anext(subscription) == 4


async def test_subscribing_after_close_ends_at_once():
    hub: Broadcaster[int] = Broadcaster()
    hub.close()
    subscription = hub.subscribe()
    assert await collect(subscription) == []
    assert await collect(subscription) == [], "asking an ended subscription again must not hang"
    assert hub.subscribers == 0


async def test_a_closed_subscription_no_longer_counts():
    hub: Broadcaster[int] = Broadcaster()
    subscription = hub.subscribe()
    subscription.close()
    hub.publish(1)
    assert hub.subscribers == 0


# ---- helpers -----------------------------------------------------------------------------------------------------


@pytest.fixture
def make_manager(registry, settings):
    def make(sources=None, registry_=None, **overrides):
        """`sources`: what each successive open returns: a FakeSource, or an exception to raise."""
        opened = []
        queue = list(sources or [])

        def factory(url):
            opened.append(url)
            item = queue.pop(0) if queue else SourceError("the source could not be opened")
            if isinstance(item, Exception):
                raise item
            return item

        manager = StreamManager(
            registry_ or registry,
            settings.model_copy(update=overrides),
            source_factory=factory,
            resolver=lambda host: ["203.0.113.7"],
        )
        manager.opened = opened
        return manager

    return make


def live(frames, **kwargs):
    """A source that does not know its length, like a camera."""
    return FakeSource(frames, frame_count=0, **kwargs)


# ---- push streams ------------------------------------------------------------------------------------------------


async def test_a_pushed_frame_is_detected_and_published(make_manager):
    session = make_manager().create_push(PipelineOptions(), "ground station")
    assert (session.kind, session.state, session.name, session.source) == (
        "push",
        StreamState.idle,
        "ground station",
        None,
    )
    viewer = session.broadcaster.subscribe()
    session.attach()
    frame = await session.submit(jpeg(thermal_frame()))
    assert [d.cls for d in frame.detections] == ["Single Hotspot"]
    assert frame.detections[0].track_id == 1
    assert (frame.index, frame.modality, frame.width, frame.height) == (0, "ir", 160, 120)
    assert decode_image(frame.jpeg).shape == (120, 160, 3)
    assert await anext(viewer) is frame
    second = await session.submit(jpeg(thermal_frame()))
    assert second.index == 1 and second.detections[0].track_id == 1, "the same defect keeps its track id"
    info = session.info()
    assert (info.state, info.frames_in, info.frames_processed, info.last_detections) == (StreamState.running, 2, 2, 1)
    assert info.modality == "ir" and info.viewers == 1 and info.last_frame_at is not None
    assert frame.event()["detections"][0]["cls"] == "Single Hotspot"
    session.detach()
    assert session.state == StreamState.idle and not session.pushing


async def test_a_pushed_frame_that_is_not_an_image_is_refused(make_manager):
    session = make_manager().create_push(PipelineOptions())
    with pytest.raises(InvalidMedia):
        await session.submit(b"definitely not a jpeg")
    assert session.frames_in == 0


async def test_large_pushed_frames_are_scaled_down(make_manager):
    session = make_manager(max_video_side=100).create_push(PipelineOptions())
    frame = await session.submit(jpeg(thermal_frame(400, 200)))
    assert (frame.width, frame.height) == (100, 50)


async def test_a_stopped_push_stream_takes_no_more_frames(make_manager):
    manager = make_manager()
    session = manager.create_push(PipelineOptions())
    viewer = session.broadcaster.subscribe()
    await manager.stop(session.id)
    assert session.state == StreamState.stopped
    assert await collect(viewer) == []
    with pytest.raises(SourceError, match="stopped"):
        await session.submit(jpeg(thermal_frame()))
    session.detach()
    assert session.state == StreamState.stopped, "detaching must not revive a stopped stream"


# ---- pull streams ------------------------------------------------------------------------------------------------


async def test_a_pull_stream_reads_until_the_source_ends(make_manager):
    source = live([thermal_frame()] * 5, delay=0.01)
    manager = make_manager([source])
    session = manager.create_pull(URL, PipelineOptions(), None)
    assert session.state == StreamState.starting
    assert session.source == URL
    viewer = asyncio.create_task(collect(session.broadcaster.subscribe()))
    await ended(session)
    frames = await viewer
    assert session.state == StreamState.ended
    assert session.frames_in == 5
    assert 1 <= session.frames_processed <= 5
    assert [f.index for f in frames] == list(range(len(frames)))
    assert all(f.jpeg[:3] == b"\xff\xd8\xff" for f in frames)
    assert source.released
    assert manager.opened == [URL]
    assert session.info().last_error == "the stream ended or dropped"


async def test_credentials_never_show_in_the_stream_description(make_manager):
    manager = make_manager([live([thermal_frame()])])
    session = manager.create_pull("rtsp://admin:hunter2@203.0.113.7/live?token=abc", PipelineOptions())
    assert session.source == "rtsp://***@203.0.113.7/live"
    assert manager.opened == [] or "hunter2" in manager.opened[0], "the real URL is what gets opened"
    await ended(session)
    assert "hunter2" not in session.info().model_dump_json()


async def test_a_file_like_source_ends_without_reconnecting(make_manager):
    source = FakeSource([thermal_frame()] * 3)  # knows its frame count: a recording, not a camera
    manager = make_manager([source, live([thermal_frame()])], stream_max_retries=3)
    session = await ended(manager.create_pull(URL, PipelineOptions()))
    assert (session.state, session.last_error) == (StreamState.ended, None)
    assert len(manager.opened) == 1


async def test_a_dropped_stream_is_reopened(make_manager):
    sources = [SourceError("the source could not be opened"), live([thermal_frame()] * 2), live([thermal_frame()] * 2)]
    manager = make_manager(sources, stream_max_retries=1)
    session = await ended(manager.create_pull(URL, PipelineOptions()))
    # One retry after each failure: the failed open is retried and works; each drop is followed by one reopen; the
    # reopen after the second drop fails, and that was the one retry.
    assert len(manager.opened) == 4
    assert session.state == StreamState.ended
    assert session.frames_in == 4
    assert all(s.released for s in sources[1:])


async def test_a_stream_that_never_opens_ends_in_error(make_manager):
    manager = make_manager([], stream_max_retries=2)
    session = manager.create_pull(URL, PipelineOptions())
    viewer = asyncio.create_task(collect(session.broadcaster.subscribe()))
    await ended(session)
    assert (session.state, session.last_error) == (StreamState.error, "the source could not be opened")
    assert len(manager.opened) == 3
    assert await viewer == [], "viewers are let go when the stream gives up"


async def test_a_model_error_ends_the_stream_with_its_reason(make_manager):
    # A thermal picture on the close-up detector: no retry can fix that.
    manager = make_manager([live([thermal_frame()] * 3)], stream_max_retries=5)
    session = await ended(manager.create_pull(URL, PipelineOptions(detector="closeup-yolov8n")))
    assert session.state == StreamState.error
    assert "visible-light input only" in session.last_error
    assert len(manager.opened) == 1


async def test_an_unexpected_error_ends_the_stream_without_leaking_details(make_manager, weights_dir):
    def explode(frame, call):
        raise RuntimeError("/secret/path exploded")

    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, explode))
    session = await ended(
        make_manager([live([thermal_frame()])], registry_=registry).create_pull(URL, PipelineOptions())
    )
    assert (session.state, session.last_error) == (StreamState.error, "internal error while processing the stream")


async def test_stopping_a_pull_stream(make_manager):
    source = live([thermal_frame()] * 1000, delay=0.005)  # five seconds of camera: the stop must cut it short
    manager = make_manager([source])
    session = manager.create_pull(URL, PipelineOptions())
    while session.frames_processed < 2:
        await asyncio.sleep(0.005)
    await manager.stop(session.id)
    assert session.state == StreamState.stopped
    assert source.released
    assert session.frames_in < 1000
    with pytest.raises(NotFound):
        manager.get(session.id)


async def test_stopping_while_waiting_to_reconnect_is_immediate(make_manager):
    manager = make_manager([], stream_max_retries=50, stream_retry_delay_s=30)
    session = manager.create_pull(URL, PipelineOptions())
    while session.state != StreamState.reconnecting:
        await asyncio.sleep(0.005)
    started = time.monotonic()
    await manager.stop(session.id)
    assert time.monotonic() - started < 2
    assert session.state == StreamState.stopped


async def test_when_the_model_is_slower_than_the_camera_frames_are_skipped(make_manager, weights_dir):
    def slow(frame, call):
        time.sleep(0.03)
        return []

    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, slow))
    manager = make_manager([live([thermal_frame()] * 40, delay=0.002)], registry_=registry)
    session = await ended(manager.create_pull(URL, PipelineOptions()))
    assert session.frames_in == 40
    assert 1 <= session.frames_processed < 20, "old frames must be dropped, not queued"


async def test_the_frame_rate_cap_holds_processing_back(make_manager):
    manager = make_manager([live([thermal_frame()] * 30, delay=0.005)], stream_max_fps=20)
    session = await ended(manager.create_pull(URL, PipelineOptions()))
    assert session.frames_in == 30
    assert session.frames_processed <= 6, "about 0.15 s of video at no more than 20 frames a second"


# ---- the manager -------------------------------------------------------------------------------------------------


async def test_urls_are_checked_before_anything_is_opened(make_manager):
    manager = make_manager([live([thermal_frame()])])
    for url in ("file:///etc/passwd", "http://169.254.169.254/latest/meta-data/"):
        with pytest.raises(InvalidSource):
            manager.create_pull(url, PipelineOptions())
    assert manager.list() == [] and manager.opened == []


async def test_streams_need_a_usable_detector(make_manager, tmp_path):
    manager = make_manager()
    with pytest.raises(UnknownDetector):
        manager.create_push(PipelineOptions(detector="nope"))
    with pytest.raises(WeightsMissing):
        make_manager(registry_=DetectorRegistry(tmp_path)).create_push(PipelineOptions())
    assert manager.list() == []


async def test_names_default_and_are_trimmed(make_manager):
    manager = make_manager()
    unnamed = manager.create_push(PipelineOptions(), "   ")
    assert unnamed.name == f"push-{unnamed.id[:4]}"
    assert len(manager.create_push(PipelineOptions(), "x" * 200).name) == 80


async def test_streams_are_listed_newest_first(make_manager):
    manager = make_manager()
    first = manager.create_push(PipelineOptions())
    await asyncio.sleep(0.01)
    second = manager.create_push(PipelineOptions())
    assert [s.id for s in manager.list()] == [second.id, first.id]
    assert manager.get(first.id) is first


async def test_when_full_a_finished_stream_makes_room_and_running_ones_do_not(make_manager):
    manager = make_manager([FakeSource([visible_frame()])], max_streams=2)
    done = await ended(manager.create_pull(URL, PipelineOptions()))
    kept = manager.create_push(PipelineOptions())
    newer = manager.create_push(PipelineOptions())
    assert {s.id for s in manager.list()} == {kept.id, newer.id}
    with pytest.raises(NotFound):
        manager.get(done.id)
    with pytest.raises(CapacityExceeded, match="2 streams are already open"):
        manager.create_push(PipelineOptions())


async def test_shutdown_stops_everything(make_manager):
    manager = make_manager([live([thermal_frame()] * 1000, delay=0.005)])
    pull, push = manager.create_pull(URL, PipelineOptions()), manager.create_push(PipelineOptions())
    await asyncio.sleep(0.05)
    await manager.shutdown()
    assert manager.list() == []
    assert (pull.state, push.state) == (StreamState.stopped, StreamState.stopped)
