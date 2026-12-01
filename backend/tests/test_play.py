"""Uploaded videos played as if they were live."""

import asyncio
import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pvinspect import streams
from pvinspect.api import create_app
from pvinspect.config import MIB
from pvinspect.detection import Detection, DetectorRegistry
from pvinspect.errors import CapacityExceeded, SourceError, UnsupportedModality, WeightsMissing
from pvinspect.imaging import decode_image
from pvinspect.streams import FileOptions, StreamManager, StreamState

from .conftest import (
    HOTSPOT,
    FakeBackend,
    FakeSource,
    gray_frame,
    thermal_frame,
    visible_frame,
    wait_until,
    write_video,
)


@pytest.fixture
def play(registry, settings):
    """Starts a video made of the given source; returns the session."""
    opened = []

    def start(source, *, options=None, registry_=None, watched=True, **overrides):
        def factory(path):
            opened.append(path)
            if isinstance(source, Exception):
                raise source
            return source

        config = settings.model_copy(update={"video_max_fps": 1000, **overrides})
        manager = StreamManager(registry_ or registry, config, file_factory=factory)
        session = manager.create_file(options or FileOptions(), "flight.mp4")
        session.input_path.write_bytes(b"the upload")
        session.manager, session.opened = manager, opened
        session.viewer = session.broadcaster.subscribe() if watched else None
        session.start()
        return session

    return start


async def played(session, timeout=10.0):
    await asyncio.wait_for(session._task, timeout)
    return session


def drifting(step=2.0):
    """A backend that sees one hotspot moving to the right, by the frame's own brightness (its number)."""

    def see(frame, call):
        x = float(frame[0, 0, 0]) * step
        return [Detection(box=(x, 10.0, x + 40.0, 50.0), cls="Single Hotspot", conf=0.9)]

    return see


def numbered(count):
    """Frames that carry their number, in a thermal-looking picture."""
    frames = []
    for n in range(count):
        frame = thermal_frame()
        frame[:4, :4] = n
        frames.append(frame)
    return frames


async def collect(subscription):
    return [item async for item in subscription]


# ---- playing -----------------------------------------------------------------------------------------------------


async def test_a_video_plays_at_its_own_speed_and_ends_with_totals(play):
    session = play(FakeSource([thermal_frame()] * 20, fps=50))
    assert session.state == StreamState.starting and session.kind == "file"
    started = time.monotonic()
    frames = await collect(session.viewer)
    took = time.monotonic() - started
    await played(session)

    assert 0.36 <= took < 1.5, "20 frames at 50 fps take 0.4 s, however fast they can be read"
    assert session.state == StreamState.ended and session.frames_in == 20
    numbers = [f.index for f in frames]
    assert numbers == sorted(set(numbers)) and numbers[-1] == 19, "the last frame is always shown"
    assert all(f.time_s == pytest.approx(f.index / 50) for f in frames)
    assert all(f.jpeg[:3] == b"\xff\xd8\xff" for f in frames)

    total = session.summary
    assert (total.fps, total.played_s, total.duration_s, total.frames_read) == (50, 0.4, 0.4, 20)
    assert total.frames_processed == session.frames_processed and total.behind_s < 0.3
    assert (total.modality, total.recoloured) == ("ir", False)
    assert [(c.cls, c.frames, c.max_at_once, c.unique) for c in total.classes] == [
        ("Single Hotspot", session.frames_processed, 1, 1)
    ]
    assert [(t.cls, t.hits, t.max_conf) for t in total.tracks] == [("Single Hotspot", session.frames_processed, 0.9)]
    assert session.info().summary == total


async def test_a_slow_model_skips_frames_but_keeps_the_pace_and_the_count(play, weights_dir):
    see = drifting()

    def slow(frame, call):
        time.sleep(0.1)
        return see(frame, call)

    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, slow))
    started = time.monotonic()
    session = await played(play(FakeSource(numbered(50), fps=50), registry_=registry))
    took = time.monotonic() - started
    assert session.frames_in == 50
    assert 4 <= session.frames_processed <= 14, "about one frame in five"
    assert took < 1.7, "one second of video is over in about one second"
    assert [c.unique for c in session.summary.classes] == [1], "skipped frames must not split the defect"


async def test_loading_the_model_does_not_eat_the_beginning(play, weights_dir):
    def loader(path):
        time.sleep(0.5)  # longer than the whole video
        return FakeBackend(path)

    session = play(FakeSource([thermal_frame()] * 20, fps=50), registry_=DetectorRegistry(weights_dir, loader=loader))
    frames = await collect(session.viewer)
    await played(session)
    assert [f.index for f in frames[:3]] == [0, 1, 2]
    assert session.frames_processed >= 15 and session.summary.behind_s < 0.3


async def test_the_frame_rate_cap_is_the_videos_own_setting(play):
    session = await played(play(FakeSource([thermal_frame()] * 40, fps=100), video_max_fps=20))
    assert session.frames_in == 40
    assert session.frames_processed <= 11, "0.4 s at no more than 20 a second"


@pytest.mark.parametrize("frame_count", [None, 0, 5])
async def test_a_video_longer_than_allowed_is_ended_whatever_length_it_declares(play, frame_count):
    source = FakeSource([thermal_frame()] * 500, fps=100, frame_count=frame_count)
    started = time.monotonic()
    session = await played(play(source, max_play_seconds=0.3))
    assert time.monotonic() - started < 1.5
    assert session.state == StreamState.ended and session.summary.cut_short
    assert session.frames_in <= 31 and session.summary.frames_processed >= 1


async def test_a_video_that_declares_a_huge_frame_rate_and_decodes_slowly_is_ended_by_the_clock(play):
    session = await played(play(FakeSource([thermal_frame()] * 5000, fps=240, delay=0.02), max_play_seconds=0.3))
    assert session.summary.cut_short and session.frames_in < 72, "the position alone would allow 72 frames"


async def test_a_video_within_the_limit_is_not_cut(play):
    session = await played(play(FakeSource([thermal_frame()] * 20, fps=100), max_play_seconds=5))
    assert not session.summary.cut_short and session.frames_in == 20


async def test_the_tracks_of_a_long_video_do_not_pile_up(play, weights_dir, monkeypatch):
    """Something new in every frame: all of it is counted, little of it is kept."""
    monkeypatch.setattr(streams, "MAX_LISTED_TRACKS", 5)

    def always_new(frame, call):
        x = 45.0 * (call % 3)
        return [Detection(box=(x, 10.0, x + 40.0, 50.0), cls="Single Hotspot", conf=0.9)]

    registry = DetectorRegistry(weights_dir, loader=lambda path: FakeBackend(path, always_new))
    session = play(FakeSource([thermal_frame()] * 120, fps=400), registry_=registry, options=FileOptions(min_hits=1))
    session._opened_ = session._opened

    async def opened(source):
        await session._opened_(source)
        session._tracker.max_gap = 1

    session._opened = opened
    await played(session)
    (only,) = session.summary.classes
    assert only.unique == session.frames_processed > 20
    assert len(session.summary.tracks) == 5
    assert len(session._tracker.tracks) <= 4, "what is out of sight is forgotten"


async def test_a_video_that_decodes_too_slowly_says_how_far_it_fell_behind(play):
    session = await played(play(FakeSource([thermal_frame()] * 10, fps=100, delay=0.03)))
    assert session.summary.behind_s > 0.1
    assert session.summary.frames_read == 10


async def test_large_frames_are_scaled_like_those_of_other_videos(play):
    session = play(FakeSource([thermal_frame(641, 481)] * 3, fps=100), max_video_side=320)
    frames = await collect(session.viewer)
    assert {(f.width, f.height) for f in frames} == {(320, 240)}
    assert decode_image(frames[0].jpeg).shape == (240, 320, 3)


async def test_grayscale_thermal_video_is_recoloured_and_the_totals_say_so(play):
    session = await played(play(FakeSource([gray_frame()] * 3, fps=100)))
    assert (session.summary.modality, session.summary.recoloured) == ("ir", True)


async def test_options_reach_the_detector_and_the_totals(play, weights_dir):
    seen = {}

    def once(frame, call):
        return [HOTSPOT] if call == 0 else []

    def loader(path):
        seen[path.stem] = FakeBackend(path, once)
        return seen[path.stem]

    registry = DetectorRegistry(weights_dir, loader=loader)
    options = FileOptions(detector="dmpv-yolo12n", modality="ir", conf=0.4, iou=0.5, min_hits=2)
    source = FakeSource([visible_frame()] * 5, fps=100)
    session = await played(play(source, options=options, registry_=registry))
    assert list(seen) == ["yolo12n_ir"]
    assert seen["yolo12n_ir"].calls[0] == {"shape": (120, 160, 3), "conf": 0.4, "iou": 0.5, "imgsz": 640}
    (only,) = session.summary.classes
    assert (only.frames, only.unique) == (1, 0), "seen once: below min_hits"
    assert session.summary.tracks == []


async def test_a_video_of_unknown_length_is_played_once(play):
    session = await played(play(FakeSource([thermal_frame()] * 4, fps=100, frame_count=0), stream_max_retries=3))
    assert len(session.opened) == 1, "its end is an end, not a dropped connection"
    assert session.state == StreamState.ended and session.duration_s is None
    assert session.summary.duration_s is None and session.summary.frames_read == 4
    assert session.info().last_error is None


# ---- starting and stopping ---------------------------------------------------------------------------------------


async def test_it_waits_for_somebody_to_watch(play):
    session = play(FakeSource([thermal_frame()] * 5, fps=100), watched=False)
    await asyncio.sleep(0.15)
    assert session.frames_in == 0 and session.state == StreamState.starting
    frames = await collect(session.broadcaster.subscribe())
    assert frames[0].index == 0, "the first viewer sees the beginning"
    assert (await played(session)).state == StreamState.ended


async def test_it_starts_without_a_viewer_after_a_while(play, monkeypatch):
    monkeypatch.setattr(streams, "VIEWER_TIMEOUT_S", 0.05)
    session = await played(play(FakeSource([thermal_frame()] * 3, fps=100), watched=False))
    assert session.frames_in == 3


async def test_stopping_half_way_keeps_the_totals_so_far_and_removes_the_upload(play):
    session = play(FakeSource([thermal_frame()] * 2000, fps=50))
    await anext(session.viewer)
    assert session.input_path.exists()
    started = time.monotonic()
    await session.manager.stop(session.id)
    assert time.monotonic() - started < 2
    assert session.state == StreamState.stopped
    assert 1 <= session.summary.frames_processed < 200
    assert session.summary.played_s < session.summary.duration_s == 40
    assert not session.input_path.parent.exists()
    assert session.manager.list() == []


async def test_stopping_while_waiting_for_a_viewer(play):
    session = play(FakeSource([thermal_frame()] * 5), watched=False)
    await asyncio.sleep(0.05)
    started = time.monotonic()
    await session.manager.stop(session.id)
    assert time.monotonic() - started < 1
    assert session.state == StreamState.stopped and session.frames_processed == 0 and session.summary is None


async def test_stopping_before_the_first_picture_does_not_hang(play):
    session = play(FakeSource([thermal_frame()] * 50))
    await session._busy.acquire()  # the first frame cannot be processed yet, and the next one is already waiting
    await asyncio.sleep(0.1)
    session._stop.set()
    session._first_shown.clear()
    session._busy.release()
    await played(session, timeout=3)
    assert session.state == StreamState.stopped


async def test_pacing_gives_way_when_stopped_and_nothing_was_shown(play):
    session = play(FakeSource([]), watched=False)
    session._stop.set()
    await asyncio.wait_for(session._pace(1), 1)  # nobody will ever show frame 0
    await played(session)


async def test_a_video_that_was_never_started_leaves_nothing_behind(registry, settings):
    manager = StreamManager(registry, settings)
    session = manager.create_file(FileOptions(), "x.mp4")
    session.input_path.write_bytes(b"half an upload")
    await manager.stop(session.id)
    assert not session.input_path.parent.exists()


async def test_the_upload_is_removed_once_played_and_shutdown_removes_the_rest(play):
    session = await played(play(FakeSource([thermal_frame()] * 2, fps=100)))
    assert not session.input_path.parent.exists()
    other = play(FakeSource([thermal_frame()] * 500))
    await other.manager.shutdown()
    assert not other.input_path.parent.exists()


# ---- what can go wrong -------------------------------------------------------------------------------------------


async def test_an_unreadable_file_is_an_error_at_once(play):
    session = await played(play(SourceError("the source could not be opened"), stream_max_retries=5))
    assert session.state == StreamState.error and len(session.opened) == 1
    assert session.last_error == "the source could not be opened" and session.summary is None
    assert not session.input_path.parent.exists()


async def test_a_file_without_frames_is_an_error(play):
    session = await played(play(FakeSource([], fps=100, frame_count=10)))
    assert session.state == StreamState.error
    assert session.last_error == "no frames could be read from this video"


async def test_a_model_error_ends_it_with_its_reason(play, weights_dir):
    (weights_dir / "yolov8n_ir.pt").unlink()
    session = await played(play(FakeSource([thermal_frame()] * 3, fps=100)))
    assert session.state == StreamState.error and "yolov8n_ir.pt" in session.last_error
    assert not session.input_path.parent.exists()


async def test_it_needs_a_usable_detector_and_room(registry, settings, tmp_path):
    manager = StreamManager(registry, settings.model_copy(update={"max_streams": 1}))
    with pytest.raises(UnsupportedModality, match="image pairs only"):
        manager.create_file(FileOptions(detector="pair-yolov8n"))
    with pytest.raises(WeightsMissing):
        StreamManager(DetectorRegistry(tmp_path), settings).create_file(FileOptions())
    assert not (settings.work_dir / "streams").exists()
    manager.create_file(FileOptions())
    with pytest.raises(CapacityExceeded):
        manager.create_file(FileOptions())


# ---- over HTTP ---------------------------------------------------------------------------------------------------


def upload(tmp_path, frames, fps=25.0, name="flight.avi"):
    path = write_video(tmp_path / name, frames, fps)
    return {"file": (name, path.read_bytes(), "video/x-msvideo")}


def test_an_uploaded_video_is_watched_like_a_stream(client, tmp_path, settings):
    response = client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 20))
    assert response.status_code == 201
    info = response.json()
    assert (info["kind"], info["name"], info["source"], info["state"]) == ("file", "flight.avi", None, "starting")

    with client.websocket_connect(f"/ws/streams/{info['id']}") as ws:
        assert ws.receive_json()["type"] == "hello"
        frames = []
        while (message := ws.receive_json())["type"] == "frame":
            frames.append(message)
    assert frames and frames[0]["index"] == 0 and frames[0]["time_s"] == 0
    assert frames[0]["duration_s"] == pytest.approx(0.8), "the greeting may come before the file is open"
    assert frames[0]["detections"][0]["cls"] == "Single Hotspot" and frames[0]["detections"][0]["track_id"] == 1
    assert message["type"] == "end" and message["state"] == "ended" and message["error"] is None
    assert message["summary"]["frames_read"] == 20
    assert message["summary"]["duration_s"] == pytest.approx(0.8)
    assert [c["cls"] for c in message["summary"]["classes"]] == ["Single Hotspot"]

    (listed,) = client.get("/api/v1/streams").json()
    assert listed["id"] == info["id"] and listed["summary"] is None, "a listing does not carry everyone's totals"
    again = client.get(f"/api/v1/streams/{info['id']}").json()
    assert again["summary"] == message["summary"], "the totals stay until the stream is removed"
    assert list((settings.work_dir / "streams").iterdir()) == []
    assert client.delete(f"/api/v1/streams/{info['id']}").status_code == 204


def test_the_annotated_pictures_arrive_as_mjpeg(client, tmp_path):
    info = client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 10)).json()
    body = client.get(f"/api/v1/streams/{info['id']}/mjpeg").content  # ends with the video
    parts = [p for p in body.split(b"--frame\r\n") if p]
    assert len(parts) >= 2
    picture = decode_image(parts[0].split(b"\r\n\r\n", 1)[1][:-2])
    assert picture.shape == (120, 160, 3)


def test_the_totals_of_a_stopped_video_still_reach_its_viewer(settings, registry, tmp_path):
    with TestClient(create_app(settings, registry=registry)) as client:
        info = client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 200)).json()
        with client.websocket_connect(f"/ws/streams/{info['id']}") as ws:
            assert ws.receive_json()["type"] == "hello"
            assert ws.receive_json()["type"] == "frame"
            assert client.delete(f"/api/v1/streams/{info['id']}").status_code == 204
            while (message := ws.receive_json())["type"] == "frame":
                pass
        assert message["state"] == "stopped" and message["summary"]["frames_processed"] >= 1
        assert message["summary"]["played_s"] < message["summary"]["duration_s"]


def test_playing_counts_what_processing_counts(client, tmp_path):
    """With time for every frame the two ways of handling a video agree."""
    files = upload(tmp_path, [thermal_frame()] * 12, fps=10)
    info = client.post("/api/v1/streams/file", files=files).json()
    with client.websocket_connect(f"/ws/streams/{info['id']}") as ws:
        while (message := ws.receive_json())["type"] != "end":
            pass
    job = client.post("/api/v1/videos", files=files, data={"options": json.dumps({"stride": 1})}).json()
    result = wait_until(lambda: client.get(f"/api/v1/videos/{job['id']}").json()["result"])
    assert message["summary"]["frames_processed"] == 12
    assert message["summary"]["classes"] == result["classes"]
    assert message["summary"]["tracks"] == result["tracks"]


def test_a_file_that_is_not_a_video_is_refused(client, settings):
    files = {"file": ("x.mp4", b"#EXTM3U\nhttp://example.com", "video/mp4")}
    response = client.post("/api/v1/streams/file", files=files)
    assert response.status_code == 415 and "not a supported video" in response.json()["detail"]
    assert client.get("/api/v1/streams").json() == []


def test_a_video_over_the_limit_is_refused(settings, registry, tmp_path):
    small = settings.model_copy(update={"max_video_bytes": 1000})
    with TestClient(create_app(small, registry=registry)) as client:
        response = client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 5))
        assert response.status_code == 413
        assert client.get("/api/v1/streams").json() == []


def test_the_request_may_be_as_large_as_a_video(client, tmp_path):
    files = upload(tmp_path, [thermal_frame()] * 2)
    name, data, kind = files["file"]
    files = {"file": (name, data + b"\0" * (3 * MIB), kind)}  # more than the limit of other requests
    assert client.post("/api/v1/streams/file", files=files).status_code == 201


@pytest.mark.parametrize(
    ("options", "status", "words"),
    [
        ({"detector": "nope"}, 404, "unknown detector"),
        ({"detector": "pair-yolov8n"}, 422, "image pairs only"),
        ({"min_hits": 0}, 422, "min_hits"),
    ],
)
def test_bad_options_are_explained(client, tmp_path, options, status, words):
    files = upload(tmp_path, [thermal_frame()] * 2)
    response = client.post("/api/v1/streams/file", files=files, data={"options": json.dumps(options)})
    assert response.status_code == status and words in json.dumps(response.json()["detail"])
    assert client.get("/api/v1/streams").json() == []


def test_an_upload_that_cannot_be_saved_leaves_no_stream(settings, registry, tmp_path, monkeypatch):
    def disk_full(*_):
        raise OSError("no space left on device")

    monkeypatch.setattr("pvinspect.api.routes._save", disk_full)
    with TestClient(create_app(settings, registry=registry), raise_server_exceptions=False) as client:
        assert client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 2)).status_code == 500
        assert client.get("/api/v1/streams").json() == []
    assert list((settings.work_dir / "streams").iterdir()) == []


def test_several_videos_can_be_watched_at_once(client, tmp_path):
    ids = [
        client.post("/api/v1/streams/file", files=upload(tmp_path, [thermal_frame()] * 15)).json()["id"]
        for _ in range(3)
    ]
    ends = {}

    def watch(stream_id):
        with client.websocket_connect(f"/ws/streams/{stream_id}") as ws:
            while (message := ws.receive_json())["type"] != "end":
                pass
            ends[stream_id] = message

    threads = [threading.Thread(target=watch, args=(i,)) for i in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert {ends[i]["state"] for i in ids} == {"ended"}
    assert {ends[i]["summary"]["frames_read"] for i in ids} == {15}


def test_fixture_frames_carry_their_number():
    frames = numbered(3)
    assert [int(f[0, 0, 0]) for f in frames] == [0, 1, 2]
    assert isinstance(frames[0], np.ndarray)
