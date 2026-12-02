import numpy as np
import pytest

from pvinspect.detection import Detection, DetectorRegistry
from pvinspect.pipeline import FramePipeline, PipelineOptions, caption
from pvinspect.tracking import Tracker, iou_matrix

from .conftest import FakeBackend, gray_frame, thermal_frame, visible_frame


def det(x1, y1, x2, y2, cls="Single Hotspot", conf=0.9):
    return Detection(box=(x1, y1, x2, y2), cls=cls, conf=conf)


# ---- overlap -----------------------------------------------------------------------------------------------------


def test_iou_matrix_values():
    m = iou_matrix([(0, 0, 10, 10)], [(0, 0, 10, 10), (20, 20, 30, 30), (5, 0, 15, 10)])
    assert m.shape == (1, 3)
    assert m[0] == pytest.approx([1.0, 0.0, 1 / 3], abs=1e-6)


def test_iou_matrix_handles_no_boxes():
    assert iou_matrix([], [(0, 0, 1, 1)]).shape == (0, 1)
    assert iou_matrix([(0, 0, 1, 1)], []).shape == (1, 0)


# ---- tracker -----------------------------------------------------------------------------------------------------


def test_a_box_that_stays_keeps_its_id():
    tracker = Tracker()
    assert tracker.update(0, [det(10, 10, 50, 50)]) == [1]
    assert tracker.update(1, [det(11, 10, 51, 50, conf=0.7)]) == [1]
    (track,) = tracker.tracks
    assert track.hits == 2
    assert track.max_conf == 0.9
    assert (track.first, track.last) == (0, 1)


def test_new_objects_get_new_ids_and_classes_do_not_mix():
    tracker = Tracker()
    ids = tracker.update(0, [det(10, 10, 50, 50), det(10, 10, 50, 50, cls="Bird Droppings"), det(200, 200, 240, 240)])
    assert sorted(ids) == [1, 2, 3]
    again = tracker.update(1, [det(200, 200, 240, 240), det(10, 10, 50, 50, cls="Bird Droppings"), det(10, 10, 50, 50)])
    assert again == [ids[2], ids[1], ids[0]]


def test_a_moving_box_is_followed_by_its_speed():
    tracker = Tracker(max_gap=10)
    for frame, x in [(0, 0), (1, 10), (2, 20)]:
        assert tracker.update(frame, [det(x, 0, x + 30, 30)]) == [1]
    # Four frames later it is at x=60: no overlap with where it was last seen (20..50), so only the predicted
    # position (the smoothed speed is 7.5 px a frame, which puts it at 50..80) can match it.
    assert tracker.update(6, [det(60, 0, 90, 30)]) == [1]


def test_a_box_far_away_starts_a_new_track():
    tracker = Tracker()
    assert tracker.update(0, [det(0, 0, 30, 30)]) == [1]
    assert tracker.update(1, [det(300, 300, 330, 330)]) == [2]


def test_a_track_not_seen_for_too_long_is_not_resumed():
    tracker = Tracker(max_gap=3)
    assert tracker.update(0, [det(0, 0, 30, 30)]) == [1]
    assert tracker.update(4, [det(0, 0, 30, 30)]) == [2]
    assert len(tracker.tracks) == 2, "with retain (the default) old tracks stay for the summary"


def test_without_retain_stale_tracks_are_forgotten():
    forgotten = []
    tracker = Tracker(max_gap=3, retain=False, on_forget=forgotten.append)
    for frame in range(0, 100, 5):
        tracker.update(frame, [det(0, 0, 30, 30)])
    assert len(tracker.tracks) <= 2
    assert tracker.tracks[-1].id == 20, "ids keep counting even though old tracks are dropped"
    gone_or_here = [t.id for t in forgotten] + [t.id for t in tracker.tracks]
    assert sorted(gone_or_here) == list(range(1, 21)), "each track is reported once when it goes"


def test_update_with_nothing_detected():
    assert Tracker().update(0, []) == []


# ---- pipeline ----------------------------------------------------------------------------------------------------


def test_auto_picks_thermal_weights_for_a_thermal_frame(registry, backends):
    result = FramePipeline(registry, PipelineOptions()).process(thermal_frame())
    assert (result.modality, result.recoloured) == ("ir", False)
    assert [d.cls for d in result.detections] == ["Single Hotspot"]
    assert list(backends) == ["yolov8n_ir"]


def test_auto_picks_visible_weights_for_a_visible_frame(registry, backends):
    result = FramePipeline(registry, PipelineOptions()).process(visible_frame())
    assert (result.modality, result.recoloured) == ("rgb", False)
    assert [d.cls for d in result.detections] == ["Bird Droppings"]


def test_grayscale_thermal_is_recoloured_before_the_model_sees_it(weights_dir):
    seen = []

    def loader(path):
        return FakeBackend(path, lambda frame, _: seen.append(frame) or [])

    frame = gray_frame()
    result = FramePipeline(DetectorRegistry(weights_dir, loader=loader), PipelineOptions()).process(frame)
    assert (result.modality, result.recoloured) == ("ir", True)
    assert not np.array_equal(seen[0], frame)
    assert np.array_equal(seen[0], result.image)
    assert np.ptp(seen[0], axis=2).max() > 50, "the model must get a colour picture"


def test_an_explicit_input_kind_overrides_the_guess(registry, backends):
    result = FramePipeline(registry, PipelineOptions(modality="rgb")).process(thermal_frame())
    assert result.modality == "rgb"
    assert list(backends) == ["yolov8n_rgb"]


def test_the_input_kind_is_decided_once_per_pipeline(registry, backends):
    pipeline = FramePipeline(registry, PipelineOptions())
    pipeline.process(thermal_frame())
    result = pipeline.process(visible_frame())
    assert result.modality == "ir", "a stream must not flip between models on one odd frame"
    assert list(backends) == ["yolov8n_ir"]


def test_frames_are_numbered_and_tracked(registry):
    pipeline = FramePipeline(registry, PipelineOptions(show_all=True), tracker=Tracker())
    first, second = pipeline.process(thermal_frame()), pipeline.process(thermal_frame())
    assert (first.index, second.index) == (0, 1)
    assert [d.track_id for d in first.detections] == [d.track_id for d in second.detections]
    assert sorted(d.track_id for d in second.detections) == [1, 2]
    assert pipeline.process(thermal_frame(), 40).index == 40


def test_detect_false_prepares_the_frame_without_running_the_model(registry, backends):
    result = FramePipeline(registry, PipelineOptions()).process(gray_frame(), detect=False)
    assert result.detections == []
    assert result.recoloured
    assert backends == {}


def test_options_are_validated():
    with pytest.raises(ValueError):
        PipelineOptions(conf=0)
    with pytest.raises(ValueError):
        PipelineOptions(modality="x-ray")


def test_caption_and_annotated_picture(registry):
    assert caption(det(0, 0, 1, 1, conf=0.5)) == "Single Hotspot 0.50"
    assert (
        caption(Detection(box=(0, 0, 1, 1), cls="Weed Occlusion", conf=0.256, track_id=7)) == "Weed Occlusion #7 0.26"
    )
    result = FramePipeline(registry, PipelineOptions()).process(thermal_frame())
    picture = result.annotated()
    assert picture.shape == result.image.shape
    assert not np.array_equal(picture, result.image)
