import sys
import threading
import types

import numpy as np
import pytest

from pvinspect.detection import (
    DEFAULT_DETECTOR,
    DEFAULT_PAIR_DETECTOR,
    IMAGE_SIZE,
    SPECS,
    Detection,
    DetectorRegistry,
    UltralyticsBackend,
    resolve_device,
)
from pvinspect.errors import UnknownDetector, UnsupportedModality, WeightsMissing

from .conftest import DROPPING, HOTSPOT, FakeBackend, thermal_frame, visible_frame

# ---- the registry ------------------------------------------------------------------------------------------------


def test_describe_reports_every_detector_ready_when_all_weights_exist(registry):
    infos = registry.describe()
    assert [i.key for i in infos] == [s.key for s in SPECS]
    assert all(i.ready for i in infos)
    assert infos[0].modalities == ["ir", "rgb"]
    assert infos[2].modalities == ["rgb"]
    assert [i.key for i in infos if i.paired] == ["pair-yolov8n", "pair-yolo12n"]
    assert all(i.modalities == [] for i in infos if i.paired), "a pair detector takes no single image"
    assert "Single Hotspot" in infos[0].classes


def test_describe_reports_nothing_ready_without_weights(tmp_path):
    infos = DetectorRegistry(tmp_path).describe()
    assert not any(i.ready for i in infos)
    assert all(i.modalities == [] for i in infos)


def test_describe_lists_only_the_input_kinds_that_have_weights(tmp_path):
    (tmp_path / "yolov8n_ir.pt").write_bytes(b"x")
    info = DetectorRegistry(tmp_path).describe()[0]
    assert info.ready
    assert info.modalities == ["ir"]


def test_onnx_weights_are_found_too(tmp_path):
    (tmp_path / "yolov8n_rgb.onnx").write_bytes(b"x")
    registry = DetectorRegistry(tmp_path)
    assert registry.weights_path(registry.spec(DEFAULT_DETECTOR), "rgb") == tmp_path / "yolov8n_rgb.onnx"
    assert registry.weights_path(registry.spec(DEFAULT_DETECTOR), "ir") is None
    assert registry.weights_path(registry.spec("closeup-yolov8n"), "ir") is None


def test_unknown_detector(registry):
    with pytest.raises(UnknownDetector, match="dmpv-yolov8n"):
        registry.spec("yolo99")


def test_thermal_input_reports_thermal_classes_only(registry, backends):
    found = registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.25, iou=0.7)
    assert [d.cls for d in found] == ["Single Hotspot"]
    assert list(backends) == ["yolov8n_ir"], "thermal input must go to the thermal weights"


def test_visible_input_reports_visual_classes_only(registry, backends):
    found = registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="rgb", conf=0.25, iou=0.7)
    assert [d.cls for d in found] == ["Bird Droppings"]
    assert list(backends) == ["yolov8n_rgb"]


def test_show_all_keeps_every_class(registry):
    found = registry.detect(
        thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.25, iou=0.7, show_all=True
    )
    assert [d.cls for d in found] == ["Single Hotspot", "Bird Droppings"]


def test_the_closeup_detector_is_not_filtered(registry, backends):
    found = registry.detect(thermal_frame(), detector="closeup-yolov8n", modality="rgb", conf=0.25, iou=0.7)
    assert len(found) == 2
    assert list(backends) == ["solar_boxes_final"]


def test_thresholds_reach_the_model(registry, backends):
    found = registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.95, iou=0.4)
    assert found == []
    assert backends["yolov8n_ir"].calls == [{"shape": (120, 160, 3), "conf": 0.95, "iou": 0.4, "imgsz": 640}]


def test_each_model_is_loaded_once(weights_dir):
    loads = []

    def loader(path):
        loads.append(path.name)
        return FakeBackend(path)

    registry = DetectorRegistry(weights_dir, loader=loader)
    for _ in range(3):
        registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.25, iou=0.7)
    registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="rgb", conf=0.25, iou=0.7)
    assert loads == ["yolov8n_ir.pt", "yolov8n_rgb.pt"]


def test_closeup_detector_refuses_thermal_input(registry):
    with pytest.raises(UnsupportedModality, match="visible-light input only, not thermal"):
        registry.detect(thermal_frame(), detector="closeup-yolov8n", modality="ir", conf=0.25, iou=0.7)


def test_missing_weights_are_named(tmp_path):
    with pytest.raises(WeightsMissing, match="yolov8n_ir.pt"):
        DetectorRegistry(tmp_path).detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.25, iou=0.7)


def test_require(registry, tmp_path):
    registry.require(DEFAULT_DETECTOR)
    registry.require(DEFAULT_DETECTOR, "ir")
    with pytest.raises(UnknownDetector):
        registry.require("nope")
    with pytest.raises(UnsupportedModality):
        registry.require("closeup-yolov8n", "ir")
    empty = DetectorRegistry(tmp_path)
    with pytest.raises(WeightsMissing, match="yolov8n_ir.pt, yolov8n_rgb.pt"):
        empty.require(DEFAULT_DETECTOR)
    with pytest.raises(WeightsMissing):
        empty.require(DEFAULT_DETECTOR, "rgb")


# ---- pairs -------------------------------------------------------------------------------------------------------


def test_a_pair_goes_to_the_dual_branch_model_as_six_channels_thermal_first(registry, backends):
    ir, rgb = thermal_frame(), visible_frame()
    found = registry.detect_pair(ir, rgb, detector="pair-yolo12n", conf=0.25, iou=0.6)
    assert [d.cls for d in found] == ["Single Hotspot", "Bird Droppings"], "it sees both inputs: no class is hidden"
    assert list(backends) == ["yolo12n_mid_1024"]
    backend = backends["yolo12n_mid_1024"]
    assert backend.calls == [{"shape": (120, 160, 6), "conf": 0.25, "iou": 0.6, "imgsz": 1024}]
    assert np.array_equal(backend.image[..., :3], ir) and np.array_equal(backend.image[..., 3:], rgb)


def test_one_image_detectors_and_pair_detectors_are_not_interchangeable(registry, backends):
    with pytest.raises(UnsupportedModality, match="for a pair use pair-yolov8n or pair-yolo12n"):
        registry.detect_pair(thermal_frame(), visible_frame(), detector=DEFAULT_DETECTOR, conf=0.25, iou=0.7)
    with pytest.raises(UnsupportedModality, match="image pairs only"):
        registry.detect(thermal_frame(), detector=DEFAULT_PAIR_DETECTOR, modality="ir", conf=0.25, iou=0.7)
    for modality in (None, "ir", "rgb"):  # what videos and streams ask before they start
        with pytest.raises(UnsupportedModality, match="image pairs only"):
            registry.require(DEFAULT_PAIR_DETECTOR, modality)
    assert backends == {}, "nothing was loaded for a refused request"


def test_pair_detectors_are_ready_only_with_their_own_weights(tmp_path):
    (tmp_path / "yolov8n_mid_1024.pt").write_bytes(b"x")
    registry = DetectorRegistry(tmp_path)
    assert [i.key for i in registry.describe() if i.ready] == ["pair-yolov8n"]
    with pytest.raises(WeightsMissing, match="yolo12n_mid_1024.pt"):
        registry.detect_pair(thermal_frame(), visible_frame(), detector="pair-yolo12n", conf=0.25, iou=0.7)
    with pytest.raises(UnknownDetector):
        registry.detect_pair(thermal_frame(), visible_frame(), detector="nope", conf=0.25, iou=0.7)


# ---- the Ultralytics adapter, against a stand-in for the library -------------------------------------------------


class _Tensor:
    def __init__(self, values):
        self._values = values

    def cpu(self):
        return self

    def tolist(self):
        return self._values


class _FakeYolo:
    """Answers like ultralytics.YOLO: predict() -> [result] with .boxes and .names."""

    instances: list["_FakeYolo"] = []

    def __init__(self, weights):
        self.weights, self.kwargs, self.active, self.overlapped = weights, [], 0, False
        _FakeYolo.instances.append(self)

    def predict(self, frame, **kwargs):
        self.active += 1
        self.overlapped |= self.active > 1
        self.kwargs.append(kwargs)
        boxes = types.SimpleNamespace(
            xyxy=_Tensor([[10.04, 20.06, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]]),
            conf=_Tensor([0.87654, 0.5]),
            cls=_Tensor([1.0, 0.0]),
        )
        self.active -= 1
        return [types.SimpleNamespace(boxes=boxes, names={0: "Single Hotspot", 1: "Bird Droppings"})]


def test_ultralytics_backend_translates_results(tmp_path):
    backend = UltralyticsBackend(tmp_path / "w.pt", "cpu", yolo_factory=_FakeYolo)
    found = backend.predict(thermal_frame(), conf=0.3, iou=0.6, imgsz=1024)
    assert found == [
        Detection(box=(10.0, 20.1, 30.0, 40.0), cls="Bird Droppings", conf=0.877),
        Detection(box=(1.0, 2.0, 3.0, 4.0), cls="Single Hotspot", conf=0.5),
    ]
    model = _FakeYolo.instances[-1]
    assert model.weights == str(tmp_path / "w.pt")
    assert model.kwargs == [{"imgsz": 1024, "conf": 0.3, "iou": 0.6, "max_det": 300, "device": "cpu", "verbose": False}]


def test_ultralytics_backend_runs_one_prediction_at_a_time(tmp_path):
    backend = UltralyticsBackend(tmp_path / "w.pt", "cpu", yolo_factory=_FakeYolo)
    threads = [
        threading.Thread(
            target=backend.predict,
            args=(np.zeros((8, 8, 3), np.uint8),),
            kwargs={"conf": 0.1, "iou": 0.5, "imgsz": IMAGE_SIZE},
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    model = _FakeYolo.instances[-1]
    assert len(model.kwargs) == 8
    assert not model.overlapped


def test_ultralytics_is_imported_only_when_a_model_is_loaded(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYolo))
    backend = UltralyticsBackend(tmp_path / "lazy.pt", "cpu")
    assert _FakeYolo.instances[-1].weights.endswith("lazy.pt")
    assert len(backend.predict(thermal_frame(), conf=0.1, iou=0.5, imgsz=IMAGE_SIZE)) == 2


def test_the_default_loader_builds_an_ultralytics_backend(monkeypatch, weights_dir):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYolo))
    registry = DetectorRegistry(weights_dir, "cpu")
    found = registry.detect(thermal_frame(), detector=DEFAULT_DETECTOR, modality="ir", conf=0.25, iou=0.7)
    assert [d.cls for d in found] == ["Single Hotspot"]
    assert _FakeYolo.instances[-1].weights == str(weights_dir / "yolov8n_ir.pt")


def _fake_torch(cuda: bool, mps: bool):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_resolve_device_auto_prefers_cuda_then_mps(monkeypatch, cuda, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda, mps))
    assert resolve_device("auto") == expected


def test_resolve_device_without_torch_is_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    assert resolve_device("auto") == "cpu"


def test_resolve_device_keeps_an_explicit_choice():
    assert resolve_device("cuda:1") == "cuda:1"


def test_fixture_detections_are_what_the_tests_assume():
    assert HOTSPOT.cls == "Single Hotspot" and DROPPING.cls == "Bird Droppings"
