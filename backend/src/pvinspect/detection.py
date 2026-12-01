"""The detectors: which models exist, where their weights are, and how a frame is run through one.

Weights are trained in the experiment repository and copied into the weights directory as `<name>.pt` (or `.onnx`).
The model library is imported only when a model is first loaded, so the rest of the service runs without it."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel

from .errors import UnknownDetector, UnsupportedModality, WeightsMissing
from .imaging import Modality, stack_pair

DMPV_CLASSES = (
    "Single Hotspot",
    "Large-area Hotspot",
    "Diode Short Circuit",
    "Bird Droppings",
    "Weed Occlusion",
    "Sunlight Reflection",
)
THERMAL_CLASSES = frozenset(DMPV_CLASSES[:3])
VISUAL_CLASSES = frozenset(DMPV_CLASSES[3:])
CLOSEUP_CLASSES = ("bird drop", "clean", "dusty", "electrical", "physical")
WEIGHT_SUFFIXES = (".pt", ".onnx")
IMAGE_SIZE = 640  # the size the single-image models were trained at
MAX_DETECTIONS = 300


class Detection(BaseModel):
    """One box, in pixels of the frame the model saw: x1, y1, x2, y2."""

    box: tuple[float, float, float, float]
    cls: str
    conf: float
    track_id: int | None = None


@dataclass(frozen=True)
class DetectorSpec:
    key: str
    label: str
    kind: Literal["dmpv", "closeup"]
    weights: dict[Modality, str]  # input kind -> weights file name without suffix
    classes: tuple[str, ...]
    pair: str | None = None  # weights of a dual-branch model, which reads a thermal and a visible image together
    image_size: int = IMAGE_SIZE
    alone: str | None = None  # pair detectors: the one-image detector to use when there is only the visible image


SPECS: tuple[DetectorSpec, ...] = (
    DetectorSpec(
        "dmpv-yolov8n", "Drone frame · YOLOv8n", "dmpv", {"ir": "yolov8n_ir", "rgb": "yolov8n_rgb"}, DMPV_CLASSES
    ),
    DetectorSpec(
        "dmpv-yolo12n", "Drone frame · YOLO12n", "dmpv", {"ir": "yolo12n_ir", "rgb": "yolo12n_rgb"}, DMPV_CLASSES
    ),
    DetectorSpec(
        "closeup-yolov8n",
        "Close-up photo · YOLOv8n (5 classes, rough)",
        "closeup",
        {"rgb": "solar_boxes_final"},
        CLOSEUP_CLASSES,
    ),
    DetectorSpec(
        "pair-yolov8n",
        "Thermal + visible · YOLOv8n, 1024 px",
        "dmpv",
        {},
        DMPV_CLASSES,
        pair="yolov8n_mid_1024",
        image_size=1024,
        alone="dmpv-yolov8n",
    ),
    DetectorSpec(
        "pair-yolo12n",
        "Thermal + visible · YOLO12n, 1024 px",
        "dmpv",
        {},
        DMPV_CLASSES,
        pair="yolo12n_mid_1024",
        image_size=1024,
        alone="dmpv-yolo12n",
    ),
)
DEFAULT_DETECTOR = SPECS[0].key
DEFAULT_PAIR_DETECTOR = "pair-yolov8n"


class DetectorInfo(BaseModel):
    key: str
    label: str
    kind: str
    classes: list[str]
    modalities: list[Modality]  # input kinds whose weights are present
    paired: bool  # takes a thermal and a visible image of the same scene together (POST /pairs), not one image
    ready: bool


class ModelBackend(Protocol):
    def predict(self, image: np.ndarray, *, conf: float, iou: float, imgsz: int) -> list[Detection]: ...


def resolve_device(device: str) -> str:
    """'auto' -> cuda, then mps, then cpu."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UltralyticsBackend:
    """An Ultralytics YOLO model. One prediction at a time: the model object is not safe to call from two threads."""

    def __init__(self, weights: Path, device: str = "auto", *, yolo_factory: Callable[[str], Any] | None = None):
        if yolo_factory is None:
            from ultralytics import YOLO

            yolo_factory = YOLO
        self._model = yolo_factory(str(weights))
        self._device = resolve_device(device)
        self._lock = threading.Lock()

    def predict(self, image: np.ndarray, *, conf: float, iou: float, imgsz: int) -> list[Detection]:
        with self._lock:
            result = self._model.predict(
                image,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=MAX_DETECTIONS,
                device=self._device,
                verbose=False,
            )[0]
        boxes = result.boxes
        return [
            Detection(
                box=(round(xy[0], 1), round(xy[1], 1), round(xy[2], 1), round(xy[3], 1)),
                cls=str(result.names[int(k)]),
                conf=round(float(c), 3),
            )
            for xy, c, k in zip(
                boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist(), strict=True
            )
        ]


BackendLoader = Callable[[Path], ModelBackend]


class DetectorRegistry:
    """Finds weights, loads each model once and runs detections."""

    def __init__(self, weights_dir: Path, device: str = "auto", *, loader: BackendLoader | None = None):
        self._dir = Path(weights_dir)
        self._loader: BackendLoader = loader or (lambda path: UltralyticsBackend(path, device))
        self._backends: dict[Path, ModelBackend] = {}
        self._lock = threading.Lock()

    @staticmethod
    def spec(key: str) -> DetectorSpec:
        for spec in SPECS:
            if spec.key == key:
                return spec
        raise UnknownDetector(f"unknown detector {key!r} (known: {', '.join(s.key for s in SPECS)})")

    def weights_path(self, spec: DetectorSpec, modality: Modality) -> Path | None:
        return self._find(spec.weights.get(modality))

    def pair_path(self, spec: DetectorSpec) -> Path | None:
        return self._find(spec.pair)

    def _find(self, name: str | None) -> Path | None:
        if name is None:
            return None
        for suffix in WEIGHT_SUFFIXES:
            path = self._dir / f"{name}{suffix}"
            if path.is_file():
                return path
        return None

    def describe(self) -> list[DetectorInfo]:
        infos = []
        for spec in SPECS:
            modalities: list[Modality] = [m for m in spec.weights if self.weights_path(spec, m)]
            infos.append(
                DetectorInfo(
                    key=spec.key,
                    label=spec.label,
                    kind=spec.kind,
                    classes=list(spec.classes),
                    modalities=modalities,
                    paired=spec.pair is not None,
                    ready=bool(modalities) or self.pair_path(spec) is not None,
                )
            )
        return infos

    def require(self, key: str, modality: Modality | None = None) -> None:
        """Fail now, with a clear error, rather than on the first frame. No modality: any usable weights will do."""
        spec = self.spec(key)
        self._refuse_pair_detector(spec)
        if modality is not None:
            self._resolve(spec, modality)
        elif not any(self.weights_path(spec, m) for m in spec.weights):
            raise WeightsMissing(f"no weights for {spec.key} in {self._dir} (expected {self._expected(spec)})")

    def detect(
        self, bgr: np.ndarray, *, detector: str, modality: Modality, conf: float, iou: float, show_all: bool = False
    ) -> list[Detection]:
        spec = self.spec(detector)
        backend = self._backend(self._resolve(spec, modality))
        detections = backend.predict(bgr, conf=conf, iou=iou, imgsz=spec.image_size)
        if show_all or spec.kind != "dmpv":
            return detections
        # Thermal classes are invisible in visible light and the visual ones are poor in thermal: hide them by default.
        wanted = THERMAL_CLASSES if modality == "ir" else VISUAL_CLASSES
        return [d for d in detections if d.cls in wanted]

    def detect_pair(
        self, ir: np.ndarray, rgb: np.ndarray, *, detector: str, conf: float, iou: float
    ) -> list[Detection]:
        """One dual-branch model on a registered thermal + visible pair. It sees both, so it reports every class."""
        path = self.require_pair(detector)
        size = self.spec(detector).image_size
        return self._backend(path).predict(stack_pair(ir, rgb), conf=conf, iou=iou, imgsz=size)

    def _pair_spec(self, key: str) -> DetectorSpec:
        spec = self.spec(key)
        if spec.pair is None:
            raise UnsupportedModality(
                f"{spec.key} works on one image; for a pair use {' or '.join(s.key for s in SPECS if s.pair)}"
            )
        return spec

    def visible_only(self, key: str) -> str:
        """The detector that stands in for a pair detector when there is no thermal image."""
        alone = self._pair_spec(key).alone
        assert alone is not None
        return alone

    def require_pair(self, key: str) -> Path:
        """The weights of a pair detector, or a clear error."""
        spec = self._pair_spec(key)
        path = self.pair_path(spec)
        if path is None:
            raise WeightsMissing(f"weights for {spec.key} not found: {self._dir / spec.pair}.pt")
        return path

    @staticmethod
    def _refuse_pair_detector(spec: DetectorSpec) -> None:
        if spec.pair is not None:
            raise UnsupportedModality(
                f"{spec.key} needs a thermal and a visible image of the same scene: it works on image pairs only"
            )

    def _resolve(self, spec: DetectorSpec, modality: Modality) -> Path:
        self._refuse_pair_detector(spec)
        if modality not in spec.weights:
            kinds = {"ir": "thermal", "rgb": "visible-light"}
            raise UnsupportedModality(
                f"{spec.key} works on {' and '.join(kinds[m] for m in spec.weights)} input only, not {kinds[modality]}"
            )
        path = self.weights_path(spec, modality)
        if path is None:
            raise WeightsMissing(
                f"weights for {spec.key} ({modality}) not found: {self._dir / spec.weights[modality]}.pt"
            )
        return path

    def _expected(self, spec: DetectorSpec) -> str:
        return ", ".join(f"{name}.pt" for name in spec.weights.values())

    def _backend(self, path: Path) -> ModelBackend:
        with self._lock:
            backend = self._backends.get(path)
            if backend is None:
                backend = self._backends[path] = self._loader(path)
            return backend
