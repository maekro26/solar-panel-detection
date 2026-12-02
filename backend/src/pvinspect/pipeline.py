"""One frame in, detections out: decide thermal or visible, recolour grayscale thermal, detect, track."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from .alignment import (
    MAX_ASPECT,
    MIN_SIDE,
    Alignment,
    align,
    corners,
    is_registered,
    made_from_visible,
    transform,
    usable_shape,
)
from .detection import (
    DEFAULT_DETECTOR,
    DEFAULT_PAIR_DETECTOR,
    DMPV_CLASSES,
    THERMAL_CLASSES,
    Detection,
    DetectorRegistry,
)
from .errors import PairMismatch
from .imaging import Modality, check_pair, draw_boxes, fit_within, guess_modality, is_gray, recolour
from .tracking import Tracker


class PipelineOptions(BaseModel):
    detector: str = DEFAULT_DETECTOR
    modality: Literal["auto", "ir", "rgb"] = "auto"
    conf: float = Field(0.25, ge=0.01, le=0.99)
    iou: float = Field(0.7, ge=0.05, le=0.95)
    show_all: bool = False  # also report the classes this kind of input is poor at


FULL_COVER = 0.85  # a thermal view this large (of each side) counts as the whole visible frame


class PairOptions(BaseModel):
    detector: str = DEFAULT_PAIR_DETECTOR
    align: Literal["auto", "off"] = "auto"  # off: the pair is already registered, same size
    conf: float = Field(0.25, ge=0.01, le=0.99)
    iou: float = Field(0.7, ge=0.05, le=0.95)


AlignmentState = Literal["aligned", "registered", "failed", "off"]  # registered: it lay on the visible one already


@dataclass
class PairResult:
    """Everything is in the pixels of `rgb`: the boxes, the searched area, and `ir`, which is laid onto it."""

    ir: np.ndarray
    rgb: np.ndarray
    recoloured: bool  # the thermal one
    detections: list[Detection]
    warnings: list[str]
    state: AlignmentState
    alignment: Alignment | None
    ir_size: tuple[int, int]  # width, height of the thermal image as it came in
    matrix: np.ndarray  # 2x3: pixel of the thermal image as it came in -> pixel of `rgb`
    searched: tuple[int, int, int, int]  # x1, y1, x2, y2: the part both images show

    def annotated(self, on: Modality) -> np.ndarray:
        image = self.ir if on == "ir" else self.rgb
        return draw_boxes(image, ((d.box, d.cls, caption(d)) for d in self.detections))


def process_pair(
    registry: DetectorRegistry, ir: np.ndarray, rgb: np.ndarray, options: PairOptions, *, max_side: int
) -> PairResult:
    """A thermal and a visible image of one scene in, boxes out. The thermal one is laid onto the visible one first."""
    registry.require_pair(options.detector)  # aligning takes a second: fail before it
    for name, image in (("thermal", ir), ("visible", rgb)):  # before anything scales it
        if not usable_shape(image):
            raise PairMismatch(
                f"the {name} image is {image.shape[1]}x{image.shape[0]}: a pair needs at least {MIN_SIDE} pixels on "
                f"each side, and no side more than {MAX_ASPECT:.0f} times the other"
            )
    warnings = check_pair(ir, rgb)
    same_size = ir.shape[:2] == rgb.shape[:2]
    sizes = f"the thermal image is {ir.shape[1]}x{ir.shape[0]} and the visible one {rgb.shape[1]}x{rgb.shape[0]}"
    found = align(ir, rgb) if options.align == "auto" else None
    state: AlignmentState = "aligned" if found else "failed" if options.align == "auto" else "off"
    if found and is_registered(found, ir, rgb):
        state, matrix = "registered", np.eye(2, 3)
    elif found:
        matrix = found.matrix
        if not found.sure:
            warnings.append("the alignment is uncertain (repeating modules look alike): check the boxes on both images")
    elif not same_size:
        raise PairMismatch(
            f"{sizes}, and they could not be aligned: they may not show the same scene, or it has too little structure"
            if state == "failed"
            else f"{sizes}: without alignment the pair must be registered first (the thermal image warped onto the "
            "visible one, same size)"
        )
    else:
        matrix = np.eye(2, 3)
        if state == "failed":
            warnings.append(
                "the pair could not be aligned and was used as it is: boxes may be off on one of the images"
            )

    if made_from_visible(ir, rgb, matrix):
        raise PairMismatch(
            "the thermal image looks made from the visible one (a recoloured photo), so it holds no temperatures and "
            "thermal faults found in it would be invented. Send the visible image alone instead. If it comes from a "
            "thermal camera that mixes visible edges in (MSX), export the plain thermal image"
        )

    frame = fit_within(rgb, max_side)
    ratio = np.array([frame.shape[1] / rgb.shape[1], frame.shape[0] / rgb.shape[0]])
    matrix = matrix * ratio[:, None]
    recoloured = is_gray(ir)
    thermal = recolour(ir) if recoloured else ir
    laid = cv2.warpAffine(thermal, matrix, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR)
    x1, y1, x2, y2 = searched = _shared_area(matrix, ir, frame)
    detections = registry.detect_pair(
        laid[y1:y2, x1:x2], frame[y1:y2, x1:x2], detector=options.detector, conf=options.conf, iou=options.iou
    )
    for d in detections:
        bx1, by1, bx2, by2 = d.box
        d.box = (round(bx1 + x1, 1), round(by1 + y1, 1), round(bx2 + x1, 1), round(by2 + y1, 1))
    size = (ir.shape[1], ir.shape[0])
    return PairResult(laid, frame, recoloured, detections, warnings, state, found, size, matrix, searched)


@dataclass
class VisibleResult:
    """A pair detector asked with the visible image only: what can be seen in visible light, and nothing thermal."""

    rgb: np.ndarray
    detector: str  # the one-image detector that ran
    detections: list[Detection]
    warnings: list[str]
    not_checked: list[str]  # classes

    def annotated(self) -> np.ndarray:
        return draw_boxes(self.rgb, ((d.box, d.cls, caption(d)) for d in self.detections))


def process_visible_only(
    registry: DetectorRegistry, rgb: np.ndarray, options: PairOptions, *, max_side: int
) -> VisibleResult:
    detector = registry.visible_only(options.detector)
    frame = fit_within(rgb, max_side)
    not_checked = [name for name in DMPV_CLASSES if name in THERMAL_CLASSES]
    warnings = [f"no thermal image: thermal faults ({', '.join(not_checked)}) were not checked"]
    if guess_modality(rgb) == "ir":
        warnings.append("the visible image looks like a thermal one")
    detections = registry.detect(frame, detector=detector, modality="rgb", conf=options.conf, iou=options.iou)
    return VisibleResult(frame, detector, detections, warnings, not_checked)


def _shared_area(matrix: np.ndarray, ir: np.ndarray, frame: np.ndarray) -> tuple[int, int, int, int]:
    """The part of the frame the thermal image covers. The models were trained on pairs with (nearly) one view: what
    only the wider camera sees is cut off, unless it is a thin border."""
    height, width = frame.shape[:2]
    points = transform(matrix, corners(ir.shape[1], ir.shape[0]))
    x1, y1 = np.clip(points.min(axis=0), 0, (width, height))
    x2, y2 = np.clip(points.max(axis=0), 0, (width, height))
    if x2 - x1 >= FULL_COVER * width and y2 - y1 >= FULL_COVER * height:
        return 0, 0, width, height
    return int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))


@dataclass
class FrameResult:
    index: int
    modality: Modality
    recoloured: bool
    image: np.ndarray  # the frame as the model saw it
    detections: list[Detection]

    def annotated(self) -> np.ndarray:
        return draw_boxes(self.image, ((d.box, d.cls, caption(d)) for d in self.detections))


def caption(d: Detection) -> str:
    return f"{d.cls}{f' #{d.track_id}' if d.track_id else ''} {d.conf:.2f}"


class FramePipeline:
    """Holds what stays the same from frame to frame: the options, the input kind (decided on the first frame, so a
    stream does not flip between models) and the tracker."""

    def __init__(self, registry: DetectorRegistry, options: PipelineOptions, *, tracker: Tracker | None = None):
        self._registry, self.options, self._tracker = registry, options, tracker
        self.modality: Modality | None = None if options.modality == "auto" else options.modality
        self.recoloured: bool | None = None
        self._count = 0

    def process(self, bgr: np.ndarray, index: int | None = None, *, detect: bool = True) -> FrameResult:
        """`detect=False` only prepares the frame (for video frames between the processed ones)."""
        if index is None:
            index = self._count
        self._count += 1
        if self.modality is None:
            self.modality = guess_modality(bgr)
        if self.recoloured is None:
            self.recoloured = self.modality == "ir" and is_gray(bgr)
        image = recolour(bgr) if self.recoloured else bgr
        detections: list[Detection] = []
        if detect:
            detections = self._registry.detect(
                image,
                detector=self.options.detector,
                modality=self.modality,
                conf=self.options.conf,
                iou=self.options.iou,
                show_all=self.options.show_all,
            )
            if self._tracker is not None:
                for det, track_id in zip(detections, self._tracker.update(index, detections), strict=True):
                    det.track_id = track_id
        return FrameResult(index, self.modality, self.recoloured, image, detections)
