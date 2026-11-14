"""One frame in, detections out: decide thermal or visible, recolour grayscale thermal, detect, track."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .detection import DEFAULT_DETECTOR, Detection, DetectorRegistry
from .imaging import Modality, draw_boxes, guess_modality, is_gray, recolour
from .tracking import Tracker


class PipelineOptions(BaseModel):
    detector: str = DEFAULT_DETECTOR
    modality: Literal["auto", "ir", "rgb"] = "auto"
    conf: float = Field(0.25, ge=0.01, le=0.99)
    iou: float = Field(0.7, ge=0.05, le=0.95)
    show_all: bool = False  # also report the classes this kind of input is poor at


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
