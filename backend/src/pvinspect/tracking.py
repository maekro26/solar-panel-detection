"""Tracking across frames, so a defect seen in many frames is counted once."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import Detection


def iou_matrix(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> np.ndarray:
    """Intersection over union of every box in a with every box in b (x1, y1, x2, y2)."""
    aa, bb = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(aa[:, None, :2], bb[None, :, :2])
    rb = np.minimum(aa[:, None, 2:], bb[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = (aa[:, 2] - aa[:, 0]) * (aa[:, 3] - aa[:, 1])
    area_b = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _centre(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


@dataclass
class Track:
    id: int
    cls: str
    box: np.ndarray
    first: int
    last: int
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hits: int = 1
    max_conf: float = 0.0


class Tracker:
    """Small per-class IoU tracker with constant-velocity prediction. Approximate: no camera-motion compensation, so a
    fast pan can split one defect into several tracks.

    `retain=False` forgets tracks once they are older than max_gap; use it on anything that can be long. `on_forget`
    sees each of them go."""

    def __init__(
        self,
        max_gap: int = 10,
        iou_thr: float = 0.2,
        *,
        retain: bool = True,
        on_forget: Callable[[Track], None] | None = None,
    ):
        self.tracks: list[Track] = []
        self.max_gap, self.iou_thr, self.retain, self.on_forget = max_gap, iou_thr, retain, on_forget
        self._next_id = 1

    def update(self, frame: int, dets: Sequence[Detection]) -> list[int]:
        """The track id of each detection, in order."""
        ids = [0] * len(dets)
        live = [t for t in self.tracks if frame - t.last <= self.max_gap]
        if not self.retain:
            if self.on_forget is not None:
                for track in self.tracks:
                    if frame - track.last > self.max_gap:
                        self.on_forget(track)
            self.tracks = live
        for cls in sorted({d.cls for d in dets}):
            mine = [i for i, d in enumerate(dets) if d.cls == cls]
            candidates = [t for t in live if t.cls == cls]
            if candidates:
                predicted = [t.box + np.tile(t.vel * (frame - t.last), 2) for t in candidates]
                iou = iou_matrix(predicted, [dets[i].box for i in mine])
                for a, b in zip(*linear_sum_assignment(-iou), strict=True):
                    if iou[a, b] < self.iou_thr:
                        continue
                    track, det = candidates[a], dets[mine[b]]
                    box = np.asarray(det.box, float)
                    step = (_centre(box) - _centre(track.box)) / max(frame - track.last, 1)
                    track.vel = 0.5 * track.vel + 0.5 * step
                    track.box, track.last = box, frame
                    track.hits += 1
                    track.max_conf = max(track.max_conf, det.conf)
                    ids[mine[b]] = track.id
            for i in mine:
                if not ids[i]:
                    track = Track(
                        self._next_id, cls, np.asarray(dets[i].box, float), frame, frame, max_conf=dets[i].conf
                    )
                    self._next_id += 1
                    self.tracks.append(track)
                    ids[i] = track.id
        return ids
