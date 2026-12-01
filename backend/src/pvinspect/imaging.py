"""Pixel work: decoding, thermal-or-visible guess, recolouring, drawing. Frames are BGR uint8 arrays (OpenCV order)."""

import hashlib
from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

from .errors import InvalidMedia, PairMismatch
from .media import SNIFF_BYTES, sniff_image

Modality = Literal["ir", "rgb"]

PALETTE = [  # BGR
    (70, 57, 230),
    (28, 159, 255),
    (247, 85, 168),
    (94, 197, 34),
    (246, 130, 59),
    (8, 179, 234),
    (166, 184, 20),
    (153, 72, 236),
]


def fit_within(bgr: np.ndarray, max_side: int, *, even: bool = False) -> np.ndarray:
    """Shrink so the longer side is at most max_side. `even` rounds both sides down to even numbers (H.264 needs it)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    nw, nh = int(w * scale), int(h * scale)
    if even:
        nw, nh = nw // 2 * 2, nh // 2 * 2
    nw, nh = max(nw, 2), max(nh, 2)
    if (nw, nh) == (w, h):
        return bgr
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def decode_image(data: bytes, *, max_side: int | None = None) -> np.ndarray:
    """Image bytes -> BGR frame. The signature is checked first so only real image decoders ever see the bytes."""
    if sniff_image(data[:SNIFF_BYTES]) is None:
        raise InvalidMedia("not a supported image (JPEG, PNG, BMP, TIFF or WebP)")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise InvalidMedia("the image could not be decoded")
    return fit_within(bgr, max_side) if max_side else bgr


def is_gray(bgr: np.ndarray) -> bool:
    s = bgr[::8, ::8].astype(np.int16)
    return float(np.abs(s[..., 0] - s[..., 1]).mean() + np.abs(s[..., 1] - s[..., 2]).mean()) < 4.0


def guess_modality(bgr: np.ndarray) -> Modality:
    """'ir' for grayscale frames and for the purple-orange-yellow thermal palettes (no greens or blues), else 'rgb'."""
    if is_gray(bgr):
        return "ir"
    hsv = cv2.cvtColor(np.ascontiguousarray(bgr[::4, ::4]), cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    greenblue = float(np.mean((s > 40) & (h >= 40) & (h <= 122)))
    return "ir" if greenblue < 0.05 and float(s.mean()) > 90 else "rgb"


def check_pair(ir: np.ndarray, rgb: np.ndarray) -> list[str]:
    """Refuse swapped images; return warnings about what looks doubtful."""
    looks = guess_modality(ir), guess_modality(rgb)
    if looks == ("rgb", "ir"):
        raise PairMismatch("the two images look swapped: the first must be the thermal one")
    warnings = []
    if looks[0] == "rgb":
        warnings.append("the thermal image does not look like the palette the model was trained on")
    if looks[1] == "ir":
        warnings.append("the visible image looks like a thermal one")
    return warnings


def stack_pair(ir: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """The six channels the dual-branch models were trained on: thermal (BGR) then visible (BGR)."""
    return np.concatenate([ir, rgb], axis=2)


def recolour(bgr: np.ndarray) -> np.ndarray:
    """Grayscale (white-hot) thermal -> inferno, close to the purple-orange-yellow palette the models were trained on"""
    return cv2.applyColorMap(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)


def color_for(name: str) -> tuple[int, int, int]:
    """A stable colour per class name."""
    return PALETTE[int(hashlib.sha256(name.encode()).hexdigest(), 16) % len(PALETTE)]


def draw_boxes(bgr: np.ndarray, boxes: Iterable[tuple[tuple[float, float, float, float], str, str]]) -> np.ndarray:
    """A copy of the frame with (box, class name, caption) drawn on it."""
    out = bgr.copy()
    font_scale = max(0.45, min(out.shape[:2]) / 1100)
    for box, name, caption in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        col = color_for(name)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        if caption:
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            y0 = max(y1 - th - 4, 0)
            cv2.rectangle(out, (x1, y0), (x1 + tw + 4, y0 + th + 4), col, -1)
            cv2.putText(
                out,
                caption,
                (x1 + 2, y0 + th + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return out


def encode_jpeg(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover - OpenCV only fails here on an empty frame, which the callers never pass
        raise ValueError("the frame could not be encoded as JPEG")
    return buf.tobytes()
