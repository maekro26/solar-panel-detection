"""Finds how a thermal image lies on the visible image of the same scene, from the pictures alone.

A drone carries two cameras with different lenses and resolutions, so a raw pair does not match pixel for pixel. What
both show is edges (module frames, rows, roads), so edge strength is compared, not brightness:

1. coarse: the thermal edges are slid over the visible ones at a range of sizes, near the image centre;
2. fine: the best candidates are refined to an affine transform (OpenCV's ECC);
3. doubt: rows of identical modules fit themselves one module further on. The result is trusted only if it beats the
   best clearly different candidate.

The thresholds were set on DM-PV validation pairs. Lens distortion is not modelled."""

from dataclasses import dataclass

import cv2
import numpy as np

COARSE_WIDTH = 320  # the visible image is compared at this width in step 1 ...
FINE_WIDTH = 640  # ... and at this one in step 2
MIN_COVER, MAX_COVER, COVER_STEP = 0.35, 1.1, 1.02  # width of the thermal view / width of the visible one
MAX_OFF_CENTRE = 0.15  # of the visible image's size
CANDIDATES = 6
SAME_WITHIN = 0.012  # candidates whose corners differ less than this (of the visible width) are the same one
MIN_SCORE = 0.3
MIN_MARGIN = 0.02  # below: refused
SURE_MARGIN = 0.05  # below: used, with a warning
MAX_ANISOTROPY, MAX_ROTATION = 1.05, 4.0  # what two cameras side by side can plausibly differ by
REGISTERED_WITHIN = 0.01  # of the visible width: a pair this close to lying exactly on top counts as registered
# Everything below works at a fixed width, so a thin image would be blown up without limit: a PNG of 1x60000 pixels is
# 300 bytes and would become 640x38400000. No camera makes such pictures.
MIN_SIDE, MAX_ASPECT = 64, 4.0
# A thermal picture of its own shares some edges with the visible one, but not its fine detail. On 721 real DM-PV pairs
# the two figures below stay under 0.49 and 0.44; recoloured photos reach 0.6 to 0.9.
COPIED_EDGES, COPIED_DETAIL = 0.6, 0.53


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray  # 2x3: thermal pixel -> visible pixel
    score: float  # correlation of the two edge images, 0..1
    margin: float  # lead over the best clearly different candidate

    @property
    def sure(self) -> bool:
        return self.margin >= SURE_MARGIN


def align(ir: np.ndarray, rgb: np.ndarray) -> Alignment | None:
    """None when no placement can be trusted."""
    if not (usable_shape(ir) and usable_shape(rgb)):
        return None
    thermal, visible = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (ir, rgb))
    if not (thermal.std() > 1 and visible.std() > 1):
        return None
    found: list[tuple[float, np.ndarray]] = []
    for start in _coarse(thermal, visible):
        refined = _refine(thermal, visible, start)
        if refined is not None:
            found.append(refined)
    if not found:
        return None
    found.sort(key=lambda item: -item[0])
    score, matrix = found[0]
    tolerance = SAME_WITHIN * visible.shape[1]
    rivals = [s for s, m in found[1:] if displacement(m, matrix, thermal.shape) > tolerance]
    margin = score - max(rivals, default=0.0)
    if score < MIN_SCORE or margin < MIN_MARGIN or not _plausible(matrix):
        return None
    return Alignment(matrix, round(float(score), 3), round(float(margin), 3))


def usable_shape(image: np.ndarray) -> bool:
    """Large enough to compare, and not so thin that scaling it to a fixed width would explode."""
    short, long = sorted(image.shape[:2])
    return short >= MIN_SIDE and long <= MAX_ASPECT * short


def made_from_visible(ir: np.ndarray, rgb: np.ndarray, matrix: np.ndarray) -> bool:
    """Whether the thermal image looks computed from the visible one (a colour map put on a photo), given where it lies.

    Such a picture holds no temperatures, and the models read bright paint as heat. Catches recolouring, inversion,
    contrast changes, blur and recompression; not every possible trick. Thermal images with visible edges mixed in by
    the camera (MSX) look the same to it."""
    if not (usable_shape(ir) and usable_shape(rgb)):
        return False
    scale = FINE_WIDTH / rgb.shape[1]
    visible = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    visible = cv2.resize(visible, (FINE_WIDTH, max(1, round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    size = (visible.shape[1], visible.shape[0])
    thermal = cv2.warpAffine(cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY), matrix * scale, size, flags=cv2.INTER_AREA)
    cover = cv2.warpAffine(np.ones(ir.shape[:2], np.uint8), matrix * scale, size, flags=cv2.INTER_NEAREST)
    shared = cv2.erode(cover, np.ones((25, 25), np.uint8), borderValue=0) > 0  # away from the edge of the thermal view
    if shared.sum() < MIN_SIDE * MIN_SIDE:
        return False

    def agreement(a: np.ndarray, b: np.ndarray) -> float:
        a, b = a[shared] - a[shared].mean(), b[shared] - b[shared].mean()
        power = float(np.sqrt((a * a).sum() * (b * b).sum()))
        return float((a * b).sum()) / power if power > 1e-6 else 0.0

    def detail(gray: np.ndarray) -> np.ndarray:
        return gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 8)

    edges = agreement(_edges(visible, 1.0, 31), _edges(thermal, 1.0, 31))
    return edges > COPIED_EDGES or abs(agreement(detail(visible), detail(thermal))) > COPIED_DETAIL


def corners(width: float, height: float) -> np.ndarray:
    return np.array([[0, 0], [width, 0], [0, height], [width, height]], np.float64)


def transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def is_registered(found: Alignment, ir: np.ndarray, rgb: np.ndarray) -> bool:
    """The pair already matches, as far as this method can tell: moving it by its own error would only add to it."""
    return (
        ir.shape[:2] == rgb.shape[:2]
        and displacement(found.matrix, np.eye(2, 3), ir.shape) <= REGISTERED_WITHIN * rgb.shape[1]
    )


def displacement(a: np.ndarray, b: np.ndarray, shape: tuple[int, ...]) -> float:
    """The largest corner displacement between two placements of an image."""
    points = corners(shape[1], shape[0])
    return float(np.linalg.norm(transform(a, points) - transform(b, points), axis=1).max())


def _plausible(matrix: np.ndarray) -> bool:
    linear = matrix[:, :2]
    if np.linalg.det(linear) <= 0:
        return False
    large, small = np.linalg.svd(linear)[1]
    rotation = np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))
    return bool(large / small < MAX_ANISOTROPY and abs(rotation) < MAX_ROTATION)


def _edges(gray: np.ndarray, sigma: float, window: int) -> np.ndarray:
    """Edge strength relative to the surroundings, so a faint frame counts as much as a hot cell."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    strength = np.sqrt(cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)))
    mean = cv2.boxFilter(strength, -1, (window, window))
    spread = np.sqrt(np.maximum(cv2.boxFilter(strength * strength, -1, (window, window)) - mean * mean, 0))
    return ((strength - mean) / (spread + 0.5 * float(spread.mean()) + 1e-6)).astype(np.float32)


def _to_width(gray: np.ndarray, width: int) -> np.ndarray:
    height = max(1, round(gray.shape[0] * width / gray.shape[1]))
    shrink = width < gray.shape[1]
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def _coarse(thermal: np.ndarray, visible: np.ndarray) -> list[np.ndarray]:
    target = _edges(_to_width(visible, COARSE_WIDTH), 1.0, 15)
    height, width = target.shape
    pad = COARSE_WIDTH // 5  # the thermal view may reach past the visible one
    padded = cv2.copyMakeBorder(target, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    hits: list[tuple[float, int, int, int]] = []
    cover = MIN_COVER
    while cover <= MAX_COVER:
        w = round(cover * COARSE_WIDTH)
        cover *= COVER_STEP
        template = _edges(_to_width(thermal, w), 1.0, 15)
        h = template.shape[0]
        if h > padded.shape[0] or w > padded.shape[1]:
            break
        match = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
        off_x = np.arange(match.shape[1]) - pad + w / 2 - width / 2
        off_y = np.arange(match.shape[0]) - pad + h / 2 - height / 2
        match[:, np.abs(off_x) > MAX_OFF_CENTRE * width] = -1
        match[np.abs(off_y) > MAX_OFF_CENTRE * height, :] = -1
        for _ in range(3):
            _, value, _, (x, y) = cv2.minMaxLoc(match)
            if not value > 0:
                break
            # A small template finds a good match by chance more easily: weigh by the area it explains.
            hits.append((value * (w * h / (width * height)) ** 0.25, w, x - pad, y - pad))
            match[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = -1
    hits.sort(reverse=True)
    scale = visible.shape[1] / COARSE_WIDTH
    tolerance = SAME_WITHIN * visible.shape[1]
    starts: list[np.ndarray] = []
    for _, w, x, y in hits:
        k = w / thermal.shape[1]
        start = scale * np.array([[k, 0, x], [0, k, y]], np.float64)
        if all(displacement(start, other, thermal.shape) > tolerance for other in starts):
            starts.append(start)
        if len(starts) == CANDIDATES:
            break
    return starts


def _refine(thermal: np.ndarray, visible: np.ndarray, start: np.ndarray) -> tuple[float, np.ndarray] | None:
    kv = FINE_WIDTH / visible.shape[1]
    target = _edges(_to_width(visible, FINE_WIDTH), 1.5, 31)
    size = float(np.sqrt(abs(np.linalg.det(start[:, :2])))) * kv  # thermal pixel -> working pixel
    image = _to_width(thermal, max(32, round(thermal.shape[1] * min(size, 1.0))))
    kt = image.shape[1] / thermal.shape[1]
    source = _edges(image, 1.5 if size < 1 else 1.5 / size + 0.5, 31)
    to_target = np.c_[start[:, :2] * kv / kt, start[:, 2] * kv]
    warp = cv2.invertAffineTransform(to_target).astype(np.float32)  # ECC wants target -> source
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    mask = np.full(source.shape, 255, np.uint8)
    try:
        score, warp = cv2.findTransformECC(target, source, warp, cv2.MOTION_AFFINE, criteria, mask, 5)
    except cv2.error:  # it did not converge
        return None
    if not np.isfinite(score) or not np.isfinite(warp).all() or abs(np.linalg.det(warp[:, :2])) < 1e-6:
        return None
    found = cv2.invertAffineTransform(warp.astype(np.float64))
    return float(score), np.c_[found[:, :2] * kt / kv, found[:, 2] / kv]
