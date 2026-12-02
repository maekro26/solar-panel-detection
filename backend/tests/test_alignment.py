"""Finding how a thermal image lies on a visible one, on made-up scenes with a known answer."""

import cv2
import numpy as np
import pytest

from pvinspect import alignment
from pvinspect.alignment import align, corners, made_from_visible, transform

from .conftest import as_thermal, as_visible, gray_frame, heat, scene, thermal_frame, thermal_view


def error(found, true, size):
    points = corners(*size)
    return np.linalg.norm(transform(found.matrix, points) - transform(true, points), axis=1).max()


def placement(scale, x, y, degrees=0.0):
    a = np.deg2rad(degrees)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), x], [scale * np.sin(a), scale * np.cos(a), y]])


@pytest.mark.parametrize(
    ("scale", "x", "y", "degrees", "size"),
    [
        (1.0, 0, 0, 0, (640, 480)),  # already registered
        (1.0, 12, -7, 0, (640, 480)),
        (0.98, 10, 6, 1.0, (640, 480)),
        (2.0, 90, 60, 0, (240, 180)),  # a narrower, coarser thermal camera
        (1.5, 100, 70, -1.5, (300, 220)),
        (0.5, 60, 50, 0, (1000, 720)),  # a finer thermal camera on part of the view
    ],
)
def test_the_placement_is_found(scale, x, y, degrees, size):
    true = placement(scale, x, y, degrees)
    found = align(thermal_view(heat(), true, size), as_visible(scene()))
    assert found is not None
    assert error(found, true, size) < 5
    assert found.sure and 0.3 < found.score <= 1


def test_brightness_does_not_matter_and_neither_does_gray_or_colour():
    true = placement(1.5, 100, 70)
    cold = cv2.warpAffine(heat(), true, (300, 220), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    for thermal in (cold, 255 - cold):
        found = align(cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR), as_visible(scene()))
        assert found is not None and error(found, true, (300, 220)) < 5


def test_different_scenes_are_refused():
    for seed in range(1, 6):
        assert align(as_thermal(heat(seed=seed)), as_visible(scene(seed=seed + 100))) is None


def test_identical_modules_everywhere_are_refused_because_the_next_one_fits_as_well():
    gray = np.full((480, 640), 60, np.uint8)
    gray[::40] = gray[1::40] = 220
    gray[:, ::40] = gray[:, 1::40] = 220
    view = thermal_view(gray, placement(1.0, 160, 120), (320, 240))
    assert align(view, as_visible(gray)) is None


@pytest.mark.parametrize("side", ["thermal", "visible", "both"])
def test_pictures_without_structure_are_refused(side):
    flat = np.full((480, 640, 3), 120, np.uint8)
    thermal = as_thermal(heat()) if side == "visible" else flat
    visible = as_visible(scene()) if side == "thermal" else flat
    assert align(thermal, visible) is None


THIN = [(1, 400), (400, 1), (1, 1), (63, 63), (64, 257), (257, 64), (64, 2000)]


@pytest.mark.parametrize(("width", "height"), THIN)
def test_thin_pictures_are_dropped_before_they_are_scaled_up(monkeypatch, width, height):
    """Scaled to a fixed width, a few hundred bytes of 1x60000 pixels would need 25 GB."""

    def scaled(*_, **__):
        pytest.fail("a thin picture was scaled")

    for name in ("resize", "warpAffine", "matchTemplate"):
        monkeypatch.setattr(cv2, name, scaled)
    thin, good = np.zeros((height, width, 3), np.uint8), np.zeros((480, 640, 3), np.uint8)
    for ir, rgb in ((thin, good), (good, thin), (thin, thin)):
        assert align(ir, rgb) is None
        assert not made_from_visible(ir, rgb, np.eye(2, 3))


def test_the_shapes_cameras_make_are_usable():
    for width, height in ((640, 512), (160, 120), (4000, 3000), (1080, 1920), (8064, 3040), (64, 64), (64, 256)):
        assert alignment.usable_shape(np.empty((height, width, 3), np.uint8))


def test_working_pictures_stay_small_for_every_usable_shape(monkeypatch):
    sizes, real = [], cv2.resize

    def spy(image, size, **kwargs):
        sizes.append(size[0] * size[1])
        return real(image, size, **kwargs)

    monkeypatch.setattr(cv2, "resize", spy)
    rng = np.random.default_rng(0)
    for width, height in ((64, 256), (256, 64), (64, 64)):
        picture = rng.integers(0, 255, (height, width, 3), np.uint8)
        made_from_visible(picture, picture[::-1].copy(), np.eye(2, 3))
        align(picture, picture[::-1].copy())
    assert max(sizes) <= 640 * 2560


def test_tiny_pictures_are_refused():
    assert align(cv2.resize(as_thermal(heat()), (60, 45)), as_visible(scene())) is None


def test_a_thermal_view_much_smaller_than_supported_is_refused():
    true = placement(0.5, 250, 180)  # covers 12 % of the width
    assert align(thermal_view(heat(), true, (160, 120)), as_visible(scene())) is None


def test_a_thermal_picture_far_too_tall_for_the_visible_one_is_refused():
    assert align(as_thermal(heat(110, 440)), as_visible(scene())) is None


@pytest.mark.parametrize(
    ("matrix", "plausible"),
    [
        (placement(2.0, 5, 5, 3.0), True),
        (placement(2.0, 5, 5, 6.0), False),  # turned
        (np.array([[1.0, 0, 0], [0, 1.1, 0]]), False),  # stretched
        (np.array([[-1.0, 0, 0], [0, 1.0, 0]]), False),  # mirrored
    ],
)
def test_only_what_two_cameras_side_by_side_could_show_is_believed(matrix, plausible):
    assert alignment._plausible(matrix) is plausible


def test_nothing_is_returned_when_no_candidate_can_be_refined(monkeypatch):
    def diverges(*_):
        raise cv2.error("no convergence")

    monkeypatch.setattr(cv2, "findTransformECC", diverges)
    assert align(as_thermal(heat()), as_visible(scene())) is None


def test_a_degenerate_refinement_is_dropped(monkeypatch):
    monkeypatch.setattr(cv2, "findTransformECC", lambda *_: (0.9, np.zeros((2, 3), np.float32)))
    assert align(as_thermal(heat()), as_visible(scene())) is None


# ---- thermal pictures that are none ------------------------------------------------------------------------------

HERE = np.eye(2, 3)


def inferno(gray):
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def gray_of(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


@pytest.mark.parametrize(
    "fake",
    [
        lambda photo: photo,
        lambda photo: cv2.cvtColor(gray_of(photo), cv2.COLOR_GRAY2BGR),
        lambda photo: inferno(gray_of(photo)),
        lambda photo: inferno(255 - gray_of(photo)),
        lambda photo: inferno(photo[..., 2]),
        lambda photo: inferno(cv2.createCLAHE(3, (8, 8)).apply(gray_of(photo))),
        lambda photo: inferno(cv2.GaussianBlur(gray_of(photo), (0, 0), 1.5)),
        lambda photo: cv2.imdecode(cv2.imencode(".jpg", inferno(gray_of(photo)), [1, 30])[1], 1),
    ],
    ids=["same photo", "gray", "colour map", "inverted", "red channel", "contrast", "blurred", "recompressed"],
)
def test_a_recoloured_photo_is_recognised(fake):
    photo = as_visible(scene())
    assert made_from_visible(fake(photo), photo, HERE)


def test_a_recoloured_cut_out_is_recognised_where_it_lies():
    photo, true = as_visible(scene()), placement(1.5, 100, 70)
    cut = cv2.warpAffine(photo, true, (300, 220), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    assert made_from_visible(inferno(gray_of(cut)), photo, true)


@pytest.mark.parametrize("seed", range(6))
def test_a_thermal_picture_of_the_same_scene_is_not_taken_for_a_copy(seed):
    photo = as_visible(scene(seed=seed))
    assert not made_from_visible(as_thermal(heat(seed=seed)), photo, HERE)
    view = placement(1.5, 100, 70)
    assert not made_from_visible(thermal_view(heat(seed=seed), view, (300, 220)), photo, view)


def test_nothing_is_claimed_without_evidence():
    photo = as_visible(scene())
    assert not made_from_visible(inferno(gray_of(photo)), photo, placement(1.0, 630, 470)), "no shared area to speak of"
    flat = np.full((480, 640, 3), 120, np.uint8)
    assert not made_from_visible(flat, flat, HERE), "two blank pictures agree about nothing"
    assert not made_from_visible(thermal_frame(), gray_frame()[::-1], HERE)
