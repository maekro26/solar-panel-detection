"""Finding how a thermal image lies on a visible one, on made-up scenes with a known answer."""

import cv2
import numpy as np
import pytest

from pvinspect import alignment
from pvinspect.alignment import align, corners, transform

from .conftest import as_thermal, as_visible, scene, thermal_view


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
    gray, true = scene(), placement(scale, x, y, degrees)
    found = align(thermal_view(gray, true, size), as_visible(gray))
    assert found is not None
    assert error(found, true, size) < 5
    assert found.sure and 0.3 < found.score <= 1


def test_brightness_does_not_matter_and_neither_does_gray_or_colour():
    gray, true = scene(), placement(1.5, 100, 70)
    cold = cv2.warpAffine(gray, true, (300, 220), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    for thermal in (cold, 255 - cold):
        found = align(cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR), as_visible(gray))
        assert found is not None and error(found, true, (300, 220)) < 5


def test_different_scenes_are_refused():
    for seed in range(1, 6):
        assert align(as_thermal(scene(seed=seed)), as_visible(scene(seed=seed + 100))) is None


def test_identical_modules_everywhere_are_refused_because_the_next_one_fits_as_well():
    gray = np.full((480, 640), 60, np.uint8)
    gray[::40] = gray[1::40] = 220
    gray[:, ::40] = gray[:, 1::40] = 220
    view = thermal_view(gray, placement(1.0, 160, 120), (320, 240))
    assert align(view, as_visible(gray)) is None


@pytest.mark.parametrize("side", ["thermal", "visible", "both"])
def test_pictures_without_structure_are_refused(side):
    flat, gray = np.full((480, 640), 120, np.uint8), scene()
    thermal = as_thermal(flat if side != "visible" else gray)
    visible = as_visible(flat if side != "thermal" else gray)
    assert align(thermal, visible) is None


def test_tiny_pictures_are_refused():
    gray = scene()
    assert align(cv2.resize(as_thermal(gray), (60, 45)), as_visible(gray)) is None


def test_a_thermal_view_much_smaller_than_supported_is_refused():
    gray, true = scene(), placement(0.5, 250, 180)  # covers 12 % of the width
    assert align(thermal_view(gray, true, (160, 120)), as_visible(gray)) is None


def test_a_thermal_picture_far_too_tall_for_the_visible_one_is_refused():
    assert align(as_thermal(scene(100, 900)), as_visible(scene())) is None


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
    gray = scene()
    assert align(as_thermal(gray), as_visible(gray)) is None


def test_a_degenerate_refinement_is_dropped(monkeypatch):
    monkeypatch.setattr(cv2, "findTransformECC", lambda *_: (0.9, np.zeros((2, 3), np.float32)))
    gray = scene()
    assert align(as_thermal(gray), as_visible(gray)) is None
