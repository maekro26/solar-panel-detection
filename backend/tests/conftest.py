"""Shared test tools. No trained weights are needed: FakeBackend stands in for a YOLO model, and every picture and
video is made here from numbers."""

import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pvinspect.api import create_app
from pvinspect.config import Settings
from pvinspect.detection import SPECS, Detection, DetectorRegistry

HOTSPOT = Detection(box=(10.0, 10.0, 50.0, 50.0), cls="Single Hotspot", conf=0.9)
DROPPING = Detection(box=(60.0, 60.0, 100.0, 100.0), cls="Bird Droppings", conf=0.8)
DEFAULT_DETECTIONS = (HOTSPOT, DROPPING)

DetectionsFn = Callable[[np.ndarray, int], Sequence[Detection]]


class FakeBackend:
    """Returns the boxes it was told to, like a model that always sees the same thing."""

    def __init__(self, path: Path, detections: Sequence[Detection] | DetectionsFn = DEFAULT_DETECTIONS):
        self.path, self.detections, self.calls = path, detections, []

    def predict(self, image: np.ndarray, *, conf: float, iou: float, imgsz: int) -> list[Detection]:
        self.calls.append({"shape": image.shape, "conf": conf, "iou": iou, "imgsz": imgsz})
        self.image = image
        found = self.detections(image, len(self.calls) - 1) if callable(self.detections) else self.detections
        return [d.model_copy() for d in found if d.conf >= conf]


class FakeSource:
    """A frame source that plays a list of frames. `gate` holds every read until the test opens it."""

    def __init__(
        self,
        frames: Sequence[np.ndarray],
        *,
        fps: float = 10.0,
        frame_count: int | None = None,
        delay: float = 0.0,
        gate: threading.Event | None = None,
    ):
        self._frames = list(frames)
        self.fps = fps
        self.frame_count = len(self._frames) if frame_count is None else frame_count
        self.delay, self.gate = delay, gate
        self.released = False

    def read(self) -> np.ndarray | None:
        if self.gate is not None:
            assert self.gate.wait(10), "the test never opened the gate"
        if self.delay:
            time.sleep(self.delay)
        return self._frames.pop(0) if self._frames else None

    def release(self) -> None:
        self.released = True


def thermal_frame(w: int = 160, h: int = 120) -> np.ndarray:
    """A false-colour thermal picture: purple to yellow, no greens or blues."""
    ramp = np.tile(np.linspace(70, 215, w, dtype=np.uint8), (h, 1))
    return cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)


def gray_frame(w: int = 160, h: int = 120) -> np.ndarray:
    """A white-hot thermal picture: three equal channels."""
    ramp = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    return cv2.cvtColor(ramp, cv2.COLOR_GRAY2BGR)


def visible_frame(w: int = 160, h: int = 120) -> np.ndarray:
    """Grass under a blue sky."""
    frame = np.zeros((h, w, 3), np.uint8)
    frame[: h // 2] = (200, 120, 40)
    frame[h // 2 :] = (40, 160, 60)
    return frame


def scene(w: int = 640, h: int = 480, seed: int = 0, tones: int = 0) -> np.ndarray:
    """An irregular gray scene (tables of different sizes, roads): something that fits itself in one place only.
    `tones` changes how bright each thing is, not where it is."""
    where, how = np.random.default_rng(seed), np.random.default_rng([seed, tones])
    gray = np.full((h, w), 90, np.uint8)
    for _ in range(40):
        x, y = int(where.integers(0, w)), int(where.integers(0, h))
        bw, bh = int(where.integers(w // 30, w // 6)), int(where.integers(h // 30, h // 6))
        cv2.rectangle(gray, (x, y), (x + bw, y + bh), int(how.integers(20, 235)), -1)
    return gray


def heat(w: int = 640, h: int = 480, seed: int = 0) -> np.ndarray:
    """The same scene by temperature: the same things in the same places, as warm as they happen to be."""
    return scene(w, h, seed, tones=1)


def as_visible(gray: np.ndarray) -> np.ndarray:
    """A bluish-green picture of the scene, with fine detail (grass, cell lines) that heat does not show."""
    h, w = gray.shape
    grain = np.random.default_rng(7).integers(-25, 26, (h, w))
    grain[::6] += 30
    grain[:, ::6] += 30
    gray = np.clip(gray.astype(int) + grain, 0, 255).astype(np.uint8)
    return cv2.merge([gray, cv2.add(gray // 2, 60), gray // 3])


def as_thermal(gray: np.ndarray) -> np.ndarray:
    """A false-colour thermal picture: soft, with its own noise."""
    noise = np.random.default_rng(8).normal(0, 2, gray.shape)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.5) * 0.6 + 60 + noise
    return cv2.applyColorMap(np.clip(soft, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def thermal_view(gray: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """What a thermal camera sees when `matrix` (2x3) takes its pixels to the scene's."""
    return as_thermal(cv2.warpAffine(gray, matrix, size, flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP))


def jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return buf.tobytes()


def png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def write_video(path: Path, frames: Sequence[np.ndarray], fps: float = 10.0) -> Path:
    """An MJPEG AVI: the one codec every OpenCV build can write."""
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def wait_until(check: Callable[[], object], timeout: float = 10.0) -> object:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("the condition did not come true in time")


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must come from the test, not from whatever PV_* the shell has."""
    for name in list(os.environ):
        if name.startswith("PV_"):
            monkeypatch.delenv(name)


@pytest.fixture
def weights_dir(tmp_path: Path) -> Path:
    """A weights directory holding a (fake) file for every model."""
    directory = tmp_path / "weights"
    directory.mkdir()
    for spec in SPECS:
        for name in [*spec.weights.values(), *([spec.pair] if spec.pair else [])]:
            (directory / f"{name}.pt").write_bytes(b"not a real model")
    return directory


@pytest.fixture
def backends() -> dict[str, FakeBackend]:
    """The fake models loaded so far, by weights name."""
    return {}


@pytest.fixture
def registry(weights_dir: Path, backends: dict[str, FakeBackend]) -> DetectorRegistry:
    def loader(path: Path) -> FakeBackend:
        backends[path.stem] = FakeBackend(path)
        return backends[path.stem]

    return DetectorRegistry(weights_dir, loader=loader)


@pytest.fixture
def settings(tmp_path: Path, weights_dir: Path) -> Settings:
    return Settings(
        weights_dir=weights_dir,
        work_dir=tmp_path / "work",
        stream_max_fps=1000,
        stream_max_retries=0,
        stream_retry_delay_s=0.01,
    )


@pytest.fixture
def client(settings: Settings, registry: DetectorRegistry) -> Iterator[TestClient]:
    with TestClient(create_app(settings, registry=registry)) as test_client:
        yield test_client
