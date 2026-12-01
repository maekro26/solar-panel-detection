"""A tiny paired IR+RGB dataset for the tests: 16 images of 96x64 px with one or two boxes each."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

# No network, no analytics pings from Ultralytics while testing.
os.environ.setdefault("YOLO_OFFLINE", "1")

NAMES = ["hotspot", "dropping", "weed"]
SIZE = (96, 64)  # width, height


def write_dataset(root: Path, *, n_train: int = 8, n_val: int = 4, n_test: int = 4) -> Path:
    """Images, labels and splits under `root`; returns the dataset YAML."""
    rng = np.random.default_rng(0)
    for sub in ("rgb", "ir", "labels", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    ids = {"train": [], "val": [], "test": []}
    k = 0
    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(count):
            image_id = f"{k:04d}"
            k += 1
            ids[split].append(image_id)
            rows = []
            rgb = rng.integers(0, 80, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
            ir = rng.integers(0, 80, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
            for cls in rng.choice(len(NAMES), size=int(rng.integers(1, 3)), replace=False):
                cx, cy = rng.uniform(0.3, 0.7, 2)
                w, h = rng.uniform(0.2, 0.3, 2)
                x1, y1 = int((cx - w / 2) * SIZE[0]), int((cy - h / 2) * SIZE[1])
                x2, y2 = int((cx + w / 2) * SIZE[0]), int((cy + h / 2) * SIZE[1])
                (ir if cls == 0 else rgb)[y1:y2, x1:x2] = 255  # the defect shows in one modality
                rows.append(f"{cls} {cx:.4f} {cy:.4f} {w:.4f} {h:.4f}")
            cv2.imwrite(str(root / "rgb" / f"{image_id}.jpg"), rgb)
            cv2.imwrite(str(root / "ir" / f"{image_id}.jpg"), ir)
            (root / "labels" / f"{image_id}.txt").write_text("\n".join(rows) + "\n")
    for split, items in ids.items():
        (root / "splits" / f"{split}.txt").write_text("\n".join(items) + "\n")
    (root / "classes.txt").write_text("\n".join(NAMES) + "\n")
    config = root / "dataset.yaml"
    config.write_text("name: tiny\nclasses: classes.txt\nrgb: rgb\nir: ir\nlabels: labels\nsplits: splits\next: .jpg\n")
    return config


@pytest.fixture
def dataset_yaml(tmp_path: Path) -> Path:
    return write_dataset(tmp_path / "ds")


@pytest.fixture(scope="session")
def shared_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """For tests that only read the dataset (training runs, which are slow, share one)."""
    return write_dataset(tmp_path_factory.mktemp("shared"))
