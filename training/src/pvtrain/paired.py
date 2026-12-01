"""Reading an IR image and its RGB partner as one 6-channel image, in the main process and in dataloader workers.

Ultralytics reads one file per image. `prepare()` puts the IR image at images/<split>/<id>.jpg and its RGB partner at
images_rgb/<split>/<id>.jpg; the image reader installed here returns the two stacked (IR in channels 0-2, RGB in 3-5)
whenever the partner exists.

Dataloader workers started by `spawn` (Windows, macOS) import only what the dataset object needs. So the dataset class
used for 6-channel training lives in this module: unpickling it in a worker imports this module, and importing this
module installs the reader. No environment variable, and no dependence on which script started the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics.data import base as _base
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

PARTNER_DIR = "images_rgb"


def partner_of(image: str | Path) -> Path | None:
    """.../images/<split>/<id>.jpg -> .../images_rgb/<split>/<id>.jpg when that file exists, else None."""
    path = Path(image)
    split_dir = path.parent
    if split_dir.parent.name != "images":
        return None
    partner = split_dir.parent.parent / PARTNER_DIR / split_dir.name / path.name
    return partner if partner.is_file() else None


def stacked(read: Any) -> Any:
    """Wrap an Ultralytics `imread` so that an image with an RGB partner comes back as IR + RGB, six channels."""

    def imread(filename: Any, *args: Any, **kwargs: Any) -> Any:
        image = read(filename, *args, **kwargs)
        partner = partner_of(filename)
        if image is None or partner is None:
            return image
        other = read(partner, *args, **kwargs)
        if other is None:
            raise FileNotFoundError(f"cannot read {partner}, the RGB partner of {filename}")
        if other.shape[:2] != image.shape[:2]:  # `pvtrain check` rejects this; do not crash a long run over it
            other = cv2.resize(other, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = image[..., None]
        if other.ndim == 2:
            other = other[..., None]
        return np.concatenate([image, other], axis=2)

    imread.stacked = True  # type: ignore[attr-defined]
    return imread


def install() -> None:
    """Make Ultralytics' dataset code read IR+RGB pairs. Safe to call again."""
    if not getattr(_base.imread, "stacked", False):
        _base.imread = stacked(_base.imread)


install()  # on import, so that a worker that unpickles PairedYOLODataset has the reader


class PairedYOLODataset(YOLODataset):
    """A YOLODataset that reads IR+RGB pairs. It adds nothing: it exists so that workers import this module."""


def _paired(dataset: Any) -> Any:
    # build_dataset of the stock classes builds a YOLODataset with the right arguments for the Ultralytics version;
    # changing its class keeps that, and a pickled copy then names this module.
    dataset.__class__ = PairedYOLODataset
    return dataset


class PairedTrainer(DetectionTrainer):
    """DetectionTrainer for 6-channel IR+RGB images."""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None) -> Any:
        return _paired(super().build_dataset(img_path, mode, batch))


class PairedValidator(DetectionValidator):
    """DetectionValidator for 6-channel IR+RGB images (for `model.val(validator=PairedValidator)`)."""

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None) -> Any:
        return _paired(super().build_dataset(img_path, mode, batch))
