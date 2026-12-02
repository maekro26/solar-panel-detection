import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest
from ultralytics.data import base as ultralytics_base
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.patches import imread as plain_imread

from pvtrain import paired
from pvtrain.dataset import load_dataset, prepare
from pvtrain.paired import PairedYOLODataset, install, partner_of, stacked


def write(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def pair(tmp_path):
    """.../images/train/a.png and its partner .../images_rgb/train/a.png (PNG: lossless, so pixels compare exactly)."""
    rng = np.random.default_rng(1)
    ir = write(tmp_path / "images" / "train" / "a.png", rng.integers(0, 255, (20, 30, 3), dtype=np.uint8))
    rgb = write(tmp_path / "images_rgb" / "train" / "a.png", rng.integers(0, 255, (20, 30, 3), dtype=np.uint8))
    return ir, rgb


def test_partner_of(pair, tmp_path):
    ir, rgb = pair
    assert partner_of(ir) == rgb
    assert partner_of(str(ir)) == rgb  # Ultralytics hands over strings
    assert partner_of(rgb) is None  # not under images/
    assert partner_of(write(tmp_path / "images" / "val" / "b.png", np.zeros((2, 2, 3), np.uint8))) is None
    assert partner_of(tmp_path / "elsewhere" / "train" / "a.png") is None


def test_an_image_with_a_partner_is_read_as_ir_then_rgb(pair):
    ir, rgb = pair
    image = stacked(plain_imread)(ir)
    assert image.shape == (20, 30, 6)
    assert np.array_equal(image[..., :3], plain_imread(ir))
    assert np.array_equal(image[..., 3:], plain_imread(rgb))


def test_an_image_without_a_partner_is_read_as_usual(pair, tmp_path):
    lone = write(tmp_path / "images" / "val" / "b.png", np.full((8, 8, 3), 7, np.uint8))
    assert stacked(plain_imread)(lone).shape == (8, 8, 3)
    assert stacked(plain_imread)(tmp_path / "images" / "train" / "missing.png") is None  # unreadable stays None


def test_a_partner_of_another_size_is_resized_not_fatal(pair):
    ir, rgb = pair
    write(rgb, np.full((10, 12, 3), 9, np.uint8))
    image = stacked(plain_imread)(ir)
    assert image.shape == (20, 30, 6) and (image[..., 3:] == 9).all()


def test_an_unreadable_partner_stops_the_run_with_its_name(pair):
    ir, rgb = pair
    rgb.write_bytes(b"not an image")
    with pytest.raises(FileNotFoundError, match="a.png"):
        stacked(plain_imread)(ir)


def test_grey_images_get_a_channel_axis(pair):
    ir, _ = pair
    grey = lambda _path, *_a, **_k: np.zeros((4, 5), np.uint8)  # noqa: E731
    assert stacked(grey)(ir).shape == (4, 5, 2)


def test_install_is_idempotent_and_leaves_the_original_alone():
    install()
    patched = ultralytics_base.imread
    install()
    assert ultralytics_base.imread is patched and patched.stacked is True


def test_a_built_dataset_changes_class_and_nothing_else():
    dataset = YOLODataset.__new__(YOLODataset)
    dataset.marker = 7
    assert paired._paired(dataset) is dataset
    assert type(dataset) is PairedYOLODataset and dataset.marker == 7


WORKER_SCRIPT = textwrap.dedent(
    """
    import sys
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    wrap = sys.argv[2] == "paired"
    if wrap:
        from pvtrain.paired import _paired  # imported here, in the parent only: workers must not need this line
    data = check_det_dataset(sys.argv[1])
    cfg = get_cfg(overrides={"imgsz": 64, "data": sys.argv[1]})
    dataset = build_yolo_dataset(cfg, data["train"], 2, data, mode="val", stride=32)
    if wrap:
        dataset = _paired(dataset)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, num_workers=2, collate_fn=dataset.collate_fn, multiprocessing_context="spawn"
    )
    print("CHANNELS", next(iter(loader))["img"].shape[1])
    """
)


@pytest.mark.parametrize(("which", "channels"), [("paired", 6), ("stock", 3)])
def test_spawned_dataloader_workers_read_six_channels(shared_dataset, tmp_path, which, channels):
    """A worker started by `spawn` (Windows, macOS) is a fresh interpreter. It must get the six-channel reader just
    from unpickling the dataset. The stock dataset class, run the same way, shows what happens without that."""
    data_yaml = prepare(load_dataset(shared_dataset), "fused", tmp_path / "work")
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", WORKER_SCRIPT, str(data_yaml), which],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert f"CHANNELS {channels}" in done.stdout, done.stdout + done.stderr[-2000:]
