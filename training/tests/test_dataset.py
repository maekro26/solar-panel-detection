import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from pvtrain import dataset as ds
from pvtrain.dataset import DatasetError, check_dataset, link_file, load_dataset, prepare

from .conftest import NAMES, write_dataset


@pytest.fixture
def spec(dataset_yaml):
    return load_dataset(dataset_yaml)


def edit(config: Path, **changes):
    raw = yaml.safe_load(config.read_text())
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    config.write_text(yaml.safe_dump(raw))


# ---- load_dataset -------------------------------------------------------------------------------------------------


def test_load_dataset(spec, dataset_yaml):
    assert spec.name == "tiny"
    assert spec.names == tuple(NAMES) and spec.nc == 3
    assert {k: len(v) for k, v in spec.splits.items()} == {"train": 8, "val": 4, "test": 4}
    assert spec.rgb_dir == (dataset_yaml.parent / "rgb").resolve()
    assert spec.image("ir", "0001") == spec.ir_dir / "0001.jpg"
    assert spec.label("0001") == spec.labels_dir / "0001.txt"
    assert spec.eval_split == "test"


def test_names_may_be_a_list_or_a_mapping(dataset_yaml):
    edit(dataset_yaml, classes=None, names=["a", "b"])
    assert load_dataset(dataset_yaml).names == ("a", "b")
    edit(dataset_yaml, names={0: "x", 1: "y", 2: "z"})
    assert load_dataset(dataset_yaml).names == ("x", "y", "z")


def test_ext_without_a_dot_is_accepted(dataset_yaml):
    edit(dataset_yaml, ext="png")
    assert load_dataset(dataset_yaml).ext == ".png"


def test_name_defaults_to_the_file_name(dataset_yaml):
    edit(dataset_yaml, name=None)
    assert load_dataset(dataset_yaml).name == "dataset"


def test_without_a_test_split_the_val_split_is_scored(dataset_yaml):
    (dataset_yaml.parent / "splits" / "test.txt").unlink()
    spec = load_dataset(dataset_yaml)
    assert "test" not in spec.splits and spec.eval_split == "val"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"classes": None}, "classes:"),
        ({"classes": "missing.txt"}, "classes file not found"),
        ({"names": []}, "no class names"),
        ({"rgb": None, "ir": None}, "`rgb:` and/or `ir:`"),
        ({"splits": None}, "`splits` is missing"),
        ({"labels": None}, "`labels` is missing"),
    ],
)
def test_bad_descriptions_are_explained(dataset_yaml, changes, message):
    edit(dataset_yaml, **changes)
    with pytest.raises(DatasetError, match=message):
        load_dataset(dataset_yaml)


def test_missing_file_and_wrong_shape(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(DatasetError, match="mapping"):
        load_dataset(bad)


def test_train_and_val_splits_are_required(dataset_yaml):
    (dataset_yaml.parent / "splits" / "val.txt").unlink()
    with pytest.raises(DatasetError, match="val.txt"):
        load_dataset(dataset_yaml)


def test_a_modality_the_dataset_lacks(dataset_yaml):
    edit(dataset_yaml, ir=None)
    spec = load_dataset(dataset_yaml)
    with pytest.raises(DatasetError, match="no 'ir' images"):
        spec.image("ir", "0000")
    assert spec.modalities("rgb") == ("rgb",)
    with pytest.raises(DatasetError, match="no 'ir' images"):
        spec.modalities("fused")


def test_modalities_order_puts_ir_first(spec):
    assert spec.modalities("fused") == ("ir", "rgb")
    assert spec.modalities("ir") == ("ir",)


# ---- check_dataset ------------------------------------------------------------------------------------------------


def test_a_good_dataset_passes(spec):
    report = check_dataset(spec, "fused")
    assert report.ok, report.text()
    assert report.images == {"train": 8, "val": 4, "test": 4}
    assert sum(report.boxes.values()) > 0
    assert "images: train 8" in report.text()


def test_single_stream_needs_only_its_own_images(dataset_yaml):
    edit(dataset_yaml, ir=None)
    spec = load_dataset(dataset_yaml)
    assert check_dataset(spec, "rgb").ok
    report = check_dataset(spec, "fused")
    assert not report.ok and "no 'ir' images" in report.errors[0]


def test_missing_images_are_counted(spec):
    spec.image("rgb", "0000").unlink()
    spec.image("ir", "0001").unlink()
    errors = check_dataset(spec, "fused").errors
    assert any("1 rgb images not found" in e and "0000" in e for e in errors)
    assert any("1 ir images not found" in e and "0001" in e for e in errors)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("0 0.5 0.5 0.2", "expected 5 values"),
        ("0 0.5 0.5 0.2 0.2 0.9", "expected 5 values"),
        ("x 0.5 0.5 0.2 0.2", "not numbers"),
        ("7 0.5 0.5 0.2 0.2", "not in 0..2"),
        ("0.5 0.5 0.5 0.2 0.2", "not in 0..2"),
        ("0 1.5 0.5 0.2 0.2", "fractions of the image"),
        ("0 0.5 0.5 0 0.2", "without area"),
    ],
)
def test_broken_label_lines(spec, line, message):
    spec.label("0000").write_text(line + "\n")
    errors = check_dataset(spec, "rgb").errors
    assert any("0000.txt" in e and message in e for e in errors), errors


def test_a_few_missing_labels_are_background_images(spec):
    spec.label("0000").unlink()
    report = check_dataset(spec, "rgb")
    assert report.ok
    assert any("1 images have no label file" in w for w in report.warnings)


def test_mostly_missing_labels_mean_the_wrong_folder(spec):
    for image_id in [*spec.splits["train"], spec.splits["val"][0]]:  # 9 of 16
        spec.label(image_id).unlink()
    errors = check_dataset(spec, "rgb").errors
    assert any("right folder" in e for e in errors)


def test_ids_shared_between_splits_are_a_leak(spec, dataset_yaml):
    splits = dataset_yaml.parent / "splits"
    (splits / "test.txt").write_text("0000\n0013\n")  # 0000 is in train
    errors = check_dataset(load_dataset(dataset_yaml), "rgb").errors
    assert any("1 ids are in both train and test (leak): 0000" in e for e in errors)


def test_empty_and_repeated_splits(dataset_yaml):
    splits = dataset_yaml.parent / "splits"
    (splits / "test.txt").write_text("")
    (splits / "val.txt").write_text("0008\n0008\n")
    report = check_dataset(load_dataset(dataset_yaml), "rgb")
    assert any("'test' is empty" in e for e in report.errors)
    assert any("'val' lists some ids more than once" in w for w in report.warnings)


def test_pairs_of_different_size_are_rejected(spec):
    cv2.imwrite(str(spec.image("rgb", "0002")), np.zeros((10, 20, 3), np.uint8))
    errors = check_dataset(spec, "fused").errors
    assert any("1 IR/RGB pairs differ in size" in e and "0002" in e for e in errors)
    assert check_dataset(spec, "ir").ok  # one modality alone does not care


def test_labels_with_no_boxes_at_all(spec):
    for image_id in {i for split in spec.splits.values() for i in split}:
        spec.label(image_id).write_text("")
    assert "no boxes at all" in check_dataset(spec, "rgb").errors[-1]


def test_a_class_without_boxes_is_a_warning(tmp_path):
    root = tmp_path / "ds"
    config = write_dataset(root)
    for label in (root / "labels").glob("*.txt"):
        label.write_text("".join(ln + "\n" for ln in label.read_text().splitlines() if not ln.startswith("2 ")))
    edit(config, names=NAMES, classes=None)
    report = check_dataset(load_dataset(config), "rgb")
    assert report.ok and any("class 'weed' has no boxes" in w for w in report.warnings)


def test_long_lists_of_offenders_are_cut_short():
    assert ds._examples(["a", "b", "c", "d"]) == "a, b, c, ..."
    assert ds._examples(["a"]) == "a"


# ---- prepare ------------------------------------------------------------------------------------------------------


def test_prepare_fused_layout(spec, tmp_path):
    data_yaml = prepare(spec, "fused", tmp_path / "work")
    out = data_yaml.parent
    assert out.name == "tiny-fused" and (out / ds.MARKER).exists()
    first = spec.splits["train"][0]
    assert (out / "images" / "train" / f"{first}.jpg").read_bytes() == spec.image("ir", first).read_bytes()
    assert (out / "images_rgb" / "train" / f"{first}.jpg").read_bytes() == spec.image("rgb", first).read_bytes()
    assert (out / "labels" / "train" / f"{first}.txt").is_file()
    data = yaml.safe_load(data_yaml.read_text())
    assert data["channels"] == 6 and data["train"] == "images/train" and data["test"] == "images/test"
    assert data["names"] == dict(enumerate(NAMES)) and Path(data["path"]) == out.resolve()


def test_prepare_single_stream_layout(spec, tmp_path):
    out = prepare(spec, "rgb", tmp_path / "work").parent
    first = spec.splits["train"][0]
    assert (out / "images" / "train" / f"{first}.jpg").read_bytes() == spec.image("rgb", first).read_bytes()
    assert not (out / "images_rgb").exists()
    assert yaml.safe_load((out / "data.yaml").read_text())["channels"] == 3


def test_prepare_leaves_out_a_missing_label_and_a_missing_test_split(dataset_yaml, tmp_path):
    (dataset_yaml.parent / "splits" / "test.txt").unlink()
    spec = load_dataset(dataset_yaml)
    spec.label("0000").unlink()
    data_yaml = prepare(spec, "ir", tmp_path / "work")
    assert not (data_yaml.parent / "labels" / "train" / "0000.txt").exists()
    assert "test" not in yaml.safe_load(data_yaml.read_text())


def test_prepare_starts_over_so_a_moved_id_cannot_linger(dataset_yaml, tmp_path):
    work = tmp_path / "work"
    out = prepare(load_dataset(dataset_yaml), "fused", work).parent
    assert (out / "images" / "train" / "0000.jpg").exists()
    splits = dataset_yaml.parent / "splits"
    train = (splits / "train.txt").read_text().split()
    (splits / "train.txt").write_text("\n".join(train[1:]) + "\n")
    (splits / "val.txt").write_text((splits / "val.txt").read_text() + "0000\n")
    prepare(load_dataset(dataset_yaml), "fused", work)
    assert not (out / "images" / "train" / "0000.jpg").exists()
    assert (out / "images" / "val" / "0000.jpg").exists()
    assert not (out / "images_rgb" / "train" / "0000.jpg").exists()


def test_prepare_will_not_touch_a_folder_it_did_not_make(spec, tmp_path):
    foreign = tmp_path / "work" / "tiny-fused"
    (foreign / "images").mkdir(parents=True)
    (foreign / "images" / "precious.txt").write_text("keep")
    with pytest.raises(DatasetError, match="not made by pvtrain"):
        prepare(spec, "fused", tmp_path / "work")
    assert (foreign / "images" / "precious.txt").exists()


def test_prepare_needs_the_images_the_network_reads(dataset_yaml, tmp_path):
    edit(dataset_yaml, rgb=None)
    with pytest.raises(DatasetError, match="no 'rgb' images"):
        prepare(load_dataset(dataset_yaml), "fused", tmp_path / "work")


# ---- link_file ----------------------------------------------------------------------------------------------------


def test_link_file_prefers_a_symlink(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x")
    link_file(src, tmp_path / "sub" / "b.txt")
    assert (tmp_path / "sub" / "b.txt").is_symlink()
    link_file(src, tmp_path / "sub" / "b.txt")  # already there: nothing happens


def test_link_file_falls_back_to_a_hard_link_then_a_copy(tmp_path, monkeypatch):
    src = tmp_path / "a.txt"
    src.write_text("x")

    def refuse(*_args, **_kwargs):
        raise OSError("not permitted")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    link_file(src, tmp_path / "hard.txt")
    assert not (tmp_path / "hard.txt").is_symlink()
    assert os.stat(tmp_path / "hard.txt").st_ino == os.stat(src).st_ino

    monkeypatch.setattr(os, "link", refuse)
    link_file(src, tmp_path / "copy.txt")
    assert (tmp_path / "copy.txt").read_text() == "x"
    assert os.stat(tmp_path / "copy.txt").st_ino != os.stat(src).st_ino
