"""Your dataset: a small YAML file that says where the images and labels are, checked and laid out for Ultralytics.

    name: dmpv
    classes: classes.txt            # one class name per line (or: names: [a, b, c])
    rgb: images_vis                 # <id>.jpg, visible light
    ir: images_ir_aligned           # <id>.jpg, thermal, registered to the RGB frame (a box fits both)
    labels: labels_aligned          # <id>.txt, YOLO format: class x_center y_center width height, all 0..1
    splits: splits                  # train.txt, val.txt and (optional) test.txt, one id per line

Paths are relative to the YAML file. Give `rgb`, `ir` or both: single-stream training needs its own images, the
dual-branch network needs both.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MARKER = ".pvtrain-prepared"  # present in every folder prepare() made, so it never deletes a folder it did not make
SPLITS = ("train", "val", "test")
EXAMPLES = 3  # how many offending files an error message names


class DatasetError(ValueError):
    """The dataset description or the files it points at are wrong."""


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    names: tuple[str, ...]
    labels_dir: Path
    splits: dict[str, tuple[str, ...]]
    rgb_dir: Path | None = None
    ir_dir: Path | None = None
    ext: str = ".jpg"

    @property
    def nc(self) -> int:
        return len(self.names)

    def image(self, modality: str, image_id: str) -> Path:
        folder = self.rgb_dir if modality == "rgb" else self.ir_dir
        if folder is None:
            raise DatasetError(f"this dataset has no {modality!r} images (set `{modality}:` in its YAML)")
        return folder / f"{image_id}{self.ext}"

    def label(self, image_id: str) -> Path:
        return self.labels_dir / f"{image_id}.txt"

    def modalities(self, inputs: str) -> tuple[str, ...]:
        """The image folders a network reading `inputs` needs; the first is the one Ultralytics scans."""
        wanted = ("ir", "rgb") if inputs == "fused" else (inputs,)
        for modality in wanted:
            if (self.rgb_dir if modality == "rgb" else self.ir_dir) is None:
                raise DatasetError(f"this dataset has no {modality!r} images (set `{modality}:` in its YAML)")
        return wanted

    @property
    def eval_split(self) -> str:
        return "test" if "test" in self.splits else "val"


@dataclass
class DatasetReport:
    images: dict[str, int] = field(default_factory=dict)  # split -> number of images
    boxes: dict[str, int] = field(default_factory=dict)  # class name -> number of boxes, all splits
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        lines = ["images: " + ", ".join(f"{k} {v}" for k, v in self.images.items())]
        lines.append("boxes:  " + ", ".join(f"{k} {v}" for k, v in self.boxes.items()))
        lines += [f"WARNING {w}" for w in self.warnings] + [f"ERROR   {e}" for e in self.errors]
        return "\n".join(lines)


def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_dataset(path: str | Path) -> DatasetSpec:
    """Read a dataset YAML (see the module docstring). Only the description is read, no images."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"dataset file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DatasetError(f"{path} must be a YAML mapping")
    here = path.parent

    def folder(key: str, *, required: bool = False) -> Path | None:
        value = raw.get(key)
        if value is None:
            if required:
                raise DatasetError(f"{path}: `{key}` is missing")
            return None
        return (here / str(value)).resolve()

    if raw.get("names") is not None:
        raw_names = raw["names"]
        names = tuple(str(n) for n in (raw_names.values() if isinstance(raw_names, dict) else raw_names))
    elif raw.get("classes") is not None:
        classes_file = folder("classes")
        if classes_file is None or not classes_file.is_file():
            raise DatasetError(f"{path}: classes file not found: {classes_file}")
        names = tuple(_read_lines(classes_file))
    else:
        raise DatasetError(f"{path}: give `classes:` (a file) or `names:` (a list)")
    if not names:
        raise DatasetError(f"{path}: no class names")

    rgb_dir, ir_dir = folder("rgb"), folder("ir")
    if rgb_dir is None and ir_dir is None:
        raise DatasetError(f"{path}: give `rgb:` and/or `ir:` (folders of images)")

    splits_dir = folder("splits", required=True)
    splits: dict[str, tuple[str, ...]] = {}
    for split in SPLITS:
        file = splits_dir / f"{split}.txt"
        if file.is_file():
            splits[split] = tuple(_read_lines(file))
    for needed in ("train", "val"):
        if needed not in splits:
            raise DatasetError(f"{path}: {splits_dir / (needed + '.txt')} not found")

    ext = str(raw.get("ext", ".jpg"))
    return DatasetSpec(
        name=str(raw.get("name") or path.stem),
        names=names,
        labels_dir=folder("labels", required=True),  # type: ignore[arg-type]
        splits=splits,
        rgb_dir=rgb_dir,
        ir_dir=ir_dir,
        ext=ext if ext.startswith(".") else f".{ext}",
    )


def _examples(items: list[str]) -> str:
    shown = ", ".join(items[:EXAMPLES])
    return f"{shown}, ..." if len(items) > EXAMPLES else shown


def _check_label(text: str, nc: int) -> str | None:
    """The first thing wrong with one label line, or None."""
    parts = text.split()
    if len(parts) != 5:
        return f"expected 5 values (class x y w h), got {len(parts)}: {text[:40]!r}"
    try:
        cls = float(parts[0])
        x, y, w, h = (float(p) for p in parts[1:])
    except ValueError:
        return f"not numbers: {text[:40]!r}"
    if cls != int(cls) or not 0 <= cls < nc:
        return f"class {parts[0]} is not in 0..{nc - 1}"
    if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
        return f"coordinates must be fractions of the image (0..1): {text[:40]!r}"
    if w <= 0 or h <= 0:
        return f"box without area: {text[:40]!r}"
    return None


def check_dataset(spec: DatasetSpec, inputs: str = "fused") -> DatasetReport:
    """Everything that would otherwise show up as a silently bad training run: missing or misaligned images, labels
    that are broken or missing, ids shared between splits. Reads label files and image headers, not pixels."""
    report = DatasetReport(images={k: len(v) for k, v in spec.splits.items()})
    report.boxes = {n: 0 for n in spec.names}
    try:
        modalities = spec.modalities(inputs)
    except DatasetError as e:
        report.errors.append(str(e))
        return report

    ids = [i for split in spec.splits.values() for i in split]
    for split, items in spec.splits.items():
        if not items:
            report.errors.append(f"split {split!r} is empty")
        if len(set(items)) != len(items):
            report.warnings.append(f"split {split!r} lists some ids more than once")
    names = list(spec.splits)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            shared = sorted(set(spec.splits[names[a]]) & set(spec.splits[names[b]]))
            if shared:
                report.errors.append(
                    f"{len(shared)} ids are in both {names[a]} and {names[b]} (leak): {_examples(shared)}"
                )

    for modality in modalities:
        missing = [i for i in ids if not spec.image(modality, i).is_file()]
        if missing:
            report.errors.append(f"{len(missing)} {modality} images not found, e.g. {_examples(missing)}")

    no_label = []
    for image_id in dict.fromkeys(ids):
        label = spec.label(image_id)
        if not label.is_file():
            no_label.append(image_id)
            continue
        bad = None
        for text in _read_lines(label):
            bad = _check_label(text, spec.nc)
            if bad:
                report.errors.append(f"{label.name}: {bad}")
                break
            report.boxes[spec.names[int(float(text.split()[0]))]] += 1
    if no_label:
        share = len(no_label) / max(len(set(ids)), 1)
        message = f"{len(no_label)} images have no label file (read as background), e.g. {_examples(no_label)}"
        if share > 0.5:
            report.errors.append(f"{message}: is `labels:` the right folder?")
        else:
            report.warnings.append(message)
    if not any(report.boxes.values()) and not report.errors:
        report.errors.append("no boxes at all in the labels")
    for name, count in report.boxes.items():
        if count == 0 and not report.errors:
            report.warnings.append(f"class {name!r} has no boxes")

    if len(modalities) == 2:
        report.errors += _misaligned(spec, ids, modalities)
    return report


def _misaligned(spec: DatasetSpec, ids: list[str], modalities: tuple[str, ...]) -> list[str]:
    """One box must fit both images, so the two must have the same size (and be registered, which only you can tell)."""
    from PIL import Image

    different = []
    for image_id in dict.fromkeys(ids):
        paths = [spec.image(m, image_id) for m in modalities]
        if not all(p.is_file() for p in paths):
            continue  # already reported as missing
        sizes = set()
        for path in paths:
            with Image.open(path) as image:
                sizes.add(image.size)
        if len(sizes) > 1:
            different.append(image_id)
    if different:
        return [f"{len(different)} IR/RGB pairs differ in size, so they are not registered: {_examples(different)}"]
    return []


def link_file(src: Path, dst: Path) -> None:
    """A symlink, else a hard link, else a copy: Windows without Developer Mode refuses symlinks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:  # another drive
            shutil.copyfile(src, dst)


def prepare(spec: DatasetSpec, inputs: str, out_root: str | Path) -> Path:
    """Lay the dataset out the way Ultralytics wants it and return its data.yaml.

        <out_root>/<name>-<inputs>/images/<split>/<id>.jpg     IR for 'ir' and 'fused', RGB for 'rgb'
                                  images_rgb/<split>/<id>.jpg  the RGB partner of each image ('fused' only)
                                  labels/<split>/<id>.txt

    Links, not copies, where the system allows it. The folder is rebuilt every time, so an id moved between splits
    cannot linger in its old one."""
    modalities = spec.modalities(inputs)
    out = Path(out_root) / f"{spec.name}-{inputs}"
    if out.exists() and not (out / MARKER).exists():
        raise DatasetError(f"{out} exists and was not made by pvtrain; choose another --data-dir")
    for sub in ("images", "images_rgb", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("made by pvtrain; safe to delete\n")

    for split, ids in spec.splits.items():
        for image_id in ids:
            link_file(spec.image(modalities[0], image_id), out / "images" / split / f"{image_id}{spec.ext}")
            if inputs == "fused":
                link_file(spec.image("rgb", image_id), out / "images_rgb" / split / f"{image_id}{spec.ext}")
            if spec.label(image_id).is_file():
                link_file(spec.label(image_id), out / "labels" / split / f"{image_id}.txt")

    data = {"path": out.resolve().as_posix(), "channels": 6 if inputs == "fused" else 3}
    data.update({split: f"images/{split}" for split in spec.splits})
    data["names"] = dict(enumerate(spec.names))
    target = out / "data.yaml"
    target.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target
