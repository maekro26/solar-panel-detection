"""Train a detector, score it on the held-out split, and put the weights where the service reads them."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .arch import ArchSpec, dual_model, get_arch, model_size
from .dataset import DatasetError, DatasetSpec, check_dataset, load_dataset, prepare
from .paired import PairedTrainer, PairedValidator
from .recipes import get_recipe, train_args

RESULT_FILE = "result.json"


@dataclass
class TrainConfig:
    dataset: Path
    arch: str = "gate_p2"  # a key of arch.ARCHS
    base: str = "yolov8n"  # the single-stream YOLO the network is built from: yolov8n, yolo12n, ...
    recipe: str = "quick"  # a key of recipes.RECIPES
    epochs: int | None = None  # None: the recipe's
    imgsz: int = 640
    batch: int = 16
    device: str = "auto"  # auto: the first CUDA card, else Apple MPS, else CPU
    fraction: float = 1.0  # use only this share of the training images (1.0 = all; small for a quick check)
    workers: int | None = None  # dataloader processes; None: the Ultralytics default
    weights: str | None = None  # a single-stream .pt to start from; None: <base>.pt, which Ultralytics downloads
    scratch: bool = False  # start from random weights instead
    name: str | None = None  # run folder name; default <base>_<arch>
    project: Path = Path("runs")
    data_dir: Path = Path("data")
    seed: int = 0
    check: bool = True  # check the dataset first and stop on errors
    cache: str | bool | None = None  # None: RAM where that is safe
    extra: dict[str, Any] = field(default_factory=dict)  # any other Ultralytics training argument, applied last


def run_name(cfg: TrainConfig) -> str:
    if cfg.name:
        return cfg.name
    return "_".join([cfg.base, cfg.arch, *([str(cfg.imgsz)] if cfg.imgsz != 640 else [])])


def pick_device(device: str) -> str:
    """auto -> the first CUDA card, else Apple MPS, else CPU."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def resumable(last: Path) -> bool:
    """An interrupted run leaves a last.pt that still carries its epoch; a finished one is stripped to -1."""
    import torch

    # weights_only=False: an Ultralytics checkpoint pickles the model object. Only ever our own runs/ file.
    return last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) >= 0  # noqa: S614


def score(model: Any, data_yaml: Path, spec: ArchSpec, ds: DatasetSpec, *, split: str, imgsz: int, device: str) -> dict:
    """Ultralytics validation of a loaded model on one split: mAP50, mAP50-95, speed, AP50 per class."""
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        device=device,
        plots=False,
        validator=PairedValidator if spec.dual else None,
    )
    return {
        "split": split,
        "map50": float(metrics.box.map50),
        "map": float(metrics.box.map),
        "ms": float(metrics.speed["inference"]),
        "ap50": {ds.names[int(c)]: float(v) for c, v in zip(metrics.box.ap_class_index, metrics.box.ap50, strict=True)},
    }


def train(cfg: TrainConfig, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Train one network and return (and save, as <run>/result.json) its scores on the held-out split.

    A finished run is returned from its result.json without training again; an interrupted one resumes from its
    last checkpoint. Delete the run folder to start over."""
    spec = get_arch(cfg.arch)
    recipe = get_recipe(cfg.recipe)
    ds = load_dataset(cfg.dataset)
    if cfg.check:
        report = check_dataset(ds, spec.inputs)
        log(report.text())
        if not report.ok:
            raise DatasetError("the dataset has errors (above); fix them, or pass check=False to train anyway")

    name = run_name(cfg)
    run_dir = Path(cfg.project) / name
    result_file = run_dir / RESULT_FILE
    if result_file.exists():
        log(f"{name}: finished before, see {result_file}")
        return json.loads(result_file.read_text())

    data_yaml = prepare(ds, spec.inputs, cfg.data_dir)
    device = pick_device(cfg.device)

    from ultralytics import YOLO

    last = run_dir / "weights" / "last.pt"
    resume = resumable(last)
    if resume:
        net = YOLO(str(last))
    else:
        net = YOLO(f"{cfg.base}.yaml" if cfg.scratch else (cfg.weights or f"{cfg.base}.pt"))
        if spec.dual:
            net.model = dual_model(net.model, spec.fusion, spec.p2)
            have, total = net.model.pretrained_tensors
            log(f"dual-branch: {have}/{total} tensors start from pretrained weights")

    # A RAM cache is copied into every dataloader worker. Ultralytics uses workers only on CUDA; there the
    # 6-channel images (twice the size) are read from disk instead.
    cache = cfg.cache if cfg.cache is not None else ("ram" if not spec.dual or device in ("mps", "cpu") else False)
    trainer = PairedTrainer if spec.dual else None
    if resume:
        net.train(resume=True, trainer=trainer)
    else:
        extra = {} if cfg.workers is None else {"workers": cfg.workers}
        net.train(
            data=str(data_yaml),
            imgsz=cfg.imgsz,
            batch=cfg.batch,
            device=device,
            cache=cache,
            project=str(Path(cfg.project).resolve()),
            name=name,
            exist_ok=True,
            seed=cfg.seed,
            plots=False,
            fraction=cfg.fraction,
            trainer=trainer,
            **train_args(recipe, cfg.epochs),
            **extra,
            **cfg.extra,
        )

    best = YOLO(str(last.with_name("best.pt")))
    params, gflops = model_size(best.model, spec.channels, cfg.imgsz)
    result = {
        "name": name,
        **{k: v for k, v in asdict(cfg).items() if k in ("base", "arch", "recipe", "imgsz")},
        "inputs": spec.inputs,
        "fusion": spec.fusion,
        "p2": spec.p2,
        "device": device,
        "epochs": cfg.epochs if cfg.epochs is not None else recipe.epochs,
        # Ultralytics halves the batch by itself when the first epoch runs out of memory: record what was used
        "batch": (best.ckpt or {}).get("train_args", {}).get("batch", cfg.batch),
        "params": params,
        "gflops": gflops,
        **score(best, data_yaml, spec, ds, split=ds.eval_split, imgsz=cfg.imgsz, device=device),
    }
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=1))
    log(f"{name}: mAP50 {result['map50']:.3f} on {result['split']}; saved {result_file}")
    return result


def evaluate(
    weights: str | Path,
    dataset: Path,
    arch: str,
    *,
    split: str | None = None,
    imgsz: int = 640,
    device: str = "auto",
    data_dir: Path = Path("data"),
) -> dict[str, Any]:
    """Score existing weights on a split of a dataset (default: its test split, else val)."""
    from ultralytics import YOLO

    spec = get_arch(arch)
    ds = load_dataset(dataset)
    data_yaml = prepare(ds, spec.inputs, data_dir)
    return score(
        YOLO(str(weights)), data_yaml, spec, ds, split=split or ds.eval_split, imgsz=imgsz, device=pick_device(device)
    )


class InstallError(RuntimeError):
    """The trained weights cannot be put into the service."""


def install_weights(run_dir: str | Path, weights_dir: str | Path, name: str | None = None) -> Path:
    """Copy a finished single-stream run's best.pt into the service's weights folder as <name>.pt.

    The name defaults to <base>_<ir|rgb>, which is what the backend's detectors look for. A dual-branch network takes
    an IR and an RGB image at once; the service has pair detectors for one kind only, installed by hand (README)."""
    run = Path(run_dir)
    result_file = run / RESULT_FILE
    if not result_file.is_file():
        raise InstallError(f"{run} has no {RESULT_FILE}: is the run finished?")
    result = json.loads(result_file.read_text())
    if result["inputs"] == "fused":
        raise InstallError("a dual-branch (IR+RGB) network needs both images at once: see training/README.md")
    source = run / "weights" / "best.pt"
    if not source.is_file():
        raise InstallError(f"{source} not found")
    target = Path(weights_dir) / f"{name or result['base'] + '_' + result['inputs']}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target
