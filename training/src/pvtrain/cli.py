"""Command line:  python -m pvtrain <command> --help"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from .arch import ARCHS, get_arch, summarize
from .dataset import DatasetError, check_dataset, load_dataset
from .recipes import RECIPES
from .report import load_results, results_table
from .train import InstallError, TrainConfig, evaluate, install_weights, train


def _setting(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, yaml.safe_load(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pvtrain", description="Train PV defect detectors.")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="check a dataset before training on it")
    check.add_argument("--dataset", type=Path, required=True)
    check.add_argument("--arch", choices=list(ARCHS), default="gate_p2", help="decides which images are needed")

    arch = commands.add_parser("arch", help="size and shape of a network (no data needed)")
    arch.add_argument("--arch", choices=list(ARCHS), default="gate_p2")
    arch.add_argument("--base", default="yolov8n")
    arch.add_argument("--imgsz", type=int, default=640)
    arch.add_argument("--nc", type=int, default=6, help="number of classes")
    arch.add_argument("--all", action="store_true", help="every named network")

    fit = commands.add_parser("train", help="train one network and score it on the test split")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--arch", choices=list(ARCHS), default="gate_p2")
    fit.add_argument("--base", default="yolov8n", help="yolov8n, yolo12n, ... (anything Ultralytics has a .yaml for)")
    fit.add_argument("--recipe", choices=list(RECIPES), default="quick")
    fit.add_argument("--epochs", type=int, help="override the recipe's epochs")
    fit.add_argument("--imgsz", type=int, default=640)
    fit.add_argument("--batch", type=int, default=16)
    fit.add_argument("--device", default="auto", help="auto, cpu, mps, 0, 0,1, ...")
    fit.add_argument("--fraction", type=float, default=1.0, help="share of the training images to use")
    fit.add_argument("--workers", type=int, help="dataloader processes")
    fit.add_argument("--weights", help="a single-stream .pt to start from (default <base>.pt)")
    fit.add_argument("--scratch", action="store_true", help="start from random weights")
    fit.add_argument("--name", help="run folder name (default <base>_<arch>)")
    fit.add_argument("--project", type=Path, default=Path("runs"))
    fit.add_argument("--data-dir", type=Path, default=Path("data"))
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--no-check", action="store_true", help="skip the dataset check")
    fit.add_argument(
        "--set",
        dest="extra",
        type=_setting,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="any other Ultralytics training argument, e.g. --set patience=50 --set mosaic=0",
    )

    val = commands.add_parser("val", help="score existing weights on a split")
    val.add_argument("--weights", type=Path, required=True)
    val.add_argument("--dataset", type=Path, required=True)
    val.add_argument("--arch", choices=list(ARCHS), required=True, help="what the weights are")
    val.add_argument("--split", choices=["train", "val", "test"])
    val.add_argument("--imgsz", type=int, default=640)
    val.add_argument("--device", default="auto")
    val.add_argument("--data-dir", type=Path, default=Path("data"))

    report = commands.add_parser("report", help="a table of all finished runs in a folder")
    report.add_argument("--runs", type=Path, default=Path("runs"))

    install = commands.add_parser("install", help="copy a single-stream run's weights into the service's folder")
    install.add_argument("--run", type=Path, required=True)
    install.add_argument("--weights-dir", type=Path, default=Path("../weights"))
    install.add_argument("--name", help="file name without .pt (default <base>_<ir|rgb>)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (DatasetError, InstallError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "check":
        report = check_dataset(load_dataset(args.dataset), get_arch(args.arch).inputs)
        print(report.text())
        return 0 if report.ok else 1
    if args.command == "arch":
        names = list(ARCHS) if args.all else [args.arch]
        for name in names:
            print(json.dumps({"arch": name, **summarize(args.base, ARCHS[name], args.imgsz, args.nc)}))
        return 0
    if args.command == "train":
        cfg = TrainConfig(
            dataset=args.dataset, arch=args.arch, base=args.base, recipe=args.recipe, epochs=args.epochs,
            imgsz=args.imgsz, batch=args.batch, device=args.device, fraction=args.fraction, workers=args.workers,
            weights=args.weights, scratch=args.scratch, name=args.name, project=args.project,
            data_dir=args.data_dir, seed=args.seed, check=not args.no_check, extra=dict(args.extra),
        )  # fmt: skip
        result = train(cfg)
        print(json.dumps({k: result[k] for k in ("name", "split", "map50", "map", "params", "gflops")}))
        return 0
    if args.command == "val":
        scores = evaluate(args.weights, args.dataset, args.arch, split=args.split, imgsz=args.imgsz,
                          device=args.device, data_dir=args.data_dir)  # fmt: skip
        print(json.dumps(scores, indent=1))
        return 0
    if args.command == "report":
        print(results_table(load_results(args.runs)), end="")
        return 0
    target = install_weights(args.run, args.weights_dir, args.name)
    print(f"copied to {target}")
    return 0
