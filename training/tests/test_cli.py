import json
import subprocess
import sys
from pathlib import Path

import pytest

from pvtrain import cli
from pvtrain.cli import build_parser, main

from .conftest import write_dataset


def test_train_defaults_and_settings():
    args = build_parser().parse_args(
        ["train", "--dataset", "d.yaml", "--set", "patience=50", "--set", "mosaic=0.0", "--set", "name=a b"]
    )
    assert (args.arch, args.base, args.recipe, args.imgsz, args.batch, args.device) == (
        "gate_p2",
        "yolov8n",
        "quick",
        640,
        16,
        "auto",
    )
    assert dict(args.extra) == {"patience": 50, "mosaic": 0.0, "name": "a b"}


def test_a_setting_needs_a_value(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--dataset", "d.yaml", "--set", "patience"])
    assert "KEY=VALUE" in capsys.readouterr().err


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_check_succeeds_on_a_good_dataset(dataset_yaml, capsys):
    assert main(["check", "--dataset", str(dataset_yaml), "--arch", "mid"]) == 0
    assert "images: train 8" in capsys.readouterr().out


def test_check_fails_on_a_bad_one(dataset_yaml, capsys):
    (dataset_yaml.parent / "labels" / "0000.txt").write_text("not a label\n")
    assert main(["check", "--dataset", str(dataset_yaml), "--arch", "rgb"]) == 1
    assert "ERROR" in capsys.readouterr().out


def test_a_missing_dataset_file_is_an_error_message_not_a_traceback(tmp_path, capsys):
    assert main(["check", "--dataset", str(tmp_path / "nope.yaml")]) == 1
    assert "error: dataset file not found" in capsys.readouterr().err


def test_arch_prints_one_json_line_per_network(capsys):
    assert main(["arch", "--arch", "gate_p2", "--base", "yolov8n"]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["arch"] == "gate_p2" and line["strides"] == [4, 8, 16] and line["fusion_points"] == 4
    assert main(["arch", "--all", "--nc", "3"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [x["arch"] for x in lines] == ["ir", "rgb", "mid", "mid_p2", "gate", "gate_p2"] and lines[0]["nc"] == 3


def test_train_builds_its_config_from_the_flags(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_train(cfg):
        seen["cfg"] = cfg
        return {"name": "n", "split": "test", "map50": 0.5, "map": 0.3, "params": 4.0, "gflops": 12.0}

    monkeypatch.setattr(cli, "train", fake_train)
    argv = ["train", "--dataset", "d.yaml", "--arch", "mid", "--base", "yolo12n", "--recipe", "paper", "--epochs", "3"]
    argv += ["--imgsz", "1024", "--batch", "8", "--device", "cpu", "--fraction", "0.1", "--workers", "2"]
    argv += ["--scratch", "--name", "x", "--no-check", "--seed", "5", "--set", "patience=9"]
    assert main(argv) == 0
    cfg = seen["cfg"]
    assert (cfg.arch, cfg.base, cfg.recipe, cfg.epochs, cfg.imgsz, cfg.batch) == ("mid", "yolo12n", "paper", 3, 1024, 8)
    assert (cfg.device, cfg.fraction, cfg.workers, cfg.scratch, cfg.name, cfg.seed) == ("cpu", 0.1, 2, True, "x", 5)
    assert cfg.check is False and cfg.extra == {"patience": 9} and cfg.dataset == Path("d.yaml")
    assert json.loads(capsys.readouterr().out)["map50"] == 0.5


def test_val_prints_the_scores(monkeypatch, capsys):
    monkeypatch.setattr(cli, "evaluate", lambda *a, **k: {"map50": 0.4, "args": [str(a[0]), a[2]], "split": k["split"]})
    assert main(["val", "--weights", "w.pt", "--dataset", "d.yaml", "--arch", "rgb", "--split", "val"]) == 0
    assert json.loads(capsys.readouterr().out) == {"map50": 0.4, "args": ["w.pt", "rgb"], "split": "val"}


def test_report_and_install(tmp_path, capsys):
    run = tmp_path / "runs" / "yolov8n_rgb"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(b"weights")
    (run / "result.json").write_text(
        json.dumps(
            {
                "name": "yolov8n_rgb",
                "inputs": "rgb",
                "base": "yolov8n",
                "split": "test",
                "map50": 0.5,
                "map": 0.3,
                "params": 3.0,
                "gflops": 8.0,
                "ms": 1.0,
                "imgsz": 640,
                "epochs": 30,
                "ap50": {"weed": 0.5},
            }
        )  # fmt: skip
    )
    assert main(["report", "--runs", str(tmp_path / "runs")]) == 0
    assert "yolov8n_rgb" in capsys.readouterr().out
    assert main(["install", "--run", str(run), "--weights-dir", str(tmp_path / "w")]) == 0
    assert (tmp_path / "w" / "yolov8n_rgb.pt").read_bytes() == b"weights"
    assert "copied to" in capsys.readouterr().out


def test_install_failure_is_reported(tmp_path, capsys):
    assert main(["install", "--run", str(tmp_path), "--weights-dir", str(tmp_path / "w")]) == 1
    assert "error:" in capsys.readouterr().err


def test_python_dash_m_works(tmp_path):
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pvtrain", "arch", "--arch", "ir"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0 and json.loads(done.stdout.splitlines()[-1])["arch"] == "ir", done.stderr
    write_dataset(tmp_path)  # keeps the helper import honest
