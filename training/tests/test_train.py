import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import ultralytics

from pvtrain import train as training
from pvtrain.dataset import DatasetError
from pvtrain.train import (
    RESULT_FILE,
    InstallError,
    TrainConfig,
    evaluate,
    install_weights,
    pick_device,
    resumable,
    run_name,
    train,
)

from .conftest import NAMES, write_dataset


def tiny(dataset: Path, work: Path, **changes) -> TrainConfig:
    """A run that takes seconds: random weights, 64 px, one epoch, no workers."""
    settings = {
        "base": "yolov8n",
        "scratch": True,
        "epochs": 1,
        "imgsz": 64,
        "batch": 4,
        "device": "cpu",
        "workers": 0,
        "cache": False,
        "project": work / "runs",
        "data_dir": work / "data",
    }
    return TrainConfig(dataset=dataset, **{**settings, **changes})


@pytest.fixture(scope="module")
def runs(shared_dataset, tmp_path_factory):
    """One dual-branch run with the proposed network and one single-stream run, trained for real, once."""
    work = tmp_path_factory.mktemp("work")
    log: list[str] = []
    fused = train(tiny(shared_dataset, work, arch="gate_p2"), log.append)
    single = train(tiny(shared_dataset, work, arch="ir"), log.append)
    return {"work": work, "fused": fused, "single": single, "log": log}


# ---- small functions ----------------------------------------------------------------------------------------------


def test_run_names():
    base = TrainConfig(dataset=Path("d.yaml"), arch="mid", base="yolo12n")
    assert run_name(base) == "yolo12n_mid"
    assert run_name(TrainConfig(dataset=Path("d.yaml"), arch="mid", imgsz=1024)) == "yolov8n_mid_1024"
    assert run_name(TrainConfig(dataset=Path("d.yaml"), name="mine")) == "mine"


def test_pick_device(monkeypatch):
    assert pick_device("cpu") == "cpu" and pick_device("0,1") == "0,1"
    assert pick_device("auto") in {"0", "mps", "cpu"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device("auto") == "0"  # a CUDA card wins over MPS
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device("auto") == "cpu"


def test_resumable(tmp_path):
    assert not resumable(tmp_path / "missing.pt")
    unfinished, finished = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save({"epoch": 2}, unfinished)
    torch.save({"epoch": -1}, finished)  # Ultralytics strips a finished run's checkpoint to -1
    assert resumable(unfinished) and not resumable(finished)


# ---- a real training run ------------------------------------------------------------------------------------------


def test_a_dual_branch_run_trains_and_is_scored(runs):
    result = runs["fused"]
    assert result["name"] == "yolov8n_gate_p2_64"
    assert (result["inputs"], result["fusion"], result["p2"]) == ("fused", "cbam", True)
    assert result["split"] == "test" and result["device"] == "cpu" and result["imgsz"] == 64
    assert 0.0 <= result["map50"] <= 1.0 and 0.0 <= result["map"] <= result["map50"] + 1e-9
    assert set(result["ap50"]) <= set(NAMES)
    assert result["params"] > 0 and result["gflops"] > 0 and result["batch"] == 4
    run = runs["work"] / "runs" / "yolov8n_gate_p2_64"
    assert (run / "weights" / "best.pt").is_file()
    assert json.loads((run / RESULT_FILE).read_text()) == result
    assert any("check" not in line and line.startswith("images: train 8") for line in runs["log"])


def test_a_yolo12n_dual_branch_run(shared_dataset, tmp_path):
    """The other tested base: attention blocks instead of C2f, a different stride-4 block."""
    result = train(tiny(shared_dataset, tmp_path, arch="gate_p2", base="yolo12n"), lambda _line: None)
    assert result["name"] == "yolo12n_gate_p2_64" and (result["inputs"], result["p2"]) == ("fused", True)
    assert 0.0 <= result["map50"] <= 1.0


def test_a_single_stream_run(runs):
    result = runs["single"]
    assert (result["inputs"], result["p2"]) == ("ir", False)
    assert result["params"] == pytest.approx(3.0, abs=0.2)  # YOLOv8n: about 3 M parameters


def test_a_finished_run_is_not_trained_again(runs, shared_dataset):
    best = runs["work"] / "runs" / "yolov8n_gate_p2_64" / "weights" / "best.pt"
    before = best.stat().st_mtime_ns
    log: list[str] = []
    assert train(tiny(shared_dataset, runs["work"], arch="gate_p2"), log.append) == runs["fused"]
    assert best.stat().st_mtime_ns == before
    assert any("finished before" in line for line in log)


def test_the_weights_load_with_plain_ultralytics_and_no_pvtrain(runs):
    """The point of using only stock layers: the service that serves a checkpoint needs nothing from this package."""
    code = (
        "import sys, torch\n"
        "from ultralytics import YOLO\n"
        "model = YOLO(sys.argv[1])\n"
        "model.model.eval()(torch.zeros(1, 6, 64, 64))\n"
        "assert 'pvtrain' not in sys.modules\n"
        "print('LOADED', type(model.model).__name__)\n"
    )
    best = runs["work"] / "runs" / "yolov8n_gate_p2_64" / "weights" / "best.pt"
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(best)], capture_output=True, text=True, timeout=300, check=False
    )
    assert "LOADED DetectionModel" in done.stdout, done.stdout + done.stderr[-2000:]


def test_evaluate_scores_existing_weights(runs, shared_dataset):
    best = runs["work"] / "runs" / "yolov8n_gate_p2_64" / "weights" / "best.pt"
    for split in (None, "val"):
        scores = evaluate(
            best, shared_dataset, "gate_p2", split=split, imgsz=64, device="cpu", data_dir=runs["work"] / "data"
        )
        assert scores["split"] == (split or "test")
        assert set(scores) == {"split", "map50", "map", "ms", "ap50"}


def test_install_puts_single_stream_weights_where_the_service_looks(runs, tmp_path):
    run = runs["work"] / "runs" / "yolov8n_ir_64"
    target = install_weights(run, tmp_path / "weights")
    assert target == tmp_path / "weights" / "yolov8n_ir.pt"
    assert target.read_bytes() == (run / "weights" / "best.pt").read_bytes()
    assert install_weights(run, tmp_path / "weights", "my_model").name == "my_model.pt"


def test_install_refuses_a_dual_branch_network(runs, tmp_path):
    with pytest.raises(InstallError, match="both images at once"):
        install_weights(runs["work"] / "runs" / "yolov8n_gate_p2_64", tmp_path)


def test_install_needs_a_finished_run_with_weights(tmp_path):
    with pytest.raises(InstallError, match="is the run finished"):
        install_weights(tmp_path, tmp_path / "w")
    (tmp_path / RESULT_FILE).write_text(json.dumps({"inputs": "rgb", "base": "yolov8n"}))
    with pytest.raises(InstallError, match="best.pt not found"):
        install_weights(tmp_path, tmp_path / "w")


# ---- refusing and resuming ----------------------------------------------------------------------------------------


def test_a_broken_dataset_stops_the_run_before_it_starts(tmp_path):
    config = write_dataset(tmp_path / "ds")
    (tmp_path / "ds" / "labels" / "0000.txt").write_text("9 0.5 0.5 0.2 0.2\n")
    log: list[str] = []
    with pytest.raises(DatasetError, match="has errors"):
        train(tiny(config, tmp_path, arch="ir"), log.append)
    assert any("not in 0..2" in line for line in log)
    assert not (tmp_path / "runs").exists()


def test_a_network_needing_images_the_dataset_lacks(tmp_path):
    config = write_dataset(tmp_path / "ds")
    text = config.read_text().replace("ir: ir\n", "")
    config.write_text(text)
    with pytest.raises(DatasetError, match="has errors"):
        train(tiny(config, tmp_path, arch="mid"), lambda _line: None)


def test_an_interrupted_dual_branch_run_resumes(tmp_path, monkeypatch):
    """Interrupt right after the first epoch's checkpoint, then run the same command again."""
    config = write_dataset(tmp_path / "ds")

    class Interrupted(Exception):  # noqa: N818
        pass

    def stop(_trainer):
        raise Interrupted

    real = ultralytics.YOLO

    class InterruptingYOLO(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback("on_model_save", stop)

    cfg = tiny(config, tmp_path, arch="gate_p2", epochs=2)
    monkeypatch.setattr(ultralytics, "YOLO", InterruptingYOLO)
    with pytest.raises(Interrupted):
        train(cfg, lambda _line: None)
    run = tmp_path / "runs" / "yolov8n_gate_p2_64"
    assert resumable(run / "weights" / "last.pt") and not (run / RESULT_FILE).exists()

    monkeypatch.setattr(ultralytics, "YOLO", real)
    log: list[str] = []
    result = train(cfg, log.append)
    assert (run / RESULT_FILE).exists() and result["map50"] >= 0
    assert not any("start from pretrained" in line for line in log)  # resumed: the model was not rebuilt
    assert not resumable(run / "weights" / "last.pt")  # and is finished now


def test_training_uses_the_paired_trainer_only_for_dual_branch_networks(tmp_path, monkeypatch):
    seen = {}

    class Stub:
        ckpt = {"train_args": {"batch": 2}}
        model = None

        def __init__(self, *_args):
            pass

        def train(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(ultralytics, "YOLO", Stub)
    monkeypatch.setattr(training, "dual_model", lambda model, *_a: type("M", (), {"pretrained_tensors": (1, 2)})())
    monkeypatch.setattr(training, "model_size", lambda *_a: (1.0, 2.0))
    monkeypatch.setattr(
        training, "score", lambda *_a, **_k: {"split": "test", "map50": 0.5, "map": 0.25, "ms": 1.0, "ap50": {}}
    )
    config = write_dataset(tmp_path / "ds")
    for arch, trainer in (("gate_p2", training.PairedTrainer), ("rgb", None)):
        seen.clear()
        cfg = tiny(config, tmp_path, arch=arch, extra={"patience": 7}, fraction=0.5, seed=3, workers=2, check=False)
        result = train(cfg, lambda _line: None)
        assert seen["trainer"] is trainer
        assert seen["patience"] == 7 and seen["fraction"] == 0.5 and seen["seed"] == 3 and seen["workers"] == 2
        assert seen["hsv_h"] == 0.0 and seen["epochs"] == 1 and seen["plots"] is False
        assert result["batch"] == 2  # what the checkpoint says Ultralytics really used
