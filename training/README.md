# pvtrain: train your own PV defect detector

The code that trains the detectors the service runs. It is separate from `backend/` on purpose: it needs a GPU build
of PyTorch and Ultralytics, the service image does not. What comes out is a plain Ultralytics `best.pt`.

It trains two kinds of network:

- **single-stream**: one YOLO on thermal (IR) images, or one on visible (RGB) images. The service serves these.
- **dual-branch fusion**: one network that reads an IR and an RGB image of the same scene together (6 input
  channels). The service runs `mid` at 1024 px on image pairs, see
  [Using the weights](#using-the-weights).

## The networks

| `--arch` | what it is | params (M) | GFLOPs at 640 |
|---|---|---|---|
| `ir`, `rgb` | one YOLOv8n, on thermal or on visible images | 3.01 | 8.2 |
| `mid` | **the baseline**: a backbone per modality, features joined by concat + 1x1 conv at P3/P4/P5 (the DM-PV paper's mid-fusion) | 4.46 | 11.7 |
| `mid_p2` | `mid` with a stride-4 level in neck and head, for small defects | 3.46 | 15.3 |
| `gate` | `mid` with an attention gate (CBAM) at every fusion point | 4.80 | 11.8 |
| `gate_p2` | **our proposal**: both changes | 3.81 | 15.3 |

Sizes are for YOLOv8n with 6 classes, from `python -m pvtrain arch --all`. A run that starts from the COCO weights
keeps the class branch's hidden width of the 80-class model and ends a little larger (`gate_p2`: 4.06 M).

![gate_p2](docs/architecture/gate_p2.png)

[The baseline `mid`](docs/architecture/mid_baseline.png) for comparison. Both are pages of one editable file,
[`docs/architecture/gate_p2.drawio`](docs/architecture/gate_p2.drawio). Red outlines mark what is not in the baseline.

**What changed, and why.** The baseline joins the two modalities with a 1x1 conv that has the same weights for every
image and every location. The classes split by modality (hotspots only show in thermal, droppings and weeds only in
visible light), and in the `yolo_ir` experiments (30 epochs) the single-modality detectors joined by a fixed rule
(late fusion) scored higher than the baseline network: 0.794 against 0.785 mAP50 for YOLOv8n, 0.810 against 0.781
for YOLO12n. The gate lets the network weigh one modality against the other per channel and per
location. The stride-4 level adds a head that sees small defects at a finer scale.

**What is not known.** Whether either change helps. They are designs, trained here only far enough to show that they
run and learn (6 epochs on 30 % of DM-PV train: 0.41 mAP50 on test, which says nothing about the final number). The
way to find out is the ablation below, on the GPU box.

Everything is built from stock Ultralytics and PyTorch layers (`Conv`, `Concat`, `C2f`, `Index`, `CBAM`, `Detect`, ...), so any
`best.pt` loads with plain `ultralytics.YOLO(path)`. The tests check that, in a fresh interpreter, without `pvtrain`.

## Install

```bash
cd training
uv sync                    # macOS: the default PyTorch wheel has Apple GPU (MPS) support
uv sync --extra cu128      # Linux or Windows with an NVIDIA card (RTX 50-series needs CUDA 12.8 or newer)
uv sync --extra cpu        # Linux or Windows without a GPU
uv run python -c "import torch; print(torch.cuda.is_available())"   # must say True on the GPU box
```

Without uv: make a venv, install `torch` and `torchvision` from the selector on pytorch.org, then `pip install -e .`.
`pyproject.toml` allows Python 3.10 to 3.13; it was tested on 3.13. Ultralytics is pinned to one version because the
6-channel reader and the dual-branch builder use its internals. The service accepts `ultralytics>=8.4,<9`: load a
trained file there once before relying on it.

## Your data

Describe it in a small YAML file (the DM-PV one is [`configs/dmpv.yaml`](configs/dmpv.yaml); copy it):

```yaml
name: mydata
classes: classes.txt          # one class name per line (or: names: [crack, hotspot])
rgb: images_rgb               # <id>.jpg, visible light
ir: images_ir                 # <id>.jpg, thermal, registered to the RGB image
labels: labels                # <id>.txt, YOLO format: class x_center y_center width height, all 0..1
splits: splits                # train.txt, val.txt and optionally test.txt, one id per line
ext: .jpg
```

Paths are relative to the YAML. Give `rgb`, `ir` or both: `--arch rgb` needs `rgb`, `--arch ir` needs `ir`, the fusion
networks need both. Every id in a split must have its images under those folders; an id without a label file counts
as a background image (with a warning). Split by flight
or by site, not by image: neighbouring frames of one flight in both train and test make the test score meaningless.

For the fusion networks the IR image must be **registered** to the RGB image, so that one box fits both. The two files
must also be the same size. `check` verifies sizes; whether the pixels line up only you can tell.

```bash
uv run python -m pvtrain check --dataset configs/dmpv.yaml --arch gate_p2
```

It reads the labels and the image headers (not the pixels) and stops you before a bad run: missing or differently
sized images, malformed labels, class numbers outside the list, ids shared between splits, labels in the wrong
folder.

## Train

Check that everything works first (a few minutes, meaningless scores):

```bash
uv run python -m pvtrain train --dataset configs/dmpv.yaml --arch gate_p2 --epochs 1 --fraction 0.05 --name smoke
```

Then the real runs. `--base` is the YOLO the network is built from (`yolov8n`, `yolo12n`; others that Ultralytics has
a `.yaml` for may work, only these two are tested). Weights start from the COCO checkpoint, which Ultralytics
downloads on first use (`--weights file.pt` to give your own, `--scratch` for none).

```bash
# one detector per modality: what the service serves
uv run python -m pvtrain train --dataset my.yaml --arch ir  --recipe paper --device 0
uv run python -m pvtrain train --dataset my.yaml --arch rgb --recipe paper --device 0

# the ablation: baseline, each change alone, both
for a in mid gate mid_p2 gate_p2; do
  uv run python -m pvtrain train --dataset my.yaml --arch $a --recipe paper --device 0
done

uv run python -m pvtrain report            # one table of every finished run
```

| flag | |
|---|---|
| `--recipe quick` | Ultralytics defaults, 30 epochs: to compare ideas |
| `--recipe paper` | the DM-PV paper's settings (AdamW, lr 0.002, cosine, flips, rotation 10, no mixed precision), 500 epochs, early stopping after 100 flat |
| `--epochs N` | override the recipe |
| `--imgsz 1024` | larger images for small defects (2.6 times the compute); the run is named `..._1024` |
| `--batch 8` | if the card runs out of memory (the paper's is 16) |
| `--device` | `auto` (CUDA, else MPS, else CPU), `0`, `0,1`, `cpu`, `mps` |
| `--set KEY=VALUE` | any other Ultralytics argument, e.g. `--set patience=50 --set mosaic=0` |

Each run lives in `runs/<base>_<arch>/`: `weights/best.pt`, Ultralytics' `results.csv`, and `result.json` with the
scores on the test split (or val, if there is no test split). Hue and saturation jitter is always off: it would
scramble a thermal palette. **A finished run is not trained again** (delete its folder to redo it) and **an
interrupted run resumes** when you run the same command again.

Measured on the project's GPU box (RTX 5060 Ti, 640 px, batch 16): a single-stream YOLOv8n takes about 12 s per epoch,
YOLO12n about 17 s. The fusion networks have not been timed there; `yolo_ir/MOVE_TO_GPU.md` estimates 8 to 10 hours
for `mid` at 500 epochs for both families. On an M3 Pro (MPS) `gate_p2` takes about a minute per epoch on 30 % of
DM-PV: use the Mac for checks, not for the real runs.

## Using the weights

Single-stream weights go to the service by name:

```bash
uv run python -m pvtrain install --run runs/yolov8n_ir  --weights-dir ../weights     # -> ../weights/yolov8n_ir.pt
uv run python -m pvtrain install --run runs/yolov8n_rgb --weights-dir ../weights
```

`<base>_<ir|rgb>` is the name the backend's `dmpv-*` detectors look for; restart the backend and the detector is
`ready`. For a different set of classes, add a `DetectorSpec` to `SPECS` in `backend/src/pvinspect/detection.py` with
its class names and weight names: the boxes' labels come from the model, the spec only says which are thermal and
which visual, and what the web page offers.

**A fusion network is served only as `mid` at 1024 px**, on image pairs (`POST /api/v1/pairs`, which registers them). Copy its
`best.pt` by hand to `../weights/<base>_mid_1024.pt`, the name the `pair-*` detectors look for; `install` refuses fusion
runs. Any other fusion run needs its own `DetectorSpec` (`pair=` weights name, `image_size=` the size it was trained
at). Plain Ultralytics reads the same input as an H x W x 6 array, IR channels first.

To score any fusion weights:

```bash
uv run python -m pvtrain val --weights runs/yolov8n_gate_p2/weights/best.pt --dataset my.yaml --arch gate_p2
```

## Adding your own variant

`src/pvtrain/arch.py` is short. An `ArchSpec(inputs, fusion, p2)` names a network, `ARCHS` lists the ones the command
line knows, `dual_cfg` turns a single-stream model dict into the dual-branch one, `dual_model` also moves the
pretrained weights across. A new gate is one entry in `GATES` (any Ultralytics layer that keeps the channel count);
keep to stock layers so the weights stay loadable without this package.

```bash
uv run python -m pvtrain arch --arch gate_p2 --base yolo12n     # size and shape, no data needed
```

## Tests

```bash
uv run pytest --cov          # fails under 80 %; CI runs it on every push
```

The tests train for real, on a tiny generated dataset (random weights, 64 px, CPU): both a single-stream and a
dual-branch run, an interrupted run that resumes, and a dataloader whose workers are started by `spawn`.

## Not verified, not here

- **Windows with CUDA** (the GPU box) is untested by the author. The code avoids symlinks without Developer Mode,
  starts workers with `spawn`, and keeps the 6-channel reader inside the dataset class so workers get it, which a
  macOS test checks with a stand-alone dataloader. A full fusion run on the GPU box is the first real test. Start
  with the 1-epoch check above.
- Only YOLOv8n and YOLO12n are tested as `--base`. The stride-4 head expects the usual 13-layer YOLOv8/12 head and
  stops with a clear message otherwise.
- Early fusion (6 channels into one backbone) and the whole-photo panel classifier of `yolo_ir` are not ported.
