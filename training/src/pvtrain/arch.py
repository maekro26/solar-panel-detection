"""The networks: a single-stream YOLO, and dual-branch IR+RGB fusion networks built from it.

Everything here is made of stock Ultralytics layers (Conv, Concat, C2f, Index, CBAM, Detect, ...). A trained best.pt
therefore loads with plain `ultralytics.YOLO(path)`: the service that serves it needs no pvtrain and no custom code.

The dual-branch layout (IR on input channels 0-2, RGB on channels 3-5):

    baseline `mid`   the backbone twice; the maps the head reads are joined by concat + 1x1 conv; neck and head as in
                     the single-stream model. This is the mid-fusion baseline of the DM-PV paper.
    `gate`           the same, with an attention gate between the concat and the 1x1 conv of every fusion point,
                     so the network can weigh one modality against the other, per channel (`channel`) or per channel
                     and per location (`cbam`).
    `p2`             the neck and head work at strides 4/8/16 instead of 8/16/32, for small defects.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

Inputs = Literal["ir", "rgb", "fused"]
Fusion = Literal["concat", "channel", "cbam"]

INPUTS: tuple[str, ...] = ("ir", "rgb", "fused")
FUSIONS: tuple[str, ...] = ("concat", "channel", "cbam")

# The layer that gates a fusion point, by name in the model dict.
GATES: dict[str, str] = {"channel": "ChannelAttention", "cbam": "CBAM"}


@dataclass(frozen=True)
class ArchSpec:
    """Which network to build from a single-stream YOLO."""

    inputs: Inputs = "fused"
    fusion: Fusion = "concat"
    p2: bool = False

    def __post_init__(self) -> None:
        if self.inputs not in INPUTS:
            raise ValueError(f"inputs must be one of {INPUTS}, not {self.inputs!r}")
        if self.fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, not {self.fusion!r}")
        if self.inputs != "fused" and (self.fusion != "concat" or self.p2):
            raise ValueError("fusion and p2 only apply to the dual-branch ('fused') network")

    @property
    def dual(self) -> bool:
        return self.inputs == "fused"

    @property
    def channels(self) -> int:
        """Input channels of the network: IR and RGB stacked, or one 3-channel image."""
        return 6 if self.dual else 3


# Named networks. The names match the experiment repository (yolo_ir) where they exist there.
ARCHS: dict[str, ArchSpec] = {
    "ir": ArchSpec("ir"),
    "rgb": ArchSpec("rgb"),
    "mid": ArchSpec("fused"),  # the baseline
    "mid_p2": ArchSpec("fused", p2=True),
    "gate": ArchSpec("fused", fusion="cbam"),
    "gate_p2": ArchSpec("fused", fusion="cbam", p2=True),  # our proposal: both changes
}


def get_arch(name: str) -> ArchSpec:
    try:
        return ARCHS[name]
    except KeyError:
        raise ValueError(f"unknown arch {name!r} (known: {', '.join(ARCHS)})") from None


def register_modules() -> None:
    """Make the gate layers resolvable by name when Ultralytics builds a model from a dict.

    They are Ultralytics' own classes, only missing from the namespace its model parser looks names up in, so
    registering them changes nothing about what is pickled into a checkpoint."""
    from ultralytics.nn import tasks
    from ultralytics.nn.modules import CBAM, ChannelAttention

    for layer in (CBAM, ChannelAttention):
        setattr(tasks, layer.__name__, layer)


register_modules()


def scaled(channels: int, model_dict: dict[str, Any]) -> int:
    """The width a layer declared with `channels` in the model dict really has, after the n/s/m/l/x scaling."""
    from ultralytics.utils.ops import make_divisible

    scales = model_dict.get("scales")
    width, max_channels = 1.0, float("inf")
    if scales:
        _, width, max_channels = scales[model_dict.get("scale") or next(iter(scales))]
    else:
        width = model_dict.get("width_multiple", 1.0)
    return make_divisible(min(channels, max_channels) * width, 8)


def p2_head(head: list[list[Any]], nb: int) -> tuple[list[list[Any]], dict[int, int], dict[int, int]]:
    """Single-stream head that detects at strides 4, 8, 16 instead of 8, 16, 32, for small boxes.

    The top-down path goes one level further, to stride 4, where it joins backbone layer 2; the bottom-up path
    starts there and stops at stride 16. The stride-32 output is dropped (the backbone still runs to stride 32 and
    feeds the top-down path): at 640 px the largest DM-PV boxes are about 55 px, well inside stride 16's reach.
    This is the layout of Ultralytics' yolov8-p2.yaml without its last level.

    Returns the head, {old head position: new position} for the layers kept as they were, and
    {old Detect level: new level}; pretrained weights follow those two maps.
    """
    kinds = [m for _, _, m, _ in head]
    assert (  # noqa: S101
        len(head) == 13
        and kinds[0] == kinds[3] == "nn.Upsample"
        and kinds[6] == kinds[9] == "Conv"
        and kinds[1] == kinds[4] == kinds[7] == kinds[10] == "Concat"
        and kinds[12] == "Detect"
        and head[7][0] == [-1, nb + 2]
        and head[12][0] == [nb + 5, nb + 8, nb + 11]
    ), "not the usual 3-level PAN head"
    up, block3, down3 = head[3], head[5], head[6]  # stride 16 -> 8, the block at stride 8, stride 8 -> 16

    def half(layer: list[Any]) -> list[Any]:
        return [*layer[:3], [layer[3][0] // 2, *layer[3][1:]]]

    block2 = half(block3)
    if block2[2] == "A2C2f":  # cannot be built this narrow; C3k2 is what YOLO12 itself uses at stride 4
        block2 = [-1, block2[1], "C3k2", [block2[3][0], False]]
    new = [
        *head[:6],  # top-down to stride 8, as before
        up,
        [[-1, 2], 1, "Concat", [1]],
        block2,  # on to stride 4            -> output 1
        half(down3),
        [[-1, nb + 5], 1, "Concat", [1]],
        block3,  # back down to stride 8     -> output 2
        down3,
        head[7],
        head[8],  # and to stride 16, as before -> output 3
        [[nb + 8, nb + 11, nb + 14], 1, "Detect", head[12][3]],
    ]
    return copy.deepcopy(new), {**{k: k for k in range(6)}, 6: 12, 8: 14, 12: 15}, {0: 1, 1: 2}


@dataclass(frozen=True)
class DualCfg:
    """A dual-branch model dict and what is needed to move pretrained single-stream weights into it."""

    model_dict: dict[str, Any]
    head_start: int  # index in the dual model where the (shared) neck and head begin
    kept: dict[int, int]  # head position in the single-stream model -> position in the dual head, when unchanged
    levels: dict[int, int]  # Detect level in the single-stream model -> level in the dual model
    fusion_points: dict[int, int]  # backbone layer -> index of the layer in the dual model that ends its fusion


def dual_cfg(base: dict[str, Any], fusion: Fusion = "concat", p2: bool = False) -> DualCfg:
    """Model dict of the dual-branch network for the parsed model dict of a single-stream YOLO.

    The backbone twice, the feature maps the head reads joined at each fusion point by concat, an optional gate and a
    1x1 conv back to the single-stream width, then the neck and head unchanged. Without a gate and without p2 this
    is the plain mid-concat baseline of the DM-PV paper as far as its size tells: 4.46 / 4.15 M parameters for
    v8n / 12n against 4.45 / 4.14 there.
    """
    backbone, head = base["backbone"], base["head"]
    nb = len(backbone)
    assert all(f == -1 for f, *_ in backbone), "backbone is expected to be a plain chain"  # noqa: S101
    kept, levels = {k: k for k in range(len(head))}, {0: 0, 1: 1, 2: 2}
    if p2:
        head, kept, levels = p2_head(head, nb)
    taps = sorted({j for f, *_ in head for j in ([f] if isinstance(f, int) else f) if 0 <= j < nb} | {nb - 1})

    def pick(first: int) -> list[Any]:  # 3 of the 6 input channels
        return [0, 1, "Index", [3, (slice(None), slice(first, first + 3))]]

    # layer 0 only holds the input so that both picks can reach it; backbone layer j lands at 2+j and at nb+3+j
    layers: list[Any] = [
        [-1, 1, "nn.Identity", []],
        pick(0),
        *copy.deepcopy(backbone),
        pick(3),
        *copy.deepcopy(backbone),
    ]
    fused: dict[int, int] = {}
    for j in taps:
        width = backbone[j][3][0]
        layers.append([[2 + j, nb + 3 + j], 1, "Concat", [1]])
        if fusion != "concat":  # the gate sees both modalities side by side, so its width is twice the layer's
            layers.append([-1, 1, GATES[fusion], [2 * scaled(width, base)]])
        layers.append([-1, 1, "Conv", [width, 1, 1]])
        fused[j] = len(layers) - 1
    h0 = len(layers)

    def move(f: int) -> int:  # an index into the single-stream model -> into the dual model
        return f if f < 0 else fused[f] if f < nb else f - nb + h0

    new_head = [[move(f) if isinstance(f, int) else [move(x) for x in f], *copy.deepcopy(rest)] for f, *rest in head]
    model_dict = {**base, "backbone": layers, "head": new_head, "channels": 6}
    return DualCfg(model_dict, h0, kept, levels, fused)


def dual_model(single: Any, fusion: Fusion = "concat", p2: bool = False) -> Any:
    """Dual-branch model whose two backbones, neck and head all start from the single-stream pretrained weights.

    Only the 1x1 fusion convs (and the gates) start untrained; with p2 also the layers of the added stride-4 level
    (the stride-8 and stride-16 outputs keep the pretrained detection layers of those strides).

    Built with the pretrained model's own class count: the trainer then swaps the class outputs for ours the same
    way it does for a single-stream model, keeping the pretrained hidden layers of the class branch."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import intersect_dicts

    register_modules()
    nb, last = len(single.yaml["backbone"]), len(single.model) - 1
    cfg = dual_cfg(single.yaml, fusion, p2)
    dual = DetectionModel(cfg.model_dict, ch=6, nc=single.model[-1].nc, verbose=False)
    expected = [4, 8, 16] if p2 else single.stride.tolist()
    assert dual.stride.tolist() == expected, dual.stride  # noqa: S101
    state: dict[str, Any] = {}
    for key, value in single.state_dict().items():  # "model.<layer>.<rest>"
        _, i_text, rest = key.split(".", 2)
        i = int(i_text)
        if i == last and not rest.startswith("dfl"):  # Detect: "<branch>.<level>.<rest>", one branch per level
            branch, level, tail = rest.split(".", 2)
            if int(level) not in cfg.levels:
                continue
            rest = f"{branch}.{cfg.levels[int(level)]}.{tail}"
        targets = [2 + i, nb + 3 + i] if i < nb else [cfg.head_start + cfg.kept[i - nb]] if i - nb in cfg.kept else []
        for j in targets:
            state[f"model.{j}.{rest}"] = value
    state = intersect_dicts(state, dual.state_dict())
    dual.load_state_dict(state, strict=False)
    dual.pretrained_tensors = (len(state), len(dual.state_dict()))
    return dual


def model_size(model: Any, channels: int, imgsz: int = 640) -> tuple[float, float]:
    """Parameters (M) and GFLOPs at imgsz x imgsz, before conv+BN folding, as the Ultralytics summary counts them.
    Done here because that summary probes with 3 channels and reports 0 for a 6-channel model."""
    import thop
    import torch

    probe = torch.zeros(1, channels, imgsz, imgsz)
    flops = thop.profile(copy.deepcopy(model).float().cpu(), inputs=[probe], verbose=False)[0]
    return sum(p.numel() for p in model.parameters()) / 1e6, flops / 1e9 * 2


def build(base: str, spec: ArchSpec, *, pretrained: Any = None) -> Any:
    """The model for `spec` from a single-stream base ('yolov8n', 'yolo12n', ...).

    pretrained: a loaded single-stream Ultralytics model to start from, or None to start from random weights."""
    from ultralytics.nn.tasks import DetectionModel

    register_modules()
    single = pretrained if pretrained is not None else DetectionModel(f"{base}.yaml", ch=3, verbose=False)
    if not spec.dual:
        return single
    return dual_model(single, spec.fusion, spec.p2)


def summarize(base: str, spec: ArchSpec, imgsz: int = 640, nc: int = 6) -> dict[str, Any]:
    """Size and shape of a network, without any data or weights."""
    from ultralytics.nn.tasks import DetectionModel

    register_modules()
    single = DetectionModel(f"{base}.yaml", ch=3, nc=nc, verbose=False)
    model = dual_model(single, spec.fusion, spec.p2) if spec.dual else single
    params, gflops = model_size(model, spec.channels, imgsz)
    points = len(dual_cfg(single.yaml, spec.fusion, spec.p2).fusion_points) if spec.dual else 0
    return {
        "base": base,
        "inputs": spec.inputs,
        "fusion": spec.fusion,
        "p2": spec.p2,
        "imgsz": imgsz,
        "nc": nc,
        "params_m": round(params, 3),
        "gflops": round(gflops, 2),
        "strides": [int(s) for s in model.stride.tolist()],
        "layers": len(model.model),
        "fusion_points": points,
    }
