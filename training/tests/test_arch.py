import pytest
import torch
from ultralytics.nn import tasks
from ultralytics.nn.modules import CBAM, ChannelAttention
from ultralytics.nn.tasks import DetectionModel

from pvtrain import arch
from pvtrain.arch import (
    ARCHS,
    ArchSpec,
    build,
    dual_cfg,
    dual_model,
    get_arch,
    model_size,
    p2_head,
    scaled,
    summarize,
)

BASES = ["yolov8n", "yolo12n"]


@pytest.fixture(scope="module", params=BASES)
def single(request):
    """A single-stream model with random weights: stands in for a pretrained one, no download. 80 classes, like the
    COCO checkpoints a run starts from (the width of the class branch depends on it)."""
    return DetectionModel(f"{request.param}.yaml", ch=3, nc=80, verbose=False)


def kinds(model) -> list[str]:
    return [m.type.rsplit(".", 1)[-1] for m in model.model]


# ---- the spec -----------------------------------------------------------------------------------------------------


def test_the_named_networks():
    assert list(ARCHS) == ["ir", "rgb", "mid", "mid_p2", "gate", "gate_p2"]
    assert get_arch("mid") == ArchSpec("fused", "concat", False)  # the baseline
    assert get_arch("gate_p2") == ArchSpec("fused", "cbam", True)  # the proposal
    assert get_arch("ir").channels == 3 and not get_arch("ir").dual
    assert get_arch("gate").channels == 6 and get_arch("gate").dual


def test_unknown_arch_lists_the_known_ones():
    with pytest.raises(ValueError, match="ir, rgb, mid, mid_p2, gate, gate_p2"):
        get_arch("nope")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"inputs": "thermal"}, "inputs must be one of"),
        ({"fusion": "sum"}, "fusion must be one of"),
        ({"inputs": "ir", "fusion": "cbam"}, "only apply to the dual-branch"),
        ({"inputs": "rgb", "p2": True}, "only apply to the dual-branch"),
    ],
)
def test_invalid_specs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ArchSpec(**kwargs)


def test_gate_layers_are_found_by_name_when_a_model_is_built_from_a_dict():
    arch.register_modules()
    assert tasks.CBAM is CBAM and tasks.ChannelAttention is ChannelAttention


# ---- widths and the model dict ------------------------------------------------------------------------------------


def test_scaled_widths(single):
    if single.yaml["scale"] == "n":
        assert scaled(1024, single.yaml) == 256
        assert scaled(256, single.yaml) == 64
        assert scaled(64, single.yaml) == 16


def test_scaled_without_a_scales_table_and_with_a_cap():
    assert scaled(100, {"width_multiple": 0.5}) == 56  # 50 rounded up to a multiple of 8
    assert scaled(100, {}) == 104
    capped = {"scales": {"n": [0.33, 0.25, 256]}, "scale": "n"}
    assert scaled(4096, capped) == 64  # min(4096, 256) * 0.25
    assert scaled(256, {"scales": {"m": [1, 1, 512]}, "scale": ""}) == 256  # no scale named: the first one


def test_dual_cfg_without_a_gate_has_no_attention_layers(single):
    cfg = dual_cfg(single.yaml)
    layer_kinds = [layer[2] for layer in cfg.model_dict["backbone"]]
    assert "CBAM" not in layer_kinds and "ChannelAttention" not in layer_kinds
    assert cfg.model_dict["channels"] == 6
    assert layer_kinds[:2] == ["nn.Identity", "Index"]
    assert len(cfg.fusion_points) == 3


@pytest.mark.parametrize(("fusion", "gate"), [("channel", "ChannelAttention"), ("cbam", "CBAM")])
def test_dual_cfg_gates_every_fusion_point(single, fusion, gate):
    cfg = dual_cfg(single.yaml, fusion)
    layers = cfg.model_dict["backbone"]
    for backbone_layer, end in cfg.fusion_points.items():
        conv, attention, concat = layers[end], layers[end - 1], layers[end - 2]
        assert concat[2] == "Concat" and attention[2] == gate and conv[2] == "Conv"
        width = single.yaml["backbone"][backbone_layer][3][0]
        assert conv[3] == [width, 1, 1]  # back to the single-stream width
        assert attention[3] == [2 * scaled(width, single.yaml)]  # the gate sees both modalities side by side


def test_p2_has_four_fusion_points(single):
    assert len(dual_cfg(single.yaml, "concat", p2=True).fusion_points) == 4


def test_p2_head_refuses_an_unusual_head(single):
    nb = len(single.yaml["backbone"])
    with pytest.raises(AssertionError, match="not the usual 3-level PAN head"):
        p2_head(single.yaml["head"][:-1], nb)


def test_dual_cfg_wants_a_plain_backbone_chain(single):
    odd = {
        **single.yaml,
        "backbone": [[[-1, 0], *layer[1:]] if i == 3 else layer for i, layer in enumerate(single.yaml["backbone"])],
    }
    with pytest.raises(AssertionError, match="plain chain"):
        dual_cfg(odd)


# ---- building -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ARCHS))
@pytest.mark.parametrize("base", BASES)
def test_every_network_builds_and_runs(base, name):
    spec = ARCHS[name]
    model = build(base, spec)
    assert model.yaml["channels"] == spec.channels
    assert model.stride.tolist() == ([4, 8, 16] if spec.p2 else [8, 16, 32])
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, spec.channels, 64, 64))
    assert out is not None


def test_the_gate_adds_parameters_and_almost_no_compute():
    sizes = {}
    for fusion in ("concat", "channel", "cbam"):
        model = build("yolov8n", ArchSpec("fused", fusion))
        sizes[fusion] = model_size(model, 6, 640)
    assert sizes["concat"][0] < sizes["channel"][0] < sizes["cbam"][0]
    assert sizes["cbam"][1] < sizes["concat"][1] * 1.02


def test_the_gates_are_where_the_spec_says():
    for fusion, gate, points in (("cbam", "CBAM", 3), ("channel", "ChannelAttention", 3)):
        assert kinds(build("yolov8n", ArchSpec("fused", fusion))).count(gate) == points
    assert kinds(build("yolov8n", ArchSpec("fused", "cbam", True))).count("CBAM") == 4
    assert "CBAM" not in kinds(build("yolov8n", ArchSpec("fused")))


def test_the_two_branches_read_their_own_channels():
    model = build("yolov8n", ArchSpec("fused"))
    nb = 10
    x = torch.randn(2, 6, 32, 32)
    assert torch.equal(model.model[1](x), x[:, :3])  # IR
    assert torch.equal(model.model[nb + 2](x), x[:, 3:])  # RGB


def test_build_returns_the_given_single_stream_model(single):
    assert build("whatever", ARCHS["ir"], pretrained=single) is single


# ---- pretrained weights -------------------------------------------------------------------------------------------


def test_both_backbones_and_the_head_start_from_the_pretrained_weights(single):
    nb = len(single.yaml["backbone"])
    cfg = dual_cfg(single.yaml)
    dual = dual_model(single)
    j = 4  # a backbone layer
    for placed in (2 + j, nb + 3 + j):
        assert torch.equal(dual.model[placed].cv1.conv.weight, single.model[j].cv1.conv.weight)
    head_layer = nb + 2  # the neck's first C2f / A2C2f
    assert torch.equal(dual.model[cfg.head_start + 2].cv1.conv.weight, single.model[head_layer].cv1.conv.weight)
    have, total = dual.pretrained_tensors
    assert 0 < have < total  # the fusion convs are new


def test_p2_keeps_the_pretrained_detection_layers_of_strides_8_and_16(single):
    dual = dual_model(single, "cbam", p2=True)
    donor, detect = single.model[-1], dual.model[-1]
    for old, new in ((0, 1), (1, 2)):  # stride 8 and 16: levels 0 and 1 before, 1 and 2 now
        assert torch.equal(detect.cv2[new][0].conv.weight, donor.cv2[old][0].conv.weight)
        assert torch.equal(detect.cv3[new][-1].weight, donor.cv3[old][-1].weight)
    have, total = dual.pretrained_tensors
    assert have < total


def test_a_gated_model_starts_from_as_many_pretrained_tensors_as_the_baseline(single):
    assert dual_model(single, "cbam").pretrained_tensors[0] == dual_model(single).pretrained_tensors[0]


# ---- size ---------------------------------------------------------------------------------------------------------


def test_model_size_counts_parameters_and_flops():
    model = build("yolov8n", ARCHS["ir"])
    params, gflops = model_size(model, 3, 128)
    assert params == pytest.approx(sum(p.numel() for p in model.parameters()) / 1e6)
    assert gflops > 0
    assert model_size(model, 3, 256)[1] > gflops  # more pixels, more work


def test_summaries():
    baseline, ours, ir = (summarize("yolov8n", ARCHS[n], 640, 6) for n in ("mid", "gate_p2", "ir"))
    assert ir["fusion_points"] == 0 and ir["strides"] == [8, 16, 32]
    assert baseline["fusion_points"] == 3 and ours["fusion_points"] == 4
    assert ours["strides"] == [4, 8, 16] and ours["fusion"] == "cbam" and ours["p2"] is True
    assert baseline["params_m"] == pytest.approx(4.458, abs=0.001)  # the DM-PV paper's mid-fusion size, 4.45 M
    assert ir["nc"] == 6 and ir["imgsz"] == 640
