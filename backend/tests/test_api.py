"""The HTTP and WebSocket API, end to end through the real app (fake models, real decoding, real video files)."""

import json
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect

from pvinspect import alignment, pipeline
from pvinspect.api import create_app
from pvinspect.api.limits import BodyLimitMiddleware
from pvinspect.config import MIB
from pvinspect.detection import DetectorRegistry
from pvinspect.encoder import ffmpeg_path
from pvinspect.imaging import decode_image
from pvinspect.streams import StreamManager

from .conftest import (
    FakeBackend,
    FakeSource,
    as_thermal,
    as_visible,
    gray_frame,
    heat,
    jpeg,
    png,
    scene,
    thermal_frame,
    thermal_view,
    visible_frame,
    wait_until,
    write_video,
)

URL = "rtsp://203.0.113.7:8554/drone1"
needs_ffmpeg = pytest.mark.skipif(ffmpeg_path() is None, reason="ffmpeg is not installed")


def image(frame=None, name="frame.jpg"):
    return {"file": (name, jpeg(thermal_frame() if frame is None else frame), "image/jpeg")}


@pytest.fixture
def make_client(settings, registry):
    """A client on an app whose stream manager plays the given fake sources instead of opening URLs."""
    clients = []

    def make(sources=(), registry_=None, **overrides):
        config = settings.model_copy(update=overrides)
        queue = list(sources)
        reg = registry_ or registry
        streams = StreamManager(
            reg, config, source_factory=lambda url: queue.pop(0), resolver=lambda host: ["203.0.113.7"]
        )
        client = TestClient(create_app(config, registry=reg, streams=streams))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


# ---- basics ------------------------------------------------------------------------------------------------------


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok", "version": "0.1.0", "detectors_ready": 5}


def test_healthz_without_weights_still_answers(settings, tmp_path):
    with TestClient(create_app(settings.model_copy(update={"weights_dir": tmp_path / "none"}))) as client:
        assert client.get("/healthz").json()["detectors_ready"] == 0


def test_detectors_are_listed(client):
    detectors = client.get("/api/v1/detectors").json()
    assert [d["key"] for d in detectors] == [
        "dmpv-yolov8n",
        "dmpv-yolo12n",
        "closeup-yolov8n",
        "pair-yolov8n",
        "pair-yolo12n",
    ]
    assert detectors[0]["modalities"] == ["ir", "rgb"] and detectors[0]["ready"]


def test_the_api_describes_itself(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/api/v1/images", "/api/v1/videos", "/api/v1/streams", "/api/v1/streams/{stream_id}/mjpeg"} <= set(paths)


# ---- images ------------------------------------------------------------------------------------------------------


def test_a_thermal_image_is_detected_with_the_thermal_model(client, backends):
    response = client.post("/api/v1/images", files=image())
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"], body["modality"], body["recoloured"]) == (160, 120, "ir", False)
    assert body["detector"] == "dmpv-yolov8n"
    assert body["counts"] == {"Single Hotspot": 1}
    assert body["detections"] == [
        {"box": [10.0, 10.0, 50.0, 50.0], "cls": "Single Hotspot", "conf": 0.9, "track_id": None}
    ]
    assert list(backends) == ["yolov8n_ir"]


def test_a_visible_png_goes_to_the_visible_model(client, backends):
    response = client.post("/api/v1/images", files={"file": ("photo.png", png(visible_frame()), "image/png")})
    assert response.json()["modality"] == "rgb"
    assert response.json()["counts"] == {"Bird Droppings": 1}
    assert list(backends) == ["yolov8n_rgb"]


def test_a_grayscale_thermal_image_is_reported_as_recoloured(client):
    body = client.post("/api/v1/images", files=image(gray_frame())).json()
    assert (body["modality"], body["recoloured"]) == ("ir", True)


def test_image_options_are_applied(client, backends):
    options = {"detector": "dmpv-yolo12n", "modality": "rgb", "conf": 0.85, "iou": 0.5, "show_all": True}
    body = client.post("/api/v1/images", files=image(), data={"options": json.dumps(options)}).json()
    assert body["modality"] == "rgb"
    assert body["counts"] == {"Single Hotspot": 1}, "show_all keeps the thermal class; conf 0.85 drops the 0.8 box"
    assert backends["yolo12n_rgb"].calls == [{"shape": (120, 160, 3), "conf": 0.85, "iou": 0.5, "imgsz": 640}]


def test_render_answers_with_the_annotated_picture(client):
    response = client.post("/api/v1/images?render=true", files=image())
    assert response.headers["content-type"] == "image/jpeg"
    assert decode_image(response.content).shape == (120, 160, 3)
    assert response.content != jpeg(thermal_frame())


def test_large_images_are_scaled_and_the_answer_says_to_what(make_client):
    client = make_client(max_image_side=100)
    body = client.post("/api/v1/images", files=image(thermal_frame(400, 200))).json()
    assert (body["width"], body["height"]) == (100, 50)


@pytest.mark.parametrize(
    ("options", "problem"),
    [
        ('{"conf": 7}', "conf"),
        ('{"modality": "x-ray"}', "modality"),
        ("not json", ""),
        ("[1, 2]", ""),
    ],
)
def test_bad_image_options_are_explained(client, options, problem):
    response = client.post("/api/v1/images", files=image(), data={"options": options})
    assert response.status_code == 422
    errors = response.json()["detail"]
    assert errors and all("input" not in e and "url" not in e for e in errors)
    if problem:
        assert errors[0]["loc"] == [problem]


def test_a_file_that_is_not_an_image_is_refused(client):
    response = client.post("/api/v1/images", files={"file": ("x.jpg", b"#EXTM3U\nhttp://example.com", "image/jpeg")})
    assert response.status_code == 415
    assert "not a supported image" in response.json()["detail"]


def test_an_image_needs_a_file(client):
    assert client.post("/api/v1/images").status_code == 422


@pytest.mark.parametrize(
    ("options", "status", "words"),
    [
        ({"detector": "nope"}, 404, "unknown detector"),
        ({"detector": "closeup-yolov8n"}, 422, "visible-light input only"),
    ],
)
def test_detector_problems_have_their_own_status(client, options, status, words):
    response = client.post("/api/v1/images", files=image(), data={"options": json.dumps(options)})
    assert response.status_code == status
    assert words in response.json()["detail"]


def test_missing_weights_answer_503(make_client, tmp_path):
    client = make_client(registry_=DetectorRegistry(tmp_path))
    response = client.post("/api/v1/images", files=image())
    assert response.status_code == 503
    assert "yolov8n_ir.pt" in response.json()["detail"]


def test_an_image_over_the_limit_is_refused(make_client):
    client = make_client(max_image_bytes=1000)
    response = client.post("/api/v1/images", files=image())
    assert response.status_code == 413
    assert "the image is larger" in response.json()["detail"]


# ---- image pairs -------------------------------------------------------------------------------------------------


def pair(ir=None, rgb=None):
    return {
        "ir": ("ir.jpg", jpeg(thermal_frame() if ir is None else ir), "image/jpeg"),
        "rgb": ("rgb.png", png(visible_frame() if rgb is None else rgb), "image/png"),
    }


OFF = {"options": json.dumps({"align": "off"})}


def test_a_registered_pair_is_detected_with_the_dual_branch_model(client, backends):
    response = client.post("/api/v1/pairs", files=pair(), data=OFF)
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"], body["recoloured"], body["warnings"]) == (160, 120, False, [])
    assert body["detector"] == "pair-yolov8n"
    assert body["counts"] == {"Single Hotspot": 1, "Bird Droppings": 1}
    assert body["alignment"] == {
        "state": "off",
        "score": None,
        "margin": None,
        "ir_size": [160, 120],
        "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "searched": [0, 0, 160, 120],
    }
    assert list(backends) == ["yolov8n_mid_1024"]
    assert backends["yolov8n_mid_1024"].calls == [{"shape": (120, 160, 6), "conf": 0.25, "iou": 0.7, "imgsz": 1024}]


def test_pair_options_are_applied(client, backends):
    options = {"detector": "pair-yolo12n", "conf": 0.85, "iou": 0.5, "align": "off"}
    body = client.post("/api/v1/pairs", files=pair(), data={"options": json.dumps(options)}).json()
    assert body["counts"] == {"Single Hotspot": 1}
    assert backends["yolo12n_mid_1024"].calls == [{"shape": (120, 160, 6), "conf": 0.85, "iou": 0.5, "imgsz": 1024}]


def test_a_grayscale_thermal_image_in_a_pair_is_recoloured(client, backends):
    body = client.post("/api/v1/pairs", files=pair(ir=gray_frame()), data=OFF).json()
    assert body["recoloured"] is True
    thermal = backends["yolov8n_mid_1024"].image[..., :3]
    assert (thermal[..., 0] != thermal[..., 2]).any(), "the model must see the palette, not gray"


@pytest.mark.parametrize("on", ["ir", "rgb"])
def test_a_pair_can_be_rendered_on_either_image(client, on):
    response = client.post(f"/api/v1/pairs?render={on}", files=pair(), data=OFF)
    assert response.headers["content-type"] == "image/jpeg"
    picture = decode_image(response.content)
    assert picture.shape == (120, 160, 3)
    source = thermal_frame() if on == "ir" else visible_frame()
    corner = (slice(0, 8), slice(130, 160))  # away from the boxes
    assert abs(picture[corner].astype(int) - source[corner].astype(int)).mean() < 12


def test_without_alignment_the_sizes_must_match_even_if_scaling_would_hide_it(make_client):
    client = make_client(max_image_side=100)
    files = pair(ir=thermal_frame(320, 240), rgb=visible_frame(640, 480))
    response = client.post("/api/v1/pairs", files=files, data=OFF)
    assert response.status_code == 422
    assert "320x240 and the visible one 640x480" in response.json()["detail"]
    assert "must be registered first" in response.json()["detail"]
    files = pair(ir=thermal_frame(400, 200), rgb=visible_frame(400, 200))
    body = client.post("/api/v1/pairs", files=files, data=OFF).json()
    assert (body["width"], body["height"]) == (100, 50)


def rainbow(gray):
    """A thermal picture in a palette the models do not know."""
    return cv2.applyColorMap(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.COLORMAP_JET)


PLACEMENT = np.array([[1.5, 0.0, 100.0], [0.0, 1.5, 70.0]])  # thermal 300x220 -> visible 640x480


def raw_pair():
    return pair(ir=thermal_view(heat(), PLACEMENT, (300, 220)), rgb=as_visible(scene()))


def test_a_raw_pair_is_aligned_and_only_the_shared_part_is_searched(client, backends):
    response = client.post("/api/v1/pairs", files=raw_pair())
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"], body["warnings"]) == (640, 480, [])
    found = body["alignment"]
    assert found["state"] == "aligned" and found["ir_size"] == [300, 220]
    assert np.allclose(found["matrix"], PLACEMENT, atol=4) and np.allclose(
        np.array(found["matrix"])[:, :2], np.eye(2) * 1.5, atol=0.03
    )
    x1, y1, x2, y2 = found["searched"]
    assert np.allclose([x1, y1, x2, y2], [100, 70, 550, 400], atol=5)
    # The model saw the cut-out; its boxes come back in pixels of the whole visible image.
    assert backends["yolov8n_mid_1024"].calls[0]["shape"] == (y2 - y1, x2 - x1, 6)
    assert body["detections"][0]["box"] == [10.0 + x1, 10.0 + y1, 50.0 + x1, 50.0 + y1]


def test_both_halves_of_what_the_model_sees_show_the_same_place(client, backends):
    body = client.post("/api/v1/pairs", files=raw_pair()).json()
    seen = backends["yolov8n_mid_1024"].image
    thermal, visible = cv2.cvtColor(seen[..., :3], cv2.COLOR_BGR2GRAY), seen[..., 3:]
    x1, y1, x2, y2 = body["alignment"]["searched"]
    assert np.array_equal(visible, as_visible(scene())[y1:y2, x1:x2])
    # The heat of that very cut-out, not of a neighbouring one.
    inner = (slice(10, -10), slice(10, -10))
    right, wrong = heat()[y1:y2, x1:x2], heat()[y1 + 25 : y2 + 25, x1 + 25 : x2 + 25]
    likeness = [np.corrcoef(thermal[inner].ravel(), w[inner].ravel())[0, 1] for w in (right, wrong)]
    assert likeness[0] > 0.9 > likeness[1] + 0.1


def test_large_raw_pairs_are_answered_in_the_scaled_frame(make_client):
    client = make_client(max_image_side=320)
    body = client.post("/api/v1/pairs", files=raw_pair()).json()
    assert (body["width"], body["height"]) == (320, 240)
    assert np.allclose(body["alignment"]["matrix"], PLACEMENT / 2, atol=2)


def test_a_raw_pair_is_rendered_with_the_thermal_image_laid_onto_the_visible_one(client):
    picture = decode_image(client.post("/api/v1/pairs?render=ir", files=raw_pair()).content)
    assert picture.shape == (480, 640, 3)
    assert picture[:40].mean() < 5, "outside the thermal view there is nothing"
    assert picture[100:380, 130:520].mean() > 30


def test_a_nearly_registered_pair_keeps_the_whole_frame(client):
    shift = np.array([[0.98, 0.0, 10.0], [0.0, 0.98, 4.0]])
    files = pair(ir=thermal_view(heat(), shift, (640, 480)), rgb=as_visible(scene()))
    found = client.post("/api/v1/pairs", files=files).json()["alignment"]
    assert found["state"] == "aligned" and found["searched"] == [0, 0, 640, 480]
    assert np.allclose(found["matrix"], shift, atol=3)


def test_a_registered_pair_is_left_exactly_as_it_is(client, backends):
    files = pair(ir=as_thermal(heat()), rgb=as_visible(scene()))
    body = client.post("/api/v1/pairs", files=files).json()
    assert (body["alignment"]["state"], body["warnings"]) == ("registered", [])
    assert body["alignment"]["matrix"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert body["alignment"]["score"] > 0.3
    assert np.array_equal(backends["yolov8n_mid_1024"].image[..., 3:], as_visible(scene()))


def test_an_unalignable_pair_of_one_size_is_used_as_it_is_with_a_warning(client):
    body = client.post("/api/v1/pairs", files=pair()).json()
    assert body["alignment"]["state"] == "failed"
    assert body["alignment"]["matrix"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert ["could not be aligned" in w for w in body["warnings"]] == [True]


def test_an_unalignable_pair_of_two_sizes_is_refused(client, backends):
    files = pair(ir=thermal_view(heat(seed=3), PLACEMENT, (300, 220)), rgb=as_visible(scene(seed=103)))
    response = client.post("/api/v1/pairs", files=files)
    assert response.status_code == 422
    assert "could not be aligned" in response.json()["detail"]
    assert backends == {}


def test_an_uncertain_alignment_is_used_with_a_warning(client, monkeypatch):
    monkeypatch.setattr(alignment, "SURE_MARGIN", 2.0)
    body = client.post("/api/v1/pairs", files=raw_pair()).json()
    assert body["alignment"]["state"] == "aligned"
    assert ["alignment is uncertain" in w for w in body["warnings"]] == [True]


def test_detector_problems_are_reported_before_aligning(client, monkeypatch):
    monkeypatch.setattr(pipeline, "align", lambda *_: pytest.fail("aligned for a request that cannot run"))
    options = {"options": json.dumps({"detector": "dmpv-yolov8n"})}
    assert client.post("/api/v1/pairs", files=raw_pair(), data=options).status_code == 422


def test_swapped_images_are_refused(client):
    response = client.post("/api/v1/pairs", files=pair(ir=visible_frame(), rgb=thermal_frame()))
    assert response.status_code == 422
    assert "look swapped" in response.json()["detail"]


@pytest.mark.parametrize(
    ("frames", "words"),
    [
        ({"ir": rainbow(heat()), "rgb": as_visible(scene())}, "palette the model was trained on"),
        ({"ir": as_thermal(heat(seed=1)), "rgb": as_thermal(heat(seed=2))}, "looks like a thermal one"),
    ],
)
def test_a_doubtful_pair_is_detected_with_a_warning(client, frames, words):
    response = client.post("/api/v1/pairs", files=pair(**frames), data=OFF)
    assert response.status_code == 200
    assert [words in w for w in response.json()["warnings"]] == [True]


@pytest.mark.parametrize("which", ["ir", "rgb", "both"])
@pytest.mark.parametrize("align", ["auto", "off"])
def test_a_thin_picture_is_refused_before_it_is_blown_up(client, backends, monkeypatch, which, align):
    thin = np.zeros((6000, 1, 3), np.uint8)
    assert len(png(thin)) < 1000, "a few hundred bytes on the wire"
    monkeypatch.setattr(cv2, "warpAffine", lambda *_, **__: pytest.fail("it was scaled"))
    files = pair(ir=thin if which != "rgb" else None, rgb=thin if which != "ir" else None)
    files["ir"] = ("ir.png", png(thin if which != "rgb" else thermal_frame()), "image/png")
    response = client.post("/api/v1/pairs", files=files, data={"options": json.dumps({"align": align})})
    assert response.status_code == 422
    assert "1x6000" in response.json()["detail"] and "at least 64 pixels" in response.json()["detail"]
    assert backends == {}


def test_a_thin_visible_picture_alone_is_harmless(client, backends):
    response = client.post("/api/v1/pairs", files=visible_alone(np.zeros((6000, 1, 3), np.uint8)))
    assert response.status_code == 200
    assert max(backends["yolov8n_rgb"].calls[0]["shape"]) <= 1920


def test_a_recoloured_photo_is_refused_as_a_thermal_image(client, backends):
    photo = as_visible(scene())
    fake = cv2.applyColorMap(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
    for options in ({}, {"align": "off"}):
        data = {"options": json.dumps(options)}
        response = client.post("/api/v1/pairs", files=pair(ir=fake, rgb=photo), data=data)
        assert response.status_code == 422
        assert "looks made from the visible one" in response.json()["detail"]
    assert backends == {}


def test_a_recoloured_cut_out_is_refused_too(client, backends):
    photo = as_visible(scene())
    cut = cv2.warpAffine(photo, PLACEMENT, (300, 220), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    fake = cv2.applyColorMap(cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
    response = client.post("/api/v1/pairs", files=pair(ir=fake, rgb=photo))
    assert response.status_code == 422 and backends == {}


# ---- the visible image alone -------------------------------------------------------------------------------------


def visible_alone(frame=None):
    return {"rgb": ("rgb.png", png(visible_frame() if frame is None else frame), "image/png")}


@pytest.mark.parametrize(
    ("options", "ran", "weights"),
    [
        ({}, "dmpv-yolov8n", "yolov8n_rgb"),
        ({"detector": "pair-yolo12n"}, "dmpv-yolo12n", "yolo12n_rgb"),
    ],
)
def test_without_a_thermal_image_only_visible_faults_are_looked_for(client, backends, options, ran, weights):
    data = {"options": json.dumps(options)}
    response = client.post("/api/v1/pairs", files=visible_alone(), data=data)
    assert response.status_code == 200
    body = response.json()
    assert (body["mode"], body["detector"], body["alignment"], body["recoloured"]) == ("visible_only", ran, None, False)
    assert body["counts"] == {"Bird Droppings": 1}, "the model's hotspot must not be reported"
    assert body["not_checked"] == ["Single Hotspot", "Large-area Hotspot", "Diode Short Circuit"]
    assert ["were not checked" in w for w in body["warnings"]] == [True]
    assert list(backends) == [weights], "no pair model, no made-up thermal image"
    assert backends[weights].calls[0]["shape"] == (120, 160, 3)


def test_a_pair_checks_every_class(client):
    body = client.post("/api/v1/pairs", files=pair(), data=OFF).json()
    assert (body["mode"], body["not_checked"]) == ("pair", [])


def test_thresholds_apply_to_the_visible_image_alone(client, backends):
    data = {"options": json.dumps({"conf": 0.85, "iou": 0.5})}
    assert client.post("/api/v1/pairs", files=visible_alone(), data=data).json()["counts"] == {}
    assert backends["yolov8n_rgb"].calls[0] == {"shape": (120, 160, 3), "conf": 0.85, "iou": 0.5, "imgsz": 640}


def test_the_visible_image_alone_can_be_rendered(client):
    response = client.post("/api/v1/pairs?render=rgb", files=visible_alone())
    assert response.headers["content-type"] == "image/jpeg"
    assert decode_image(response.content).shape == (120, 160, 3)
    response = client.post("/api/v1/pairs?render=ir", files=visible_alone())
    assert response.status_code == 422 and "no thermal image to draw on" in response.json()["detail"]


def test_a_thermal_picture_sent_as_the_visible_one_alone_gets_a_warning(client):
    body = client.post("/api/v1/pairs", files=visible_alone(thermal_frame())).json()
    assert [w for w in body["warnings"] if "looks like a thermal one" in w]


def test_the_fallback_needs_the_visible_weights_not_the_pair_ones(make_client, tmp_path):
    (tmp_path / "yolov8n_rgb.pt").write_bytes(b"x")
    seen = FakeBackend(tmp_path / "yolov8n_rgb.pt")
    client = make_client(registry_=DetectorRegistry(tmp_path, loader=lambda path: seen))
    assert client.post("/api/v1/pairs", files=visible_alone()).status_code == 200
    data = {"options": json.dumps({"detector": "pair-yolo12n"})}
    response = client.post("/api/v1/pairs", files=visible_alone(), data=data)
    assert response.status_code == 503 and "yolo12n_rgb.pt" in response.json()["detail"]


def test_a_one_image_detector_is_refused_for_the_visible_image_alone_too(client):
    data = {"options": json.dumps({"detector": "dmpv-yolov8n"})}
    response = client.post("/api/v1/pairs", files=visible_alone(), data=data)
    assert response.status_code == 422 and "for a pair use" in response.json()["detail"]


def test_a_visible_image_alone_is_scaled_down_like_any_other(make_client):
    client = make_client(max_image_side=80)
    body = client.post("/api/v1/pairs", files=visible_alone()).json()
    assert (body["width"], body["height"]) == (80, 60)


def test_the_visible_image_is_always_needed(client):
    files = pair()
    del files["rgb"]
    assert client.post("/api/v1/pairs", files=files).status_code == 422


@pytest.mark.parametrize(
    ("options", "status", "words"),
    [
        ({"detector": "nope"}, 404, "unknown detector"),
        ({"detector": "dmpv-yolov8n"}, 422, "for a pair use"),
        ({"conf": 7}, 422, "conf"),
        ({"align": "maybe"}, 422, "align"),
    ],
)
def test_bad_pair_options_are_explained(client, options, status, words):
    response = client.post("/api/v1/pairs", files=pair(), data={"options": json.dumps(options)})
    assert response.status_code == status
    assert words in json.dumps(response.json()["detail"])


@pytest.mark.parametrize("which", ["ir", "rgb"])
def test_a_pair_file_that_is_not_an_image_is_refused(client, which):
    files = pair()
    files[which] = ("x.jpg", b"#EXTM3U", "image/jpeg")
    assert client.post("/api/v1/pairs", files=files).status_code == 415


def test_each_image_of_a_pair_has_the_image_limit(make_client):
    one = len(jpeg(thermal_frame()))
    client = make_client(max_image_bytes=one)
    big = {"rgb": ("rgb.jpg", jpeg(thermal_frame()) + b"0", "image/jpeg")}
    response = client.post("/api/v1/pairs", files=pair() | big)
    assert response.status_code == 413
    assert "the visible image is larger" in response.json()["detail"]


def test_two_images_at_the_limit_fit_in_one_request(make_client):
    # Each is under its own limit; together they are over the limit for one image.
    ir, rgb = png(thermal_frame()), png(visible_frame())
    pad = 3 * MIB
    client = make_client(max_image_bytes=pad + max(len(ir), len(rgb)))
    files = {
        "ir": ("ir.png", ir + b"\0" * pad, "image/png"),
        "rgb": ("rgb.png", rgb + b"\0" * pad, "image/png"),
    }
    assert client.post("/api/v1/pairs", files=files, data=OFF).status_code == 200


@pytest.mark.parametrize("kind", ["image", "video", "stream"])
def test_pair_detectors_are_refused_where_there_is_one_input(client, tmp_path, kind):
    options = {"detector": "pair-yolov8n"}
    if kind == "image":
        response = client.post("/api/v1/images", files=image(), data={"options": json.dumps(options)})
    elif kind == "video":
        path = write_video(tmp_path / "v.avi", [thermal_frame()] * 3)
        files = {"file": ("v.avi", path.read_bytes(), "video/x-msvideo")}
        response = client.post("/api/v1/videos", files=files, data={"options": json.dumps(options)})
    else:
        response = client.post("/api/v1/streams", json={"kind": "push", "options": options})
    assert response.status_code == 422
    assert "image pairs only" in response.json()["detail"]


# ---- body limits -------------------------------------------------------------------------------------------------


def test_an_upload_far_over_the_limit_is_refused_before_it_is_read(make_client):
    client = make_client(max_image_bytes=1000)
    response = client.post(
        "/api/v1/images", files={"file": ("big.jpg", b"\xff\xd8\xff" + b"0" * (2 * MIB), "image/jpeg")}
    )
    assert response.status_code == 413
    assert "request body is larger" in response.json()["detail"]


def test_a_body_that_does_not_declare_its_length_is_cut_off_at_the_limit(client):
    def chunks():
        for _ in range(3):
            yield b"x" * MIB

    response = client.post("/api/v1/streams", content=chunks(), headers={"content-type": "application/json"})
    assert response.status_code == 413


def test_body_limit_middleware_leaves_other_traffic_alone():
    async def echo(request):
        return PlainTextResponse(str(len(await request.body())))

    async def socket(ws):
        await ws.accept()
        await ws.send_text("hi")
        await ws.close()

    app = Starlette(routes=[Route("/", echo, methods=["GET", "POST"]), WebSocketRoute("/ws", socket)])
    app.add_middleware(BodyLimitMiddleware, limit_for=lambda path: 10)
    with TestClient(app) as client:
        assert client.get("/").text == "0"
        assert client.post("/", content=b"12345").text == "5"
        assert client.post("/", content=b"x" * 11).status_code == 413
        assert client.post("/", content=iter([b"x" * 6, b"x" * 6])).status_code == 413
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_text() == "hi"


# ---- videos ------------------------------------------------------------------------------------------------------


def upload(client, path, options=None):
    data = {"options": json.dumps(options)} if options else {}
    with open(path, "rb") as handle:
        return client.post("/api/v1/videos", files={"file": (path.name, handle, "video/x-msvideo")}, data=data)


def finished_job(client, job_id):
    return wait_until(
        lambda: (j := client.get(f"/api/v1/videos/{job_id}").json())["state"] not in ("queued", "running") and j
    )


@needs_ffmpeg
def test_a_video_is_processed_and_the_annotated_copy_can_be_fetched(client, tmp_path):
    path = write_video(tmp_path / "flight.avi", [thermal_frame()] * 12, fps=10.0)
    response = upload(client, path, {"stride": 3, "min_hits": 2})
    assert response.status_code == 202
    queued = response.json()
    assert queued["filename"] == "flight.avi" and queued["state"] in ("queued", "running")
    assert queued["options"]["stride"] == 3

    job = finished_job(client, queued["id"])
    assert (job["state"], job["progress"], job["error"]) == ("done", 1.0, None)
    result = job["result"]
    assert (result["frames_read"], result["frames_processed"]) == (12, 4)
    assert (result["width"], result["height"], result["modality"]) == (160, 120, "ir")
    assert result["classes"] == [
        {"cls": "Single Hotspot", "frames": 4, "max_at_once": 1, "unique": 1, "mean_conf": 0.9}
    ]
    assert result["tracks"][0]["hits"] == 4
    assert result["annotated"] and result["warnings"] == []

    video = client.get(f"/api/v1/videos/{queued['id']}/annotated")
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert video.content[4:8] == b"ftyp"

    listed = client.get("/api/v1/videos").json()
    assert [j["id"] for j in listed] == [queued["id"]]
    assert listed[0]["result"] is None, "the list is the short form"

    assert client.delete(f"/api/v1/videos/{queued['id']}").status_code == 204
    assert client.get(f"/api/v1/videos/{queued['id']}").status_code == 404
    assert client.get("/api/v1/videos").json() == []


def test_without_ffmpeg_the_detections_still_come_back(client, tmp_path, monkeypatch):
    monkeypatch.setattr("pvinspect.encoder.ffmpeg_path", lambda: None)
    path = write_video(tmp_path / "flight.avi", [thermal_frame()] * 4)
    job = finished_job(client, upload(client, path).json()["id"])
    assert job["state"] == "done"
    assert not job["result"]["annotated"]
    assert "ffmpeg is not installed" in job["result"]["warnings"][0]
    missing = client.get(f"/api/v1/videos/{job['id']}/annotated")
    assert missing.status_code == 404
    assert "no annotated video" in missing.json()["detail"]


def test_a_file_that_is_not_a_video_is_refused(client, tmp_path):
    playlist = tmp_path / "evil.mp4"
    playlist.write_text("#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n")
    response = upload(client, playlist)
    assert response.status_code == 415
    assert client.get("/api/v1/videos").json() == []


def test_a_video_over_the_limit_is_refused_and_nothing_is_kept(make_client, tmp_path, settings):
    client = make_client(max_video_bytes=2000)
    path = write_video(tmp_path / "flight.avi", [thermal_frame()] * 12)
    assert path.stat().st_size > 2000
    assert upload(client, path).status_code == 413
    assert client.get("/api/v1/videos").json() == []
    jobs_dir = settings.work_dir / "jobs"
    assert not jobs_dir.exists() or list(jobs_dir.iterdir()) == []


def test_bad_video_options_and_unknown_detectors_are_refused(client, tmp_path):
    path = write_video(tmp_path / "flight.avi", [thermal_frame()] * 2)
    assert upload(client, path, {"stride": 0}).status_code == 422
    assert upload(client, path, {"detector": "nope"}).status_code == 404
    assert client.get("/api/v1/videos").json() == []


def test_unknown_jobs_are_404(client):
    for call in (client.get, client.delete):
        assert call("/api/v1/videos/nope").status_code == 404
    assert client.get("/api/v1/videos/nope/annotated").status_code == 404


# ---- streams: REST -----------------------------------------------------------------------------------------------


def test_a_push_stream_can_be_made_listed_and_stopped(client):
    created = client.post("/api/v1/streams", json={"kind": "push", "name": "phone", "options": {"conf": 0.4}})
    assert created.status_code == 201
    stream = created.json()
    assert (stream["kind"], stream["name"], stream["state"], stream["source"]) == ("push", "phone", "idle", None)
    assert stream["options"]["conf"] == 0.4
    assert client.get(f"/api/v1/streams/{stream['id']}").json()["id"] == stream["id"]
    assert [s["id"] for s in client.get("/api/v1/streams").json()] == [stream["id"]]
    assert client.delete(f"/api/v1/streams/{stream['id']}").status_code == 204
    assert client.get(f"/api/v1/streams/{stream['id']}").status_code == 404
    assert client.delete(f"/api/v1/streams/{stream['id']}").status_code == 404


def test_a_pull_stream_reads_its_url_and_hides_the_credentials(make_client):
    client = make_client([FakeSource([thermal_frame()] * 3, frame_count=0)])
    created = client.post("/api/v1/streams", json={"kind": "pull", "url": "rtsp://pilot:secret@203.0.113.7/live"})
    assert created.status_code == 201
    assert created.json()["source"] == "rtsp://***@203.0.113.7/live"
    stream = wait_until(
        lambda: (s := client.get(f"/api/v1/streams/{created.json()['id']}").json())["state"] == "ended" and s
    )
    assert stream["frames_in"] == 3 and stream["frames_processed"] >= 1
    assert stream["modality"] == "ir"
    assert "secret" not in json.dumps(stream)


@pytest.mark.parametrize(
    ("body", "status", "words"),
    [
        ({"kind": "pull"}, 422, "needs a url"),
        ({"kind": "pull", "url": "   "}, 422, "needs a url"),
        ({"kind": "push", "url": URL}, 422, "takes no url"),
        ({"kind": "carrier-pigeon"}, 422, ""),
        ({"kind": "pull", "url": "file:///etc/passwd"}, 422, "is not allowed"),
        ({"kind": "pull", "url": "http://169.254.169.254/latest"}, 422, "does not open"),
        ({"kind": "push", "options": {"detector": "nope"}}, 404, "unknown detector"),
        ({"kind": "push", "options": {"detector": "closeup-yolov8n", "modality": "ir"}}, 422, "visible-light"),
    ],
)
def test_stream_requests_that_cannot_work_are_refused(client, body, status, words):
    response = client.post("/api/v1/streams", json=body)
    assert response.status_code == status
    assert words in json.dumps(response.json())
    assert client.get("/api/v1/streams").json() == []


def test_too_many_streams(make_client):
    client = make_client(max_streams=1)
    assert client.post("/api/v1/streams", json={"kind": "push"}).status_code == 201
    refused = client.post("/api/v1/streams", json={"kind": "push"})
    assert refused.status_code == 429
    assert "stop one first" in refused.json()["detail"]


# ---- streams: watching -------------------------------------------------------------------------------------------


def gated_pull(make_client, frames=3):
    gate = threading.Event()
    client = make_client([FakeSource([thermal_frame()] * frames, frame_count=0, gate=gate, delay=0.02)])
    stream_id = client.post("/api/v1/streams", json={"kind": "pull", "url": URL}).json()["id"]
    return client, stream_id, gate


def test_events_arrive_for_every_processed_frame_then_the_end(make_client):
    client, stream_id, gate = gated_pull(make_client)
    with client.websocket_connect(f"/ws/streams/{stream_id}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["stream"]["id"] == stream_id
        gate.set()
        frames = []
        while (message := ws.receive_json())["type"] == "frame":
            frames.append(message)
    assert message == {"type": "end", "state": "ended", "error": "the stream ended or dropped", "summary": None}
    assert [f["index"] for f in frames] == list(range(len(frames))) and frames
    first = frames[0]
    assert (first["modality"], first["width"], first["height"]) == ("ir", 160, 120)
    assert first["detections"] == [
        {"box": [10.0, 10.0, 50.0, 50.0], "cls": "Single Hotspot", "conf": 0.9, "track_id": 1}
    ]
    assert client.get(f"/api/v1/streams/{stream_id}").json()["viewers"] == 0


def test_watching_a_finished_stream_says_so_at_once(make_client):
    client, stream_id, gate = gated_pull(make_client, frames=1)
    gate.set()
    wait_until(lambda: client.get(f"/api/v1/streams/{stream_id}").json()["state"] == "ended")
    with client.websocket_connect(f"/ws/streams/{stream_id}") as ws:
        assert ws.receive_json()["type"] == "hello"
        assert ws.receive_json()["type"] == "end"


def test_a_viewer_that_leaves_a_silent_stream_is_forgotten(client):
    stream_id = client.post("/api/v1/streams", json={"kind": "push"}).json()["id"]
    with client.websocket_connect(f"/ws/streams/{stream_id}") as ws:
        ws.receive_json()
        assert client.get(f"/api/v1/streams/{stream_id}").json()["viewers"] == 1
    wait_until(lambda: client.get(f"/api/v1/streams/{stream_id}").json()["viewers"] == 0)


def test_mjpeg_carries_the_annotated_frames(make_client):
    client, stream_id, gate = gated_pull(make_client)
    answer = {}
    reader = threading.Thread(target=lambda: answer.update(r=client.get(f"/api/v1/streams/{stream_id}/mjpeg")))
    reader.start()
    wait_until(lambda: client.get(f"/api/v1/streams/{stream_id}").json()["viewers"] == 1)
    gate.set()
    reader.join(10)
    response = answer["r"]
    assert response.status_code == 200
    assert response.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
    assert response.headers["x-accel-buffering"] == "no"
    parts = response.content.split(b"--frame\r\n")[1:]
    assert parts
    for part in parts:
        headers, _, body = part.partition(b"\r\n\r\n")
        assert b"Content-Type: image/jpeg" in headers
        picture = body[: int(headers.split(b"Content-Length: ")[1])]
        assert decode_image(picture).shape == (120, 160, 3)


@pytest.mark.parametrize("path", ["/ws/streams/nope", "/ws/streams/nope/ingest"])
def test_websockets_to_unknown_streams_close_with_4404(client, path):
    with client.websocket_connect(path) as ws, pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    assert closed.value.code == 4404
    assert client.get("/api/v1/streams/nope/mjpeg").status_code == 404


# ---- streams: pushing --------------------------------------------------------------------------------------------


@pytest.fixture
def push_stream(client):
    return client.post("/api/v1/streams", json={"kind": "push"}).json()["id"]


def test_pushed_frames_are_answered_and_reach_the_viewers(client, push_stream):
    with (
        client.websocket_connect(f"/ws/streams/{push_stream}") as viewer,
        client.websocket_connect(f"/ws/streams/{push_stream}/ingest") as pusher,
    ):
        assert viewer.receive_json()["type"] == "hello"
        for index in range(2):
            pusher.send_bytes(jpeg(thermal_frame()))
            answer = pusher.receive_json()
            assert (answer["type"], answer["index"]) == ("frame", index)
            assert answer["detections"][0]["cls"] == "Single Hotspot" and answer["detections"][0]["track_id"] == 1
            assert viewer.receive_json() == answer
        assert client.get(f"/api/v1/streams/{push_stream}").json()["state"] == "running"
    wait_until(lambda: client.get(f"/api/v1/streams/{push_stream}").json()["state"] == "idle")


def test_bad_pushed_messages_are_answered_with_errors_and_the_connection_stays(make_client):
    client = make_client(max_frame_bytes=20_000)
    stream_id = client.post("/api/v1/streams", json={"kind": "push"}).json()["id"]
    with client.websocket_connect(f"/ws/streams/{stream_id}/ingest") as pusher:
        pusher.send_text("hello")
        assert "binary message" in pusher.receive_json()["detail"]
        pusher.send_bytes(b"x" * 20_001)
        assert "frame larger" in pusher.receive_json()["detail"]
        pusher.send_bytes(b"not an image")
        assert "not a supported image" in pusher.receive_json()["detail"]
        pusher.send_bytes(jpeg(thermal_frame()))
        assert pusher.receive_json()["type"] == "frame"


def test_only_one_client_may_push_into_a_stream(client, push_stream):
    with client.websocket_connect(f"/ws/streams/{push_stream}/ingest") as first:
        with (
            client.websocket_connect(f"/ws/streams/{push_stream}/ingest") as second,
            pytest.raises(WebSocketDisconnect) as closed,
        ):
            second.receive_json()
        assert (closed.value.code, closed.value.reason) == (4409, "another client is already sending")
        first.send_bytes(jpeg(thermal_frame()))
        assert first.receive_json()["type"] == "frame"


def test_a_pull_stream_does_not_take_pushed_frames(make_client):
    client, stream_id, gate = gated_pull(make_client)
    with (
        client.websocket_connect(f"/ws/streams/{stream_id}/ingest") as ws,
        pytest.raises(WebSocketDisconnect) as closed,
    ):
        ws.receive_json()
    assert closed.value.code == 4409
    gate.set()


def test_stopping_a_stream_ends_its_pusher_and_viewers(client, push_stream):
    with (
        client.websocket_connect(f"/ws/streams/{push_stream}") as viewer,
        client.websocket_connect(f"/ws/streams/{push_stream}/ingest") as pusher,
    ):
        viewer.receive_json()
        assert client.delete(f"/api/v1/streams/{push_stream}").status_code == 204
        assert viewer.receive_json() == {"type": "end", "state": "stopped", "error": None, "summary": None}
        pusher.send_bytes(jpeg(thermal_frame()))
        assert "stopped" in pusher.receive_json()["detail"]
        with pytest.raises(WebSocketDisconnect) as closed:
            pusher.receive_json()
        assert closed.value.code == 4409


# ---- access ------------------------------------------------------------------------------------------------------


@pytest.fixture
def locked(make_client):
    return make_client(api_key="s3cret")


def test_with_a_key_set_calls_without_it_are_refused(locked):
    assert locked.get("/api/v1/detectors").status_code == 401
    assert locked.get("/api/v1/detectors", headers={"X-API-Key": "wrong"}).status_code == 401
    assert locked.post("/api/v1/images", files=image()).status_code == 401
    assert locked.post("/api/v1/streams", json={"kind": "push"}).status_code == 401


def test_the_key_is_accepted_as_header_or_query(locked):
    assert locked.get("/api/v1/detectors", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert locked.get("/api/v1/detectors?api_key=s3cret").status_code == 200


def test_health_needs_no_key(locked):
    assert locked.get("/healthz").status_code == 200


def test_websockets_need_the_key_too(locked):
    stream_id = locked.post("/api/v1/streams", json={"kind": "push"}, headers={"X-API-Key": "s3cret"}).json()["id"]
    for path in (
        f"/ws/streams/{stream_id}",
        f"/ws/streams/{stream_id}/ingest",
        f"/ws/streams/{stream_id}?api_key=wrong",
    ):
        with pytest.raises(WebSocketDisconnect) as refused, locked.websocket_connect(path):
            pass
        assert refused.value.code == 1008
    with locked.websocket_connect(f"/ws/streams/{stream_id}?api_key=s3cret") as ws:
        assert ws.receive_json()["type"] == "hello"
    with locked.websocket_connect(f"/ws/streams/{stream_id}/ingest", headers={"X-API-Key": "s3cret"}) as ws:
        ws.send_bytes(jpeg(thermal_frame()))
        assert ws.receive_json()["type"] == "frame"


def test_cors_is_off_unless_origins_are_configured(make_client):
    origin = {"Origin": "http://localhost:5173"}
    assert "access-control-allow-origin" not in make_client().get("/healthz", headers=origin).headers
    allowed = make_client(cors_origins=["http://localhost:5173"]).get("/healthz", headers=origin)
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"


# ---- less common paths -------------------------------------------------------------------------------------------


def test_saving_an_upload_stops_at_the_limit(tmp_path):
    import io

    from pvinspect.api.routes import _save
    from pvinspect.errors import PayloadTooLarge

    _save(io.BytesIO(b"x" * 10), tmp_path / "ok", 10)
    assert (tmp_path / "ok").read_bytes() == b"x" * 10
    with pytest.raises(PayloadTooLarge):
        _save(io.BytesIO(b"x" * (3 * MIB)), tmp_path / "big", 2 * MIB)
    assert (tmp_path / "big").stat().st_size <= 2 * MIB, "nothing past the limit is written"


def test_a_failed_upload_leaves_no_job_behind(client, tmp_path, monkeypatch, settings):
    def disk_full(src, dst, limit):
        dst.write_bytes(b"partial")
        raise OSError("no space left on device")

    monkeypatch.setattr("pvinspect.api.routes._save", disk_full)
    path = write_video(tmp_path / "flight.avi", [thermal_frame()] * 2)
    with pytest.raises(OSError, match="no space"):
        upload(client, path)
    assert client.get("/api/v1/videos").json() == []
    assert list((settings.work_dir / "jobs").iterdir()) == []


def test_a_viewer_may_send_messages_and_they_are_ignored(client, push_stream):
    with (
        client.websocket_connect(f"/ws/streams/{push_stream}") as viewer,
        client.websocket_connect(f"/ws/streams/{push_stream}/ingest") as pusher,
    ):
        viewer.receive_json()
        viewer.send_text("ping")
        pusher.send_bytes(jpeg(thermal_frame()))
        pusher.receive_json()
        assert viewer.receive_json()["type"] == "frame"
