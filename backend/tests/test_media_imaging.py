import cv2
import numpy as np
import pytest

from pvinspect.errors import InvalidMedia
from pvinspect.imaging import (
    PALETTE,
    color_for,
    decode_image,
    draw_boxes,
    encode_jpeg,
    fit_within,
    guess_modality,
    is_gray,
    recolour,
)
from pvinspect.media import looks_like_video, sniff_image

from .conftest import gray_frame, jpeg, png, thermal_frame, visible_frame, write_video

# ---- file signatures ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ext", "kind"), [(".jpg", "jpeg"), (".png", "png"), (".bmp", "bmp"), (".tiff", "tiff"), (".webp", "webp")]
)
def test_sniff_image_recognises_what_opencv_writes(ext, kind):
    ok, buf = cv2.imencode(ext, visible_frame(32, 32))
    assert ok
    assert sniff_image(buf.tobytes()[:16]) == kind


@pytest.mark.parametrize("head", [b"", b"hello world, not an image", b"RIFF\x00\x00\x00\x00AVI LIST", b"<svg xmlns="])
def test_sniff_image_rejects_everything_else(head):
    assert sniff_image(head) is None


@pytest.mark.parametrize(
    "head",
    [
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",  # mp4
        b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00",  # mov
        b"\x1a\x45\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x1f",  # mkv / webm
        b"\x00\x00\x01\xba\x44\x00\x04\x00",  # mpeg program stream
    ],
)
def test_looks_like_video_accepts_known_containers(head):
    assert looks_like_video(head)


def test_looks_like_video_accepts_a_real_avi(tmp_path):
    path = write_video(tmp_path / "clip.avi", [visible_frame()] * 3)
    assert looks_like_video(path.read_bytes()[:16])


@pytest.mark.parametrize(
    "head",
    [
        b"#EXTM3U\n#EXT-X-VERSION",  # a playlist would make FFmpeg open other URLs
        b"ffconcat version 1.0\nfile",  # a concat script would make FFmpeg open other files
        b"\xff\xd8\xff\xe0\x00\x10JFIF",
        b"",
    ],
)
def test_looks_like_video_rejects_scripts_and_images(head):
    assert not looks_like_video(head)


# ---- size and decoding -------------------------------------------------------------------------------------------


def test_fit_within_leaves_small_frames_alone():
    frame = visible_frame(160, 120)
    assert fit_within(frame, 640) is frame


def test_fit_within_shrinks_keeping_the_shape():
    out = fit_within(visible_frame(400, 200), 100)
    assert out.shape[:2] == (50, 100)


def test_fit_within_even_rounds_down_to_even_sides():
    out = fit_within(visible_frame(333, 111), 111, even=True)
    assert out.shape[:2] == (36, 110)
    assert fit_within(visible_frame(101, 51), 1000, even=True).shape[:2] == (50, 100)


def test_fit_within_never_returns_an_empty_frame():
    assert fit_within(visible_frame(2000, 4), 64).shape[:2] == (2, 64)


@pytest.mark.parametrize("encode", [jpeg, png])
def test_decode_image_reads_jpeg_and_png(encode):
    frame = decode_image(encode(visible_frame(80, 60)))
    assert frame.shape == (60, 80, 3)
    assert frame.dtype == np.uint8


def test_decode_image_scales_large_pictures_down():
    assert decode_image(jpeg(visible_frame(400, 200)), max_side=100).shape[:2] == (50, 100)


def test_decode_image_refuses_non_images():
    with pytest.raises(InvalidMedia, match="not a supported image"):
        decode_image(b"#EXTM3U\nhttp://example.com/a.ts")


def test_decode_image_refuses_a_broken_image():
    with pytest.raises(InvalidMedia, match="could not be decoded"):
        decode_image(b"\xff\xd8\xff" + b"\x00" * 64)


# ---- thermal or visible ------------------------------------------------------------------------------------------


def test_is_gray():
    assert is_gray(gray_frame())
    assert not is_gray(thermal_frame())
    assert not is_gray(visible_frame())


def test_guess_modality():
    assert guess_modality(gray_frame()) == "ir"
    assert guess_modality(thermal_frame()) == "ir"
    assert guess_modality(visible_frame()) == "rgb"


def test_recolour_turns_grayscale_into_the_thermal_palette():
    out = recolour(gray_frame())
    assert out.shape == gray_frame().shape
    assert not is_gray(out)
    cold, hot = out[0, 0].astype(int), out[0, -1].astype(int)
    assert cold.sum() < 30, "cold stays dark"
    assert hot[2] > 200 and hot[1] > 200, "hot becomes bright yellow (BGR: red and green high)"


# ---- drawing -----------------------------------------------------------------------------------------------------


def test_color_for_is_stable_and_from_the_palette():
    assert color_for("Single Hotspot") == color_for("Single Hotspot")
    assert color_for("Single Hotspot") in PALETTE


def test_draw_boxes_draws_on_a_copy():
    frame = np.zeros((120, 160, 3), np.uint8)
    out = draw_boxes(frame, [((20.0, 40.0, 80.0, 100.0), "Single Hotspot", "Single Hotspot 0.90")])
    assert not frame.any(), "the input frame must stay untouched"
    assert tuple(int(v) for v in out[100, 50]) == color_for("Single Hotspot"), "the bottom edge of the box"
    assert out[20:40, 20:80].any(), "the caption sits above the box"
    assert not out[60:90, 30:70].any(), "the inside of the box stays clear"


def test_draw_boxes_without_caption_draws_only_the_box():
    out = draw_boxes(np.zeros((120, 160, 3), np.uint8), [((20.0, 40.0, 80.0, 100.0), "x", "")])
    assert out[40, 50].any()
    assert not out[:38].any()


def test_encode_jpeg_round_trips():
    data = encode_jpeg(visible_frame(64, 48), 90)
    assert data[:3] == b"\xff\xd8\xff"
    assert decode_image(data).shape == (48, 64, 3)
