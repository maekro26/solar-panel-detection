import os
import subprocess
import types

import cv2
import numpy as np
import pytest

from pvinspect.config import Settings
from pvinspect.encoder import FfmpegEncoder, ffmpeg_path
from pvinspect.errors import EncoderError, InvalidSource, SourceError
from pvinspect.sources import (
    FILE_PROTOCOLS,
    NETWORK_PROTOCOLS,
    OpenCVSource,
    redact_url,
    resolve_host,
    validate_stream_url,
)

from .conftest import thermal_frame, visible_frame, write_video

PUBLIC = "203.0.113.7"
needs_ffmpeg = pytest.mark.skipif(ffmpeg_path() is None, reason="ffmpeg is not installed")


def resolves_to(*addresses):
    return lambda host: list(addresses)


# ---- which URLs may be opened ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "rtsp://drone.example/live",
        "rtmp://relay.example:1935/app/key",
        "srt://relay.example:8890?streamid=read:drone1",
        "https://cam.example/stream.m3u8",
        "RTSP://user:pass@drone.example:8554/live",
    ],
)
def test_stream_urls_on_public_hosts_are_accepted(url):
    assert validate_stream_url(f"  {url} ", Settings(), resolver=resolves_to(PUBLIC)) == url


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "/etc/passwd",
        "concat:a.ts|b.ts",
        "ftp://host/video.mp4",
        "pipe:0",
        "data:text/plain,hi",
        "",
    ],
)
def test_other_schemes_are_refused(url):
    with pytest.raises(InvalidSource, match="is not allowed"):
        validate_stream_url(url, Settings(), resolver=resolves_to(PUBLIC))


@pytest.mark.parametrize("url", ["rtsp:///live", "rtsp://:8554/live"])
def test_a_url_needs_a_host(url):
    with pytest.raises(InvalidSource, match="no host"):
        validate_stream_url(url, Settings(), resolver=resolves_to(PUBLIC))


@pytest.mark.parametrize("url", ["rtsp://host:notaport/live", "rtsp://[::1/live"])
def test_malformed_urls_are_refused(url):
    with pytest.raises(InvalidSource, match="malformed"):
        validate_stream_url(url, Settings(), resolver=resolves_to(PUBLIC))


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://[fe80::1]/x",
        "http://[::ffff:169.254.169.254]/x",  # the same address, written as IPv6
        "rtsp://0.0.0.0/live",
        "rtsp://239.1.1.1/live",
    ],
)
def test_link_local_and_other_special_addresses_are_refused(url):
    with pytest.raises(InvalidSource, match="does not open"):
        validate_stream_url(url, Settings())


def test_a_name_that_resolves_to_a_link_local_address_is_refused():
    with pytest.raises(InvalidSource, match="does not open"):
        validate_stream_url("http://innocent.example/x", Settings(), resolver=resolves_to(PUBLIC, "169.254.169.254"))


def test_a_name_that_does_not_resolve_is_refused():
    def failing(host):
        raise OSError("no such host")

    for resolver in (failing, resolves_to()):
        with pytest.raises(InvalidSource, match="cannot be resolved"):
            validate_stream_url("rtsp://nowhere.example/live", Settings(), resolver=resolver)


@pytest.mark.parametrize("address", ["192.168.1.20", "10.0.0.5", "127.0.0.1"])
def test_private_hosts_are_allowed_by_default_and_can_be_switched_off(address):
    url = f"rtsp://{address}:8554/live"
    assert validate_stream_url(url, Settings()) == url
    with pytest.raises(InvalidSource, match="private"):
        validate_stream_url(url, Settings(stream_allow_private=False))
    with pytest.raises(InvalidSource, match="private"):
        validate_stream_url("rtsp://cam.lan/live", Settings(stream_allow_private=False), resolver=resolves_to(address))


def test_an_allow_list_of_hosts_replaces_the_address_checks():
    settings = Settings(stream_allowed_hosts=["mediamtx"])

    def never(host):
        raise AssertionError("an allow-listed host is not resolved")

    assert validate_stream_url("rtsp://MediaMTX:8554/drone1", settings, resolver=never)
    with pytest.raises(InvalidSource, match="not in the allowed stream hosts"):
        validate_stream_url("rtsp://203.0.113.7/live", settings, resolver=never)


def test_resolve_host_uses_the_system_resolver():
    assert set(resolve_host("localhost")) & {"127.0.0.1", "::1"}


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("rtsp://admin:hunter2@10.0.0.5:8554/live?token=abc", "rtsp://***@10.0.0.5:8554/live"),
        ("rtmp://relay.example/app/key", "rtmp://relay.example/app/key"),
        ("http://[2001:db8::1]:8080/x.m3u8?sig=1", "http://[2001:db8::1]:8080/x.m3u8"),
    ],
)
def test_redact_url_hides_credentials_and_query(url, shown):
    assert redact_url(url) == shown


# ---- reading with OpenCV -----------------------------------------------------------------------------------------


def test_a_video_file_is_read_frame_by_frame(tmp_path):
    path = write_video(tmp_path / "clip.avi", [thermal_frame()] * 6, fps=12.0)
    source = OpenCVSource.open_file(path)
    assert source.fps == pytest.approx(12.0)
    assert source.frame_count == 6
    frames = [source.read() for _ in range(6)]
    assert all(f is not None and f.shape == (120, 160, 3) for f in frames)
    assert source.read() is None
    source.release()


def test_a_file_that_is_not_a_video_cannot_be_opened(tmp_path):
    bogus = tmp_path / "bogus.avi"
    bogus.write_text("not a video")
    with pytest.raises(SourceError, match="could not be opened"):
        OpenCVSource.open_file(bogus)
    with pytest.raises(SourceError):
        OpenCVSource.open_file(tmp_path / "missing.mp4")


class _FakeCapture:
    """Stands in for cv2.VideoCapture and records how it was opened."""

    def __init__(self, target, api, params, *, opened=True, fps=30.0, count=0.0):
        self.target, self.api, self.params = target, api, params
        self.options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        self._opened, self._fps, self._count, self.released = opened, fps, count, False

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self._opened

    def get(self, prop):
        return self._fps if prop == cv2.CAP_PROP_FPS else self._count

    def read(self):
        return False, None

    def release(self):
        self.released = True


@pytest.mark.parametrize("before", [None, "rtsp_transport;udp"])
def test_ffmpeg_is_restricted_while_opening_and_the_environment_is_put_back(monkeypatch, before):
    name = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    monkeypatch.delenv(name, raising=False)
    if before is not None:
        monkeypatch.setenv(name, before)
    captures = []
    source = OpenCVSource(
        "x", protocols=FILE_PROTOCOLS, capture_factory=lambda *a: captures.append(_FakeCapture(*a)) or captures[-1]
    )
    assert captures[0].options == f"protocol_whitelist;{FILE_PROTOCOLS}|rtsp_transport;tcp"
    assert captures[0].api == cv2.CAP_FFMPEG
    assert os.environ.get(name) == before
    assert source.read() is None


def test_the_environment_is_put_back_even_when_opening_raises(monkeypatch):
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)

    def explode(*args):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        OpenCVSource("x", protocols=FILE_PROTOCOLS, capture_factory=explode)
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ


def test_a_capture_that_did_not_open_is_released():
    captures = []
    with pytest.raises(SourceError):
        OpenCVSource(
            "x",
            protocols=FILE_PROTOCOLS,
            capture_factory=lambda *a: captures.append(_FakeCapture(*a, opened=False)) or captures[-1],
        )
    assert captures[0].released


@pytest.mark.parametrize(
    ("fps", "count", "expected"),
    [
        (30.0, 300.0, (30.0, 300)),
        (0.0, 0.0, (25.0, 0)),
        (float("nan"), float("nan"), (25.0, 0)),
        (90000.0, -9.223372036854776e18, (25.0, 0)),  # what live RTSP streams often report
    ],
)
def test_implausible_frame_rates_and_counts_fall_back(fps, count, expected):
    source = OpenCVSource(
        "x", protocols=FILE_PROTOCOLS, capture_factory=lambda *a: _FakeCapture(*a, fps=fps, count=count)
    )
    assert (source.fps, source.frame_count) == expected


def test_network_sources_get_the_network_protocols_and_the_timeouts(monkeypatch):
    captures = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: captures.append(_FakeCapture(*a)) or captures[-1])
    settings = Settings(stream_open_timeout_s=3, stream_read_timeout_s=4.5)
    source = OpenCVSource.open_url("rtsp://drone.example/live", settings)
    capture = captures[0]
    assert capture.target == "rtsp://drone.example/live"
    assert capture.options == f"protocol_whitelist;{NETWORK_PROTOCOLS}|rtsp_transport;tcp"
    assert "file" not in NETWORK_PROTOCOLS.split(","), "a playlist fetched over HTTP must not reach local files"
    assert capture.params == [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4500]
    source.release()
    assert capture.released


# ---- writing the annotated video ---------------------------------------------------------------------------------


@needs_ffmpeg
def test_ffmpeg_encoder_writes_an_mp4_a_browser_can_play(tmp_path):
    out = tmp_path / "out.mp4"
    encoder = FfmpegEncoder(out, 160, 120, 10.0)
    for _ in range(8):
        encoder.write(visible_frame())
    encoder.close()
    encoder.close()  # closing twice is harmless
    assert out.read_bytes()[4:8] == b"ftyp"
    source = OpenCVSource.open_file(out)
    frame = source.read()
    source.release()
    assert frame is not None and frame.shape == (120, 160, 3)
    assert source.frame_count == 8


@needs_ffmpeg
def test_ffmpeg_failure_is_reported_with_its_message(tmp_path):
    encoder = FfmpegEncoder(tmp_path / "no-such-dir" / "out.mp4", 160, 120, 10.0)
    with pytest.raises(EncoderError, match="ffmpeg"):
        for _ in range(200):  # ffmpeg exits at once; sooner or later the pipe breaks or close() sees the exit code
            encoder.write(visible_frame())
        encoder.close()


def test_no_ffmpeg_means_no_encoder(monkeypatch, tmp_path):
    monkeypatch.setattr("pvinspect.encoder.ffmpeg_path", lambda: None)
    with pytest.raises(EncoderError, match="not installed"):
        FfmpegEncoder(tmp_path / "out.mp4", 160, 120, 10.0)


class _FakeProcess:
    def __init__(self, *, returncode=0, stderr=b"", write_error=None, hang=False):
        self.returncode, self._stderr, self._hang, self.killed = returncode, stderr, hang, False
        self.written = []

        def write(data):
            if write_error:
                raise write_error
            self.written.append(data)

        self.stdin = types.SimpleNamespace(write=write)

    def communicate(self, timeout=None):
        if self._hang:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return b"", self._stderr

    def kill(self):
        self.killed = True


def _encoder(tmp_path, process):
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return process

    return FfmpegEncoder(tmp_path / "out.mp4", 160, 120, 29.97, binary="/opt/ffmpeg", popen=popen), commands


def test_encoder_command_and_frame_bytes(tmp_path):
    process = _FakeProcess()
    encoder, commands = _encoder(tmp_path, process)
    frame = thermal_frame()
    encoder.write(frame)
    encoder.close()
    command = commands[0]
    assert command[0] == "/opt/ffmpeg"
    assert command[command.index("-s") + 1] == "160x120"
    assert command[command.index("-r") + 1] == "29.970"
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[-1] == str(tmp_path / "out.mp4")
    assert process.written == [frame.tobytes()]


def test_encoder_refuses_a_frame_of_another_size(tmp_path):
    encoder, _ = _encoder(tmp_path, _FakeProcess())
    with pytest.raises(EncoderError, match="frame is 64x48, the video is 160x120"):
        encoder.write(np.zeros((48, 64, 3), np.uint8))


def test_encoder_reports_a_broken_pipe(tmp_path):
    encoder, _ = _encoder(tmp_path, _FakeProcess(write_error=BrokenPipeError()))
    with pytest.raises(EncoderError, match="stopped"):
        encoder.write(thermal_frame())


@pytest.mark.parametrize(
    ("stderr", "message"),
    [(b"first line\nUnknown encoder 'libx264'\n", "Unknown encoder 'libx264'"), (b"", "exit code 1")],
)
def test_encoder_reports_a_failed_exit(tmp_path, stderr, message):
    encoder, _ = _encoder(tmp_path, _FakeProcess(returncode=1, stderr=stderr))
    with pytest.raises(EncoderError, match=message):
        encoder.close()


def test_encoder_kills_an_ffmpeg_that_hangs(tmp_path):
    process = _FakeProcess(hang=True)
    encoder, _ = _encoder(tmp_path, process)
    with pytest.raises(EncoderError, match="did not finish"):
        encoder.close()
    assert process.killed
