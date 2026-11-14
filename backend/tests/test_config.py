import pytest
from pydantic import ValidationError

from pvinspect.config import MIB, Settings


def test_defaults_are_usable():
    s = Settings()
    assert s.api_key is None
    assert s.device == "auto"
    assert s.max_image_bytes == 25 * MIB
    assert "rtsp" in s.stream_schemes and "file" not in s.stream_schemes
    assert s.stream_allowed_hosts == []


def test_lists_are_read_as_comma_separated_and_lowercased(monkeypatch):
    monkeypatch.setenv("PV_STREAM_SCHEMES", "RTSP, rtmp ,")
    monkeypatch.setenv("PV_STREAM_ALLOWED_HOSTS", "MediaMTX,10.0.0.5")
    monkeypatch.setenv("PV_CORS_ORIGINS", "http://localhost:5173")
    s = Settings()
    assert s.stream_schemes == ["rtsp", "rtmp"]
    assert s.stream_allowed_hosts == ["mediamtx", "10.0.0.5"]
    assert s.cors_origins == ["http://localhost:5173"]


def test_lists_can_be_passed_directly():
    assert Settings(stream_schemes=["SRT"]).stream_schemes == ["srt"]


def test_an_empty_api_key_means_no_key(monkeypatch):
    monkeypatch.setenv("PV_API_KEY", "")
    assert Settings().api_key is None
    monkeypatch.setenv("PV_API_KEY", "s3cret")
    assert Settings().api_key == "s3cret"


def test_paths_and_numbers_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PV_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("PV_MAX_STREAMS", "3")
    s = Settings()
    assert s.weights_dir == tmp_path
    assert s.max_streams == 3


@pytest.mark.parametrize("field", ["max_streams", "max_jobs", "max_image_bytes", "stream_max_fps"])
def test_limits_must_be_positive(field):
    with pytest.raises(ValidationError):
        Settings(**{field: 0})
