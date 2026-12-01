"""Runtime settings, read from PV_* environment variables."""

import tempfile
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

MIB = 1 << 20

CsvList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PV_", extra="ignore")

    # models
    weights_dir: Path = Path("weights")
    device: str = "auto"  # auto, cpu, cuda, cuda:0, mps

    # access
    api_key: str | None = None  # when set, every /api and /ws call must carry it
    cors_origins: CsvList = []

    # uploads
    work_dir: Path = Path(tempfile.gettempdir()) / "pv-inspect"
    max_image_bytes: int = Field(25 * MIB, gt=0)
    max_video_bytes: int = Field(512 * MIB, gt=0)
    max_frame_bytes: int = Field(8 * MIB, gt=0)  # one pushed frame on the ingest WebSocket
    max_image_side: int = Field(1920, ge=64)
    max_video_side: int = Field(1280, ge=64)
    max_video_seconds: float = Field(120.0, gt=0)
    max_jobs: int = Field(8, ge=1)

    # live streams
    max_streams: int = Field(8, ge=1)
    stream_schemes: CsvList = ["rtsp", "rtsps", "rtmp", "rtmps", "http", "https", "srt"]
    stream_allowed_hosts: CsvList = []  # empty: any host that passes the address checks
    stream_allow_private: bool = True  # drones, cameras and the bundled MediaMTX sit on private networks
    stream_max_fps: float = Field(10.0, gt=0)
    video_max_fps: float = Field(25.0, gt=0)  # detected frames per second of a video played live
    max_play_seconds: float = Field(1800.0, gt=0)  # a video played live is ended after this long
    stream_open_timeout_s: float = Field(10.0, gt=0)
    stream_read_timeout_s: float = Field(10.0, gt=0)
    stream_max_retries: int = Field(5, ge=0)
    stream_retry_delay_s: float = Field(2.0, ge=0)
    jpeg_quality: int = Field(80, ge=10, le=100)

    @field_validator("cors_origins", "stream_schemes", "stream_allowed_hosts", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """PV_STREAM_SCHEMES=rtsp,rtmp rather than a JSON list."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("stream_schemes", "stream_allowed_hosts")
    @classmethod
    def _lower(cls, value: list[str]) -> list[str]:
        return [item.lower() for item in value]

    @field_validator("api_key")
    @classmethod
    def _blank_is_unset(cls, value: str | None) -> str | None:
        return value or None
