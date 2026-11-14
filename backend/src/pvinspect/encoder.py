"""Writes annotated frames as an H.264 MP4 that plays in a browser, by piping raw frames into ffmpeg."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .errors import EncoderError


class Encoder(Protocol):
    def write(self, bgr: np.ndarray) -> None: ...

    def close(self) -> None: ...


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


class FfmpegEncoder:
    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float,
        *,
        binary: str | None = None,
        popen: Callable[..., Any] = subprocess.Popen,
    ):
        binary = binary or ffmpeg_path()
        if binary is None:
            raise EncoderError("ffmpeg is not installed, so no annotated video was written")
        self._size = (width, height)
        # A fixed argument list, no shell; the only values that vary are numbers and a path this service chose.
        self._proc = popen(  # noqa: S603
            [
                binary, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # fmt: skip
        self._closed = False

    def write(self, bgr: np.ndarray) -> None:
        if (bgr.shape[1], bgr.shape[0]) != self._size:
            raise EncoderError(f"frame is {bgr.shape[1]}x{bgr.shape[0]}, the video is {self._size[0]}x{self._size[1]}")
        try:
            self._proc.stdin.write(np.ascontiguousarray(bgr).tobytes())
        except OSError as exc:  # ffmpeg exited early
            raise EncoderError("ffmpeg stopped while the annotated video was being written") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _, err = self._proc.communicate(timeout=120)
        except subprocess.TimeoutExpired as exc:
            self._proc.kill()
            raise EncoderError("ffmpeg did not finish writing the annotated video") from exc
        if self._proc.returncode:
            detail = (err or b"").decode(errors="replace").strip().splitlines()
            raise EncoderError(f"ffmpeg failed: {detail[-1] if detail else f'exit code {self._proc.returncode}'}")
