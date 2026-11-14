"""Where frames come from: uploaded video files and network streams (RTSP, RTMP, SRT, HTTP), both read through
OpenCV's FFmpeg backend.

A stream URL comes from an API caller and makes this server open a connection, so it is checked first: only the
configured schemes, never link-local addresses (cloud metadata lives there), and FFmpeg is told which protocols it may
use so a playlist fetched over HTTP cannot point it at local files."""

import ipaddress
import math
import os
import socket
import threading
from collections.abc import Callable, Iterable
from typing import Any, Protocol
from urllib.parse import urlsplit

import cv2
import numpy as np

from .config import Settings
from .errors import InvalidSource, SourceError

FILE_PROTOCOLS = "file,crypto,data"
NETWORK_PROTOCOLS = "rtsp,rtmp,rtmps,rtmpt,rtmpts,rtp,srtp,udp,tcp,tls,http,https,httpproxy,srt,crypto,data"
_CAPTURE_OPTIONS = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
_OPEN_LOCK = threading.Lock()  # the FFmpeg options travel through a process-wide environment variable
DEFAULT_FPS = 25.0

Resolver = Callable[[str], Iterable[str]]


class FrameSource(Protocol):
    fps: float
    frame_count: int  # 0 when unknown (live streams)

    def read(self) -> np.ndarray | None: ...

    def release(self) -> None: ...


def resolve_host(host: str) -> list[str]:
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None)]


def _addresses(host: str, resolver: Resolver) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        found = [ipaddress.ip_address(a.split("%")[0]) for a in resolver(host)]
    except OSError as exc:
        raise InvalidSource(f"host {host!r} cannot be resolved") from exc
    if not found:
        raise InvalidSource(f"host {host!r} cannot be resolved")
    return found


def validate_stream_url(url: str, settings: Settings, *, resolver: Resolver = resolve_host) -> str:
    """The URL, trimmed, if this service may open it; otherwise InvalidSource.

    The address check uses the name's current DNS answer; FFmpeg resolves again when it connects. Where that gap
    matters, set PV_STREAM_ALLOWED_HOSTS so only named hosts are accepted."""
    url = url.strip()
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port  # .port raises on a malformed port
    except ValueError as exc:
        raise InvalidSource("the URL is malformed") from exc
    scheme = parts.scheme.lower()
    if scheme not in settings.stream_schemes:
        raise InvalidSource(
            f"scheme {scheme or '(none)'!r} is not allowed (allowed: {', '.join(settings.stream_schemes)})"
        )
    if not host:
        raise InvalidSource("the URL has no host")
    if settings.stream_allowed_hosts:
        if host.lower() not in settings.stream_allowed_hosts:
            raise InvalidSource(f"host {host!r} is not in the allowed stream hosts")
        return url
    for ip in _addresses(host, resolver):
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise InvalidSource(f"host {host!r} resolves to an address this service does not open ({ip})")
        if not settings.stream_allow_private and (ip.is_private or ip.is_loopback):
            raise InvalidSource(f"host {host!r} is on a private network and private stream hosts are disabled")
    return url


def redact_url(url: str) -> str:
    """The URL without credentials or query string, for API answers and logs."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = f":{parts.port}" if parts.port else ""
    user = "***@" if parts.username or parts.password else ""
    return f"{parts.scheme}://{user}{host}{port}{parts.path}"


class OpenCVSource:
    """Frames from a file or URL through OpenCV's FFmpeg backend."""

    def __init__(
        self,
        target: str,
        *,
        protocols: str,
        open_timeout_s: float = 10.0,
        read_timeout_s: float = 10.0,
        capture_factory: Callable[..., Any] | None = None,
    ):
        factory = capture_factory or cv2.VideoCapture
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            int(open_timeout_s * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            int(read_timeout_s * 1000),
        ]
        with _OPEN_LOCK:
            previous = os.environ.get(_CAPTURE_OPTIONS)
            os.environ[_CAPTURE_OPTIONS] = f"protocol_whitelist;{protocols}|rtsp_transport;tcp"
            try:
                self._cap = factory(target, cv2.CAP_FFMPEG, params)
            finally:
                if previous is None:
                    del os.environ[_CAPTURE_OPTIONS]
                else:
                    os.environ[_CAPTURE_OPTIONS] = previous
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError("the source could not be opened")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if math.isfinite(fps) and 1.0 <= fps <= 240.0 else DEFAULT_FPS
        count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = int(count) if math.isfinite(count) and 0 < count < 1e9 else 0

    @classmethod
    def open_file(cls, path: os.PathLike[str] | str) -> "OpenCVSource":
        return cls(os.fspath(path), protocols=FILE_PROTOCOLS)

    @classmethod
    def open_url(cls, url: str, settings: Settings) -> "OpenCVSource":
        return cls(
            url,
            protocols=NETWORK_PROTOCOLS,
            open_timeout_s=settings.stream_open_timeout_s,
            read_timeout_s=settings.stream_read_timeout_s,
        )

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return frame if ok and frame is not None else None

    def release(self) -> None:
        self._cap.release()
