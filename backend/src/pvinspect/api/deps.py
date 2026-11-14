"""What the routes share: the service objects and the API-key check."""

import hmac
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, WebSocketException, status
from starlette.requests import HTTPConnection

from ..config import Settings
from ..detection import DetectorRegistry
from ..jobs import JobManager
from ..streams import StreamManager


@dataclass
class Services:
    settings: Settings
    registry: DetectorRegistry
    jobs: JobManager
    streams: StreamManager


def get_services(conn: HTTPConnection) -> Services:
    services: Services = conn.app.state.services
    return services


Svc = Annotated[Services, Depends(get_services)]


def require_api_key(conn: HTTPConnection, services: Svc) -> None:
    """With PV_API_KEY set, every call must carry it: the X-API-Key header, or ?api_key= where a browser cannot set
    headers (an <img> showing a stream, a WebSocket)."""
    expected = services.settings.api_key
    if expected is None:
        return
    supplied = conn.headers.get("x-api-key") or conn.query_params.get("api_key") or ""
    if hmac.compare_digest(supplied.encode(), expected.encode()):
        return
    if conn.scope["type"] == "websocket":
        raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason="missing or invalid API key")
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key")
