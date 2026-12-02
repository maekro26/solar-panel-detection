"""The application factory:  uvicorn pvinspect.api:create_app --factory"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__, logs
from ..config import MIB, Settings
from ..detection import DetectorRegistry
from ..errors import PVError
from ..jobs import JobManager
from ..streams import StreamManager
from . import routes, ws
from .deps import Services
from .limits import BodyLimitMiddleware


def create_app(
    settings: Settings | None = None,
    *,
    registry: DetectorRegistry | None = None,
    jobs: JobManager | None = None,
    streams: StreamManager | None = None,
) -> FastAPI:
    logs.install()
    settings = settings or Settings()
    registry = registry or DetectorRegistry(settings.weights_dir, settings.device)
    services = Services(
        settings=settings,
        registry=registry,
        jobs=jobs or JobManager(registry, settings),
        streams=streams or StreamManager(registry, settings),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await services.streams.shutdown()
        await services.jobs.shutdown()

    app = FastAPI(title="PV inspection", version=__version__, lifespan=lifespan)
    app.state.services = services

    def body_limit(path: str) -> int:
        # The upload limits, plus room for the multipart framing; everything else is small JSON.
        if path == "/api/v1/images":
            return settings.max_image_bytes + MIB
        if path == "/api/v1/pairs":
            return 2 * settings.max_image_bytes + MIB
        if path in ("/api/v1/videos", "/api/v1/streams/file"):
            return settings.max_video_bytes + MIB
        return MIB

    app.add_middleware(BodyLimitMiddleware, limit_for=body_limit)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
        )

    @app.exception_handler(PVError)
    async def pv_error(_: Request, exc: PVError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.get("/healthz", tags=["health"])
    def healthz() -> dict[str, object]:
        """Liveness. `detectors_ready` is 0 when the weights directory is empty or not mounted."""
        return {
            "status": "ok",
            "version": __version__,
            "detectors_ready": sum(d.ready for d in registry.describe()),
        }

    app.include_router(routes.router)
    app.include_router(ws.router)
    return app
