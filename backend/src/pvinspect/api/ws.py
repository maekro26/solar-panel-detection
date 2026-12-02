"""WebSocket routes.

/ws/streams/{id}          detections of every processed frame, as JSON events (watch a stream)
/ws/streams/{id}/ingest   push frames into a push stream: one binary message per JPEG/PNG frame, one JSON answer each

Application close codes: 4404 no such stream, 4409 the stream cannot take this connection."""

import contextlib
from collections.abc import Awaitable, Callable

import anyio
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from ..errors import NotFound, PVError
from ..streams import StreamSession
from .deps import Services, Svc, require_api_key

router = APIRouter(dependencies=[Depends(require_api_key)])

WS_NOT_FOUND = 4404
WS_CONFLICT = 4409


async def _session_or_close(ws: WebSocket, services: Services, stream_id: str) -> StreamSession | None:
    await ws.accept()  # accept first: a close before the handshake reaches a browser as a bare failure, without a code
    try:
        return services.streams.get(stream_id)
    except NotFound as exc:
        await ws.close(WS_NOT_FOUND, str(exc))
        return None


async def _until_closed(ws: WebSocket, sending: Callable[[], Awaitable[None]]) -> None:
    """Run `sending` until it finishes or the client goes away, whichever is first. Without the second half a viewer
    that left a silent stream would stay subscribed until the next frame."""
    async with anyio.create_task_group() as group:

        async def watch() -> None:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
            group.cancel_scope.cancel()

        async def send() -> None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):  # the client left while we were sending
                await sending()
            group.cancel_scope.cancel()

        group.start_soon(watch)
        group.start_soon(send)


@router.websocket("/ws/streams/{stream_id}")
async def stream_events(ws: WebSocket, services: Svc, stream_id: str) -> None:
    session = await _session_or_close(ws, services, stream_id)
    if session is None:
        return

    async def forward() -> None:
        frames = session.broadcaster.subscribe()  # before the greeting: whoever has read "hello" misses no frame
        try:
            await ws.send_json({"type": "hello", "stream": session.info().model_dump(mode="json")})
            async for frame in frames:
                await ws.send_json(frame.event())
            summary = session.summary.model_dump(mode="json") if session.summary else None
            await ws.send_json({"type": "end", "state": session.state, "error": session.last_error, "summary": summary})
            await ws.close()
        finally:
            frames.close()

    await _until_closed(ws, forward)


@router.websocket("/ws/streams/{stream_id}/ingest")
async def stream_ingest(ws: WebSocket, services: Svc, stream_id: str) -> None:
    session = await _session_or_close(ws, services, stream_id)
    if session is None:
        return
    if session.kind != "push" or session.finished or session.pushing:
        reason = "another client is already sending" if session.pushing else "this stream does not take pushed frames"
        await ws.close(WS_CONFLICT, reason)
        return
    limit = services.settings.max_frame_bytes
    session.attach()
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data is None:
                await ws.send_json({"type": "error", "detail": "send each frame as one binary message (JPEG or PNG)"})
            elif len(data) > limit:
                await ws.send_json({"type": "error", "detail": f"frame larger than {limit >> 20} MiB"})
            else:
                try:
                    frame = await session.submit(data)
                except PVError as exc:
                    await ws.send_json({"type": "error", "detail": str(exc)})
                    if session.finished:
                        await ws.close(WS_CONFLICT, "the stream was stopped")
                        break
                else:
                    await ws.send_json(frame.event())
    except (WebSocketDisconnect, RuntimeError):
        pass  # the client went away mid-answer
    finally:
        with contextlib.suppress(Exception):
            session.detach()
