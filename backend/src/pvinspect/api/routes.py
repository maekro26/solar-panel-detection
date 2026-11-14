"""REST routes: detectors, single images, uploaded videos, live streams."""

import json
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..detection import Detection, DetectorInfo
from ..errors import InvalidMedia, NotFound, PayloadTooLarge
from ..imaging import Modality, decode_image, encode_jpeg
from ..jobs import JobInfo, JobState, VideoOptions
from ..media import SNIFF_BYTES, looks_like_video
from ..pipeline import FramePipeline, PipelineOptions
from ..streams import StreamInfo
from .deps import Services, Svc, require_api_key

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])

OptionsJson = Annotated[
    str, Form(description='Detection options as a JSON object, e.g. {"modality": "ir", "conf": 0.3}', max_length=2000)
]


def _parse[T: BaseModel](model: type[T], raw: str) -> T:
    try:
        return model.model_validate_json(raw or "{}")
    except ValidationError as exc:
        detail = json.loads(exc.json(include_url=False, include_context=False, include_input=False))
        raise HTTPException(422, detail) from exc


# ---- detectors ---------------------------------------------------------------------------------------------------


@router.get("/detectors")
def list_detectors(services: Svc) -> list[DetectorInfo]:
    return services.registry.describe()


# ---- images ------------------------------------------------------------------------------------------------------


class ImageResult(BaseModel):
    width: int  # of the frame the boxes refer to; large uploads are scaled down first
    height: int
    modality: Modality
    recoloured: bool
    detector: str
    detections: list[Detection]
    counts: dict[str, int]


def _detect_image(services: Services, data: bytes, options: PipelineOptions, render: bool) -> Response | ImageResult:
    bgr = decode_image(data, max_side=services.settings.max_image_side)
    result = FramePipeline(services.registry, options).process(bgr)
    if render:
        return Response(encode_jpeg(result.annotated(), 90), media_type="image/jpeg")
    return ImageResult(
        width=bgr.shape[1],
        height=bgr.shape[0],
        modality=result.modality,
        recoloured=result.recoloured,
        detector=options.detector,
        detections=result.detections,
        counts=dict(Counter(d.cls for d in result.detections).most_common()),
    )


@router.post("/images", response_model=ImageResult, responses={200: {"content": {"image/jpeg": {}}}})
async def detect_image(
    services: Svc,
    file: UploadFile,
    options: OptionsJson = "{}",
    render: Annotated[bool, Query(description="Answer with the annotated picture (JPEG) instead of JSON")] = False,
) -> Response | ImageResult:
    opts = _parse(PipelineOptions, options)
    limit = services.settings.max_image_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"the image is larger than {limit >> 20} MiB")
    return await run_in_threadpool(_detect_image, services, data, opts, render)


# ---- videos ------------------------------------------------------------------------------------------------------


def _save(src: BinaryIO, dst: Path, limit: int) -> None:
    written = 0
    with open(dst, "wb") as out:
        while chunk := src.read(1 << 20):
            written += len(chunk)
            if written > limit:
                raise PayloadTooLarge(f"the video is larger than {limit >> 20} MiB")
            out.write(chunk)


@router.post("/videos", status_code=status.HTTP_202_ACCEPTED)
async def submit_video(services: Svc, file: UploadFile, options: OptionsJson = "{}") -> JobInfo:
    """Queue a video. Poll GET /videos/{id} until `state` is done, then fetch /videos/{id}/annotated."""
    opts = _parse(VideoOptions, options)
    limit = services.settings.max_video_bytes
    if file.size is not None and file.size > limit:
        raise PayloadTooLarge(f"the video is larger than {limit >> 20} MiB")
    head = await file.read(SNIFF_BYTES)
    if not looks_like_video(head):
        raise InvalidMedia("not a supported video (MP4/MOV, MKV/WebM, AVI or MPEG)")
    await file.seek(0)
    job = services.jobs.create(file.filename or "video", opts)
    try:
        await run_in_threadpool(_save, file.file, job.input_path, limit)
    except BaseException:
        await services.jobs.delete(job.id)
        raise
    services.jobs.start(job)
    return job.info()


@router.get("/videos")
def list_videos(services: Svc) -> list[JobInfo]:
    return [job.info(detail=False) for job in services.jobs.list()]


@router.get("/videos/{job_id}")
def get_video(services: Svc, job_id: str) -> JobInfo:
    return services.jobs.get(job_id).info()


@router.delete("/videos/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(services: Svc, job_id: str) -> None:
    await services.jobs.delete(job_id)


@router.get("/videos/{job_id}/annotated", response_class=FileResponse)
def annotated_video(services: Svc, job_id: str) -> FileResponse:
    job = services.jobs.get(job_id)
    if job.state != JobState.done or job.result is None or not job.result.annotated:
        raise NotFound("this job has no annotated video (not finished, or ffmpeg was unavailable)")
    return FileResponse(job.annotated_path, media_type="video/mp4", filename=f"annotated-{job.id}.mp4")


# ---- live streams ------------------------------------------------------------------------------------------------


class StreamCreate(BaseModel):
    kind: Literal["pull", "push"]
    url: str | None = Field(None, max_length=2000, description="pull only: rtsp://, rtmp://, srt://, http(s)://")
    name: str | None = Field(None, max_length=80)
    options: PipelineOptions = PipelineOptions()

    @model_validator(mode="after")
    def _url_matches_kind(self) -> "StreamCreate":
        if self.kind == "pull" and not (self.url or "").strip():
            raise ValueError("a pull stream needs a url")
        if self.kind == "push" and self.url:
            raise ValueError("a push stream takes no url: send frames to its ingest WebSocket")
        return self


@router.post("/streams", status_code=status.HTTP_201_CREATED)
async def create_stream(services: Svc, body: StreamCreate) -> StreamInfo:
    if body.kind == "pull":
        assert body.url is not None
        return services.streams.create_pull(body.url, body.options, body.name).info()
    return services.streams.create_push(body.options, body.name).info()


@router.get("/streams")
def list_streams(services: Svc) -> list[StreamInfo]:
    return [session.info() for session in services.streams.list()]


@router.get("/streams/{stream_id}")
def get_stream(services: Svc, stream_id: str) -> StreamInfo:
    return services.streams.get(stream_id).info()


@router.delete("/streams/{stream_id}", status_code=status.HTTP_204_NO_CONTENT)
async def stop_stream(services: Svc, stream_id: str) -> None:
    await services.streams.stop(stream_id)


@router.get("/streams/{stream_id}/mjpeg", response_class=StreamingResponse)
async def stream_mjpeg(services: Svc, stream_id: str) -> StreamingResponse:
    """The annotated stream as MJPEG: usable directly as the src of an <img>."""
    session = services.streams.get(stream_id)

    async def body() -> AsyncIterator[bytes]:
        frames = session.broadcaster.subscribe()
        try:
            async for frame in frames:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(frame.jpeg)
                yield frame.jpeg + b"\r\n"
        finally:
            frames.close()

    return StreamingResponse(
        body(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
