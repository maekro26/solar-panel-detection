"""REST routes: detectors, single images, uploaded videos, live streams."""

import json
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..detection import Detection, DetectorInfo
from ..errors import InvalidMedia, NotFound, PairMismatch, PayloadTooLarge
from ..imaging import Modality, decode_image, encode_jpeg
from ..jobs import JobInfo, JobState, VideoOptions
from ..media import SNIFF_BYTES, looks_like_video
from ..pipeline import (
    AlignmentState,
    FramePipeline,
    PairOptions,
    PipelineOptions,
    process_pair,
    process_visible_only,
)
from ..streams import FileOptions, StreamInfo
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
    data = await _read_image(services, file, "the image")
    return await run_in_threadpool(_detect_image, services, data, opts, render)


async def _read_image(services: Services, file: UploadFile, what: str) -> bytes:
    limit = services.settings.max_image_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"{what} is larger than {limit >> 20} MiB")
    return data


# ---- image pairs -------------------------------------------------------------------------------------------------


class PairAlignment(BaseModel):
    state: AlignmentState
    score: float | None  # how well the edges of the two agree, 0..1
    margin: float | None  # lead over the next best placement; small: uncertain
    ir_size: tuple[int, int]  # width, height of the uploaded thermal image
    matrix: list[list[float]]  # 2x3: pixel of the uploaded thermal image -> pixel of the frame the boxes refer to
    searched: tuple[int, int, int, int]  # x1, y1, x2, y2 in that frame: the part both images show


class PairImageResult(BaseModel):
    mode: Literal["pair", "visible_only"]  # visible_only: there was no thermal image
    width: int  # of the frame the boxes refer to: the visible image, scaled down first if it is large
    height: int
    recoloured: bool  # the thermal image was grayscale
    detector: str  # the one that ran: without a thermal image not the one asked for
    detections: list[Detection]
    counts: dict[str, int]
    not_checked: list[str]  # classes nothing can be said about, found or not
    warnings: list[str]
    alignment: PairAlignment | None


def _detect_visible_only(
    services: Services, rgb: bytes, options: PairOptions, render: Modality | None
) -> Response | PairImageResult:
    if render == "ir":
        raise PairMismatch("there is no thermal image to draw on")
    side = services.settings.max_image_side
    result = process_visible_only(services.registry, decode_image(rgb), options, max_side=side)
    if render:
        return Response(encode_jpeg(result.annotated(), 90), media_type="image/jpeg")
    return PairImageResult(
        mode="visible_only",
        width=result.rgb.shape[1],
        height=result.rgb.shape[0],
        recoloured=False,
        detector=result.detector,
        detections=result.detections,
        counts=dict(Counter(d.cls for d in result.detections).most_common()),
        not_checked=result.not_checked,
        warnings=result.warnings,
        alignment=None,
    )


def _detect_pair(
    services: Services, ir: bytes, rgb: bytes, options: PairOptions, render: Modality | None
) -> Response | PairImageResult:
    side = services.settings.max_image_side
    result = process_pair(services.registry, decode_image(ir), decode_image(rgb), options, max_side=side)
    if render:
        return Response(encode_jpeg(result.annotated(render), 90), media_type="image/jpeg")
    return PairImageResult(
        mode="pair",
        width=result.rgb.shape[1],
        height=result.rgb.shape[0],
        recoloured=result.recoloured,
        detector=options.detector,
        detections=result.detections,
        counts=dict(Counter(d.cls for d in result.detections).most_common()),
        not_checked=[],
        warnings=result.warnings,
        alignment=PairAlignment(
            state=result.state,
            score=result.alignment.score if result.alignment else None,
            margin=result.alignment.margin if result.alignment else None,
            ir_size=result.ir_size,
            matrix=[[round(float(v), 6) for v in row] for row in result.matrix],
            searched=result.searched,
        ),
    )


@router.post("/pairs", response_model=PairImageResult, responses={200: {"content": {"image/jpeg": {}}}})
async def detect_pair(
    services: Svc,
    rgb: Annotated[UploadFile, File(description="The visible image")],
    ir: Annotated[UploadFile | None, File(description="The thermal image of the same scene")] = None,
    options: OptionsJson = "{}",
    render: Annotated[
        Modality | None,
        Query(description="Answer with the boxes drawn on this one (JPEG; the thermal one aligned), not JSON"),
    ] = None,
) -> Response | PairImageResult:
    """The thermal image is laid onto the visible one first (`"align": "off"` for a pair that is already registered).
    Boxes are in pixels of the visible image. Without a thermal image only faults that show in visible light are looked
    for, and `not_checked` lists the others."""
    opts = _parse(PairOptions, options)
    rgb_data = await _read_image(services, rgb, "the visible image")
    if ir is None:
        return await run_in_threadpool(_detect_visible_only, services, rgb_data, opts, render)
    ir_data = await _read_image(services, ir, "the thermal image")
    return await run_in_threadpool(_detect_pair, services, ir_data, rgb_data, opts, render)


# ---- videos ------------------------------------------------------------------------------------------------------


def _save(src: BinaryIO, dst: Path, limit: int) -> None:
    written = 0
    with open(dst, "wb") as out:
        while chunk := src.read(1 << 20):
            written += len(chunk)
            if written > limit:
                raise PayloadTooLarge(f"the video is larger than {limit >> 20} MiB")
            out.write(chunk)


async def _check_video(services: Services, file: UploadFile) -> int:
    """The size limit, if this is a video within it."""
    limit = services.settings.max_video_bytes
    if file.size is not None and file.size > limit:
        raise PayloadTooLarge(f"the video is larger than {limit >> 20} MiB")
    if not looks_like_video(await file.read(SNIFF_BYTES)):
        raise InvalidMedia("not a supported video (MP4/MOV, MKV/WebM, AVI or MPEG)")
    await file.seek(0)
    return limit


@router.post("/videos", status_code=status.HTTP_202_ACCEPTED)
async def submit_video(services: Svc, file: UploadFile, options: OptionsJson = "{}") -> JobInfo:
    """Queue a video. Poll GET /videos/{id} until `state` is done, then fetch /videos/{id}/annotated."""
    opts = _parse(VideoOptions, options)
    limit = await _check_video(services, file)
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


@router.post("/streams/file", status_code=status.HTTP_201_CREATED)
async def play_video(services: Svc, file: UploadFile, options: OptionsJson = "{}") -> StreamInfo:
    """Play an uploaded video at its own speed, as a live stream: watch it at `/mjpeg` and on its WebSocket. It starts
    when somebody watches, and the WebSocket's last event (or GET on the stream) has the totals."""
    opts = _parse(FileOptions, options)
    limit = await _check_video(services, file)
    session = services.streams.create_file(opts, file.filename)
    try:
        await run_in_threadpool(_save, file.file, session.input_path, limit)
    except BaseException:
        await services.streams.stop(session.id)
        raise
    session.start()
    return session.info()


@router.get("/streams")
def list_streams(services: Svc) -> list[StreamInfo]:
    return [session.info(detail=False) for session in services.streams.list()]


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
