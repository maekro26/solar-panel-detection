"""File-type checks by content. Uploads are never trusted by name: FFmpeg and OpenCV pick their reader from the bytes,
so a playlist or concat script renamed .mp4 must be turned away before it reaches them."""

IMAGE_TYPES = ("jpeg", "png", "bmp", "tiff", "webp")
SNIFF_BYTES = 16


def sniff_image(head: bytes) -> str | None:
    """The image type the first bytes announce, or None."""
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:2] == b"BM":
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def looks_like_video(head: bytes) -> bool:
    """True for the container formats accepted as uploads: MP4/MOV, Matroska/WebM, AVI, MPEG."""
    return (
        head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")  # mp4 / mov
        or head[:4] == b"\x1a\x45\xdf\xa3"  # mkv / webm
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
        or head[:4] in (b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3")  # mpeg
    )
