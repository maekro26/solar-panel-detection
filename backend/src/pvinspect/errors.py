"""Errors the service raises on purpose. `status` is the HTTP status the API answers with."""


class PVError(Exception):
    status = 400


class InvalidMedia(PVError):
    """The upload is not an image or video this service reads."""

    status = 415


class PayloadTooLarge(PVError):
    status = 413


class UnknownDetector(PVError):
    status = 404


class UnsupportedModality(PVError):
    """The detector has no model for this kind of input (thermal or visible)."""

    status = 422


class PairMismatch(PVError):
    """The two images cannot be used as a thermal + visible pair of one scene."""

    status = 422


class WeightsMissing(PVError):
    """The detector exists but its weights file is not in the weights directory."""

    status = 503


class InvalidSource(PVError):
    """A stream URL that this service refuses to open."""

    status = 422


class SourceError(PVError):
    """A stream or file that could not be opened or read."""

    status = 502


class NotFound(PVError):
    status = 404


class CapacityExceeded(PVError):
    status = 429


class EncoderError(PVError):
    """The annotated video could not be written."""

    status = 500
