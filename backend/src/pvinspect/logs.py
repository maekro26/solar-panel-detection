"""Keeps API keys out of the access log.

A browser cannot set a header on an <img> or a WebSocket, so those carry the key as ?api_key=...; uvicorn's access log
prints the whole request line."""

import logging
import re

_KEY = re.compile(r"(api_key=)[^&\s\"']+")


def redact(text: str) -> str:
    return _KEY.sub(r"\1***", text)


class RedactApiKey(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(arg) if isinstance(arg, str) else arg for arg in record.args)
        return True


def install() -> None:
    """Idempotent: the app factory may run more than once in a process."""
    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        if not any(isinstance(f, RedactApiKey) for f in logger.filters):
            logger.addFilter(RedactApiKey())
