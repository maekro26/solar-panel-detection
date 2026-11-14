import logging

from pvinspect import logs
from pvinspect.api import create_app


def test_keys_in_urls_are_masked():
    assert (
        logs.redact("GET /api/v1/streams/s1/mjpeg?api_key=s3cret HTTP/1.1")
        == "GET /api/v1/streams/s1/mjpeg?api_key=*** HTTP/1.1"
    )
    assert logs.redact("/ws/streams/s1?x=1&api_key=a%20b&y=2") == "/ws/streams/s1?x=1&api_key=***&y=2"
    assert logs.redact("/healthz") == "/healthz"


def test_the_access_log_never_shows_a_key(settings, registry, caplog):
    create_app(settings, registry=registry)
    create_app(settings, registry=registry)  # a second app must not stack a second filter
    access = logging.getLogger("uvicorn.access")
    assert sum(isinstance(f, logs.RedactApiKey) for f in access.filters) == 1
    with caplog.at_level(logging.INFO, logger="uvicorn.access"):
        access.info(
            '%s - "%s %s HTTP/%s" %d', "10.0.0.9:5123", "GET", "/api/v1/streams/s1/mjpeg?api_key=s3cret", "1.1", 200
        )
        access.info("WebSocket /ws/streams/s1?api_key=s3cret [accepted]")
    assert "s3cret" not in caplog.text
    assert caplog.text.count("api_key=***") == 2
    assert '"GET /api/v1/streams/s1/mjpeg?api_key=*** HTTP/1.1" 200' in caplog.text
