"""The CI guard that keeps images out of public Docker Hub repositories (scripts/dockerhub_private.py)."""

import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dockerhub_private.py"
spec = importlib.util.spec_from_file_location("dockerhub_private", SCRIPT)
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)

LOGIN = (200, {"access_token": "jwt"})


class FakeHub:
    """Answers API calls from a script, in order, and remembers what was asked."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, method, path, *, token=None, body=None):
        self.calls.append((method, path, token, body))
        return self.answers.pop(0)


def test_an_existing_private_repository_passes():
    fake = FakeHub(LOGIN, (200, {"is_private": True}))
    assert hub.ensure_private("acme/pv-inspect", "acme", "pat", call=fake) == "acme/pv-inspect exists and is private"
    assert fake.calls == [
        ("POST", "/v2/auth/token", None, {"identifier": "acme", "secret": "pat"}),
        ("GET", "/v2/namespaces/acme/repositories/pv-inspect", "jwt", None),
    ]


@pytest.mark.parametrize("answer", [{"is_private": False}, {}, {"is_private": "true"}])
def test_a_repository_not_known_to_be_private_fails(answer):
    fake = FakeHub(LOGIN, (200, answer))
    with pytest.raises(hub.HubError, match="is PUBLIC"):
        hub.ensure_private("acme/pv-inspect", "acme", "pat", call=fake)
    assert len(fake.calls) == 2, "nothing is created or changed"


def test_a_missing_repository_is_created_private():
    fake = FakeHub(LOGIN, (404, {}), (201, {"is_private": True}))
    assert "created it as private" in hub.ensure_private("acme/pv-inspect", "acme", "pat", call=fake)
    assert fake.calls[2] == (
        "POST",
        "/v2/namespaces/acme/repositories",
        "jwt",
        {"namespace": "acme", "name": "pv-inspect", "is_private": True},
    )


@pytest.mark.parametrize(
    ("answer", "detail"),
    [
        ((403, {"message": "private repository limit reached"}), "private repository limit reached"),
        ((400, {"detail": "repository already exists"}), "repository already exists"),
        ((201, {"is_private": False}), "no detail given"),  # created, but not private: still a failure
        ((500, {}), "HTTP 500"),
    ],
)
def test_a_repository_that_cannot_be_created_private_fails(answer, detail):
    fake = FakeHub(LOGIN, (404, {}), answer)
    with pytest.raises(hub.HubError, match=detail):
        hub.ensure_private("acme/pv-inspect", "acme", "pat", call=fake)


@pytest.mark.parametrize("answer", [(401, {"detail": "Incorrect authentication credentials"}), (200, {})])
def test_a_failed_login_fails(answer):
    fake = FakeHub(answer)
    with pytest.raises(hub.HubError, match="login failed"):
        hub.ensure_private("acme/pv-inspect", "acme", "wrong", call=fake)
    assert len(fake.calls) == 1


def test_an_unexpected_answer_fails_closed():
    with pytest.raises(hub.HubError, match="could not check acme/pv-inspect \\(HTTP 503\\)"):
        hub.ensure_private("acme/pv-inspect", "acme", "pat", call=FakeHub(LOGIN, (503, {})))


@pytest.mark.parametrize(
    "name", ["", "pv-inspect", "acme/", "/x", "acme/a/b", "Acme/App", "acme/../admin", "acme/x?y=1"]
)
def test_names_that_are_not_namespace_slash_repository_are_refused(name):
    fake = FakeHub()
    with pytest.raises(hub.HubError, match="is not a <namespace>/<repository> name"):
        hub.ensure_private(name, "acme", "pat", call=fake)
    assert fake.calls == []


@pytest.mark.parametrize(("username", "secret"), [("", "pat"), ("acme", "")])
def test_missing_credentials_are_refused_before_any_call(username, secret):
    fake = FakeHub()
    with pytest.raises(hub.HubError, match="must be set"):
        hub.ensure_private("acme/pv-inspect", username, secret, call=fake)
    assert fake.calls == []


# ---- the HTTP layer --------------------------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status, raw):
        self.status, self._raw = status, raw

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_call_sends_json_with_the_bearer_token():
    seen = {}

    def opener(request, timeout):
        seen.update(
            url=request.full_url, method=request.get_method(), data=request.data, headers=dict(request.header_items())
        )
        return FakeResponse(201, b'{"is_private": true}')

    answer = hub.call("POST", "/v2/namespaces/acme/repositories", token="jwt", body={"name": "x"}, opener=opener)
    assert answer == (201, {"is_private": True})
    assert seen["url"] == "https://hub.docker.com/v2/namespaces/acme/repositories"
    assert seen["method"] == "POST"
    assert json.loads(seen["data"]) == {"name": "x"}
    assert seen["headers"]["Authorization"] == "Bearer jwt"


def test_call_without_token_or_body():
    seen = {}

    def opener(request, timeout):
        seen.update(data=request.data, headers=dict(request.header_items()))
        return FakeResponse(200, b"")

    assert hub.call("GET", "/v2/x", opener=opener) == (200, {})
    assert seen["data"] is None
    assert "Authorization" not in seen["headers"]


@pytest.mark.parametrize(
    ("raw", "parsed"), [(b'{"detail": "nope"}', {"detail": "nope"}), (b"<html>", {}), (b"[1]", {})]
)
def test_call_returns_error_statuses_instead_of_raising(raw, parsed):
    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(raw))

    assert hub.call("GET", "/v2/x", opener=opener) == (404, parsed)


# ---- the command line ------------------------------------------------------------------------------------------


def test_main_passes_and_fails_with_the_right_exit_code(monkeypatch, capsys):
    environ = {"DOCKERHUB_USERNAME": "acme", "DOCKERHUB_TOKEN": "pat"}
    monkeypatch.setattr(hub, "ensure_private", lambda repo, user, secret: f"{repo} ok for {user}")
    assert hub.main(["x", "acme/pv-inspect"], environ) == 0
    assert capsys.readouterr().out.strip() == "acme/pv-inspect ok for acme"

    def refuse(repo, user, secret):
        raise hub.HubError("acme/pv-inspect is PUBLIC")

    monkeypatch.setattr(hub, "ensure_private", refuse)
    assert hub.main(["x", "acme/pv-inspect"], environ) == 1
    assert capsys.readouterr().err.strip() == "::error::acme/pv-inspect is PUBLIC"


def test_main_needs_exactly_one_argument(capsys):
    assert hub.main(["x"], {}) == 2
    assert "<namespace>/<repository>" in capsys.readouterr().err, "the usage text goes to stderr"
    assert hub.main(["x", "a/b", "c"], {}) == 2


def test_main_reads_the_real_environment_by_default(monkeypatch, capsys):
    monkeypatch.delenv("DOCKERHUB_USERNAME", raising=False)
    monkeypatch.delenv("DOCKERHUB_TOKEN", raising=False)
    assert hub.main(["x", "acme/pv-inspect"]) == 1
    assert "must be set" in capsys.readouterr().err
