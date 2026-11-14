#!/usr/bin/env python3
"""Make sure a Docker Hub repository is private before CI pushes to it.

Docker Hub creates a repository on first push, and unless the account's default says otherwise that repository is
PUBLIC. This script runs before the push: it passes if the repository exists and is private, creates it as private if
it does not exist, and fails in every other case (it exists and is public, or it cannot tell).

    DOCKERHUB_USERNAME=... DOCKERHUB_TOKEN=... python3 scripts/dockerhub_private.py <namespace>/<repository>

Standard library only, so the CI job needs nothing installed."""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

HUB = "https://hub.docker.com"
NAME = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")

Call = Callable[..., tuple[int, dict[str, Any]]]


class HubError(Exception):
    pass


def _json(raw: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or b"{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def call(
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: dict[str, Any] | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[int, dict[str, Any]]:
    """One Docker Hub API call -> (HTTP status, JSON body). Error statuses are returned, not raised."""
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(HUB + path, data=data, headers=headers, method=method)  # noqa: S310 - fixed https host
    try:
        with opener(request, timeout=30) as response:
            return response.status, _json(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _json(exc.read())


def ensure_private(repository: str, username: str, secret: str, *, call: Call = call) -> str:
    """What was found, as a sentence; HubError if the repository is not known to be private."""
    namespace, _, name = repository.partition("/")
    if not NAME.match(namespace) or not NAME.match(name):
        raise HubError(f"{repository!r} is not a <namespace>/<repository> name")
    if not username or not secret:
        raise HubError("DOCKERHUB_USERNAME and DOCKERHUB_TOKEN must be set")

    status, body = call("POST", "/v2/auth/token", body={"identifier": username, "secret": secret})
    token = body.get("access_token")
    if status != 200 or not token:
        raise HubError(f"Docker Hub login failed (HTTP {status}): check DOCKERHUB_USERNAME and DOCKERHUB_TOKEN")

    path = f"/v2/namespaces/{namespace}/repositories"
    status, body = call("GET", f"{path}/{name}", token=token)
    if status == 200:
        if body.get("is_private") is True:
            return f"{repository} exists and is private"
        raise HubError(
            f"{repository} is PUBLIC on Docker Hub. Nothing was pushed. "
            "Make it private (Repository > Settings > Visibility) and run the job again."
        )
    if status != 404:
        raise HubError(f"could not check {repository} (HTTP {status}); nothing was pushed")

    status, body = call("POST", path, token=token, body={"namespace": namespace, "name": name, "is_private": True})
    if status == 201 and body.get("is_private") is True:
        return f"{repository} did not exist; created it as private"
    detail = body.get("message") or body.get("detail") or "no detail given"
    raise HubError(
        f"{repository} does not exist and could not be created as private (HTTP {status}: {detail}). "
        "Create it by hand as a private repository, then run the job again. Nothing was pushed."
    )


def main(argv: list[str], environ: dict[str, str] | None = None) -> int:
    environ = os.environ if environ is None else environ
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        print(ensure_private(argv[1], environ.get("DOCKERHUB_USERNAME", ""), environ.get("DOCKERHUB_TOKEN", "")))
    except HubError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
