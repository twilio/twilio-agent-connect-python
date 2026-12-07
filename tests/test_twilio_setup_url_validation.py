"""The setup wizard sends the account's API key to the status URL, so only Twilio's
Operations endpoints are allowed."""

import runpy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

SERVER = Path(__file__).parent.parent / "getting_started" / "twilio_setup" / "server.py"


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "COMPLETED", "result": {}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(**{**kwargs, "transport": httpx.MockTransport(handler)}),
    )
    return requests


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(runpy.run_path(str(SERVER))["app"]) as client:
        yield client


def poll(client: TestClient, status_url: str) -> dict[str, Any]:
    response = client.post(
        "/api/poll-operation-status",
        json={"status_url": status_url, "api_key": "SK123", "api_secret": "secret"},
    )
    result: dict[str, Any] = response.json()
    return result


@pytest.mark.parametrize(
    "status_url",
    [
        "https://memory.twilio.com/v1/ControlPlane/Operations/op_123",
        "https://conversations.twilio.com/v2/ControlPlane/Operations/op_123",
        "https://memory.twilio.com:443/v1/ControlPlane/Operations/op_123",
    ],
)
def test_accepts_operations_urls(
    client: TestClient, sent: list[httpx.Request], status_url: str
) -> None:
    assert poll(client, status_url)["status"] == "completed"
    assert [str(r.url) for r in sent] == [status_url.replace(":443", "")]


@pytest.mark.parametrize(
    ("status_url", "error"),
    [
        (
            "http://memory.twilio.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url scheme: http. Must be https.",
        ),
        (
            "ftp://memory.twilio.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url scheme: ftp. Must be https.",
        ),
        (
            "https://evil.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url host: evil.com.",
        ),
        (
            "https://memory.twilio.com.evil.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url host: memory.twilio.com.evil.com.",
        ),
        (
            "https://evilmemory.twilio.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url host: evilmemory.twilio.com.",
        ),
        (
            "https://api.twilio.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url host: api.twilio.com.",
        ),
        (
            "https://memory.twilio.com@evil.com/v1/ControlPlane/Operations/op_123",
            "Invalid status_url host: evil.com.",
        ),
        (
            "https://memory.twilio.com:8443/v1/ControlPlane/Operations/op_123",
            "Invalid status_url port: 8443. Must be 443 or omitted.",
        ),
        (
            "https://memory.twilio.com/v1/ControlPlane/Operations/../Stores/abc",
            "Invalid status_url path: Path traversal detected.",
        ),
        (
            "https://memory.twilio.com/v1/ControlPlane/Operations/%2E%2E/Stores/abc",
            "Invalid status_url path: Path traversal detected.",
        ),
        (
            "https://memory.twilio.com/v1/Stores/abc",
            "Must be a ControlPlane Operations endpoint",
        ),
    ],
)
def test_rejects_other_urls(
    client: TestClient, sent: list[httpx.Request], status_url: str, error: str
) -> None:
    result = poll(client, status_url)

    assert result["status"] == "error"
    assert error in result["message"]
    assert sent == []
