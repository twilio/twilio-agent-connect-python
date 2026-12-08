"""The setup wizard takes account credentials over plain HTTP, so it binds to loopback."""

import runpy
from pathlib import Path
from typing import Any

import pytest
import uvicorn

SERVER = Path(__file__).parent.parent / "getting_started" / "twilio_setup" / "server.py"


def run_wizard(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    runpy.run_path(str(SERVER), run_name="__main__")
    return captured


def test_binds_to_loopback_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAC_SETUP_HOST", raising=False)
    monkeypatch.delenv("TAC_SETUP_PORT", raising=False)

    assert run_wizard(monkeypatch) == {"host": "127.0.0.1", "port": 8080}


def test_host_and_port_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAC_SETUP_HOST", "0.0.0.0")
    monkeypatch.setenv("TAC_SETUP_PORT", "9090")

    assert run_wizard(monkeypatch) == {"host": "0.0.0.0", "port": 9090}


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://localhost:8080"),
        ("0.0.0.0", "http://localhost:8080"),
        ("::", "http://localhost:8080"),
        ("192.168.1.10", "http://192.168.1.10:8080"),
        ("fd00::10", "http://[fd00::10]:8080"),
    ],
)
def test_prints_a_url_that_reaches_the_bound_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], host: str, url: str
) -> None:
    monkeypatch.setenv("TAC_SETUP_HOST", host)
    monkeypatch.delenv("TAC_SETUP_PORT", raising=False)

    run_wizard(monkeypatch)

    assert f"Open {url} in your browser" in capsys.readouterr().out
