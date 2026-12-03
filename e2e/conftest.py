"""Fixtures for the live end-to-end suite.

These tests talk to real Twilio: they send real SMS (a few cents a run) from a
customer number to the agent number and wait for the agent's reply. See
`e2e/README.md` for the setup.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from dotenv import load_dotenv
from twilio.rest import Client

from e2e.harness.customer import Customer
from e2e.harness.example import ExampleServer

REPO_ROOT = Path(__file__).resolve().parent.parent

# The examples run with their own env file, as a user would run them; the tests read
# the same file for the account and the agent number. e2e/.env adds only what the
# examples don't have: the customer number.
load_dotenv(REPO_ROOT / "e2e/.env")
load_dotenv(REPO_ROOT / "getting_started/examples/.env")
# Inherited by the examples, so test traffic isn't reported as real usage.
os.environ.setdefault("TAC_ANALYTICS_DISABLED", "true")


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set. See e2e/README.md.", pytrace=False)
    return value


@pytest.fixture
def run_example() -> Iterator[Callable[[str], ExampleServer]]:
    """Start an example as the agent, by its path from the repo root; stopped after the test."""
    started: list[ExampleServer] = []

    def start(example: str) -> ExampleServer:
        # Empty or unset falls back to 8000, as in TACServerConfig.from_env().
        server = ExampleServer(example, int(os.environ.get("TWILIO_SERVER_PORT") or "8000"))
        started.append(server)
        try:
            server.start()
        except RuntimeError as exc:
            pytest.fail(str(exc), pytrace=False)
        return server

    yield start
    for server in started:
        server.stop()


@pytest.fixture(scope="session")
def customer() -> Customer:
    """The customer side: a second number on the agent's account.

    Sharing the account makes the agent reply twice; see "Known behavior" in
    `e2e/README.md`.
    """
    client = Client(
        _require("TWILIO_API_KEY"), _require("TWILIO_API_SECRET"), _require("TWILIO_ACCOUNT_SID")
    )
    return Customer(client, _require("E2E_CUSTOMER_NUMBER"), _require("TWILIO_PHONE_NUMBER"))


@pytest.fixture
def nonce() -> str:
    """A short unique token so a test only matches its own replies."""
    return uuid.uuid4().hex[:8]
