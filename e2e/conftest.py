"""Fixtures for the live end-to-end suite.

These tests talk to real Twilio: they text and call the agent number from a customer
number (a few cents a run) and wait for the agent's reply. See
`e2e/README.md` for the setup.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from dotenv import dotenv_values, load_dotenv
from twilio.rest import Client

from e2e.harness.agent import AgentAccount
from e2e.harness.customer import Customer
from e2e.harness.example import ExampleServer

REPO_ROOT = Path(__file__).resolve().parent.parent

# The customer side: its number and the credentials of the account it is on, from the
# shell or e2e/.env. The file is read, not loaded into os.environ, so the examples never
# inherit it. The shell is captured first so the examples' env file can't supply it.
SHELL_ENV = dict(os.environ)
CUSTOMER_ENV = dotenv_values(REPO_ROOT / "e2e/.env")
# The agent side: the examples run with their own env file, as a user would run them,
# and the tests read the agent number from it.
load_dotenv(REPO_ROOT / "getting_started/examples/.env")
# Inherited by the examples, so test traffic isn't reported as real usage.
os.environ.setdefault("TAC_ANALYTICS_DISABLED", "true")


def _require(name: str, value: str | None) -> str:
    if not value:
        pytest.fail(f"{name} is not set. See e2e/README.md.", pytrace=False)
    return value


def _agent_var(name: str) -> str:
    return _require(name, os.environ.get(name))


def _customer_var(name: str) -> str:
    # A variable set in the shell wins over the file, as with load_dotenv().
    return _require(name, SHELL_ENV.get(name) or CUSTOMER_ENV.get(name))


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
    """The customer side: a number driven with its own account's credentials from `e2e/.env`.

    It may be on the agent's account or another one; on the agent's account the agent
    replies twice (see "Known behavior" in `e2e/README.md`).
    """
    client = Client(
        _customer_var("E2E_CUSTOMER_API_KEY"),
        _customer_var("E2E_CUSTOMER_API_SECRET"),
        _customer_var("E2E_CUSTOMER_ACCOUNT_SID"),
    )
    return Customer(client, _customer_var("E2E_CUSTOMER_NUMBER"), _agent_var("TWILIO_PHONE_NUMBER"))


@pytest.fixture(scope="session")
def agent_account() -> AgentAccount:
    """The agent's account, read with the examples' credentials: calls and CO conversations."""
    api_key, api_secret = _agent_var("TWILIO_API_KEY"), _agent_var("TWILIO_API_SECRET")
    client = Client(api_key, api_secret, _agent_var("TWILIO_ACCOUNT_SID"))
    return AgentAccount(client, api_key, api_secret, os.environ.get("TWILIO_REGION") or None)


@pytest.fixture
def nonce() -> str:
    """A short unique token so a test only matches its own replies."""
    return uuid.uuid4().hex[:8]
