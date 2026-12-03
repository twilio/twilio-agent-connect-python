"""The examples in `getting_started/examples`, run unchanged against real Twilio.

Each test starts one example, named by its path from the repo root, as the agent.
"""

from __future__ import annotations

from collections.abc import Callable

from e2e.harness.customer import Customer
from e2e.harness.example import ExampleServer


def test_overview(
    run_example: Callable[[str], ExampleServer], customer: Customer, nonce: str
) -> None:
    """`getting_started/examples/overview.py`: an SMS gets its simulated LLM reply."""
    run_example("getting_started/examples/overview.py")
    customer.send_sms(f"hello {nonce}")

    reply = customer.wait_for_sms(f"Received: hello {nonce}")

    assert reply.body.endswith(f"Received: hello {nonce}")
    assert reply.from_ == customer.agent_number
