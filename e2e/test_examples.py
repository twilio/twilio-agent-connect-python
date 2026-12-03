"""The examples in `getting_started/examples`, run unchanged against real Twilio.

Each test starts one example, named by its path from the repo root, as the agent.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from e2e.harness.agent import AgentAccount
from e2e.harness.customer import Customer
from e2e.harness.example import ExampleServer


def test_overview_sms(
    run_example: Callable[[str], ExampleServer], customer: Customer, nonce: str
) -> None:
    """`getting_started/examples/overview.py`: an SMS gets its simulated LLM reply."""
    run_example("getting_started/examples/overview.py")
    customer.send_sms(f"hello {nonce}")

    reply = customer.wait_for_sms(f"Received: hello {nonce}")

    assert reply.body.endswith(f"Received: hello {nonce}")
    assert reply.from_ == customer.agent_number


def test_overview_voice(
    run_example: Callable[[str], ExampleServer],
    customer: Customer,
    agent_account: AgentAccount,
) -> None:
    """`getting_started/examples/overview.py`: speech on a call gets its simulated LLM reply."""
    run_example("getting_started/examples/overview.py")
    started = datetime.now(timezone.utc)
    customer_call = customer.call("Hello from the end to end test.")
    try:
        # The call is this test's own, so it scopes the turns; speech can't carry a nonce.
        agent_call = agent_account.wait_for_inbound_call(
            customer.number, customer.agent_number, started
        )
        turns = agent_account.wait_for_voice_turns(agent_call, customer.agent_number, "Received:")
    finally:
        customer.hang_up(customer_call)

    # Speech recognition may vary in case and punctuation, so match loosely.
    said = [t.text for t in turns if t.address == customer.number]
    replies = [
        t.text for t in turns if t.address == customer.agent_number and "Received:" in t.text
    ]
    assert any("hello" in text.lower() for text in said), turns
    assert any("hello" in text.split("Received:")[-1].lower() for text in replies), turns
