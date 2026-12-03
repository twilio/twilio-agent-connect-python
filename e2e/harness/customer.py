"""The simulated customer: a Twilio number driven through the REST API.

The client is for the account the customer number is on, which may differ from the
agent's. The number needs no webhook: its inbound messages are read back by polling
that account's Messages API, and its calls follow inline TwiML.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape

from twilio.rest import Client


@dataclass
class ReceivedMessage:
    body: str
    from_: str


class Customer:
    """Texts and calls the agent from the customer number, and waits for SMS replies."""

    def __init__(self, client: Client, number: str, agent_number: str) -> None:
        self.client = client
        self.number = number
        self.agent_number = agent_number

    def send_sms(self, body: str) -> None:
        self.client.messages.create(from_=self.number, to=self.agent_number, body=body)

    def call(self, say: str, listen: int = 15) -> str:
        """Call the agent, say `say` once its greeting is over, listen, then hang up.

        Returns the customer side's call SID. The call follows inline TwiML, so the
        customer number needs no voice webhook either.
        """
        twiml = (
            f'<Response><Pause length="4"/><Say>{escape(say)}</Say>'
            f'<Pause length="{listen}"/></Response>'
        )
        call = self.client.calls.create(from_=self.number, to=self.agent_number, twiml=twiml)
        return str(call.sid)

    def hang_up(self, call_sid: str) -> None:
        """End the call if it is still going; a call that already ended is left alone.

        Meant for a `finally`, so a failure here only warns: it must not hide the
        test's own error. The call ends by itself after its TwiML anyway.
        """
        try:
            call = self.client.calls(call_sid).fetch()
            if call.status in ("queued", "ringing", "in-progress"):
                self.client.calls(call_sid).update(status="completed")
        except Exception as exc:  # Broad on purpose: see the docstring.
            warnings.warn(f"Could not hang up call {call_sid}: {exc}", stacklevel=2)

    def wait_for_sms(
        self,
        contains: str,
        timeout: float = 60.0,
        poll_interval: float = 2.0,
    ) -> ReceivedMessage:
        """Wait for a message from the agent to this customer whose body contains `contains`.

        Only the customer side's `inbound` record counts, so a match means the reply was
        delivered, not just sent. Pass a per-test nonce so a reply from an earlier run
        never matches.
        """
        # DateSent filtering is coarse, so look back a little and match on the body.
        since = datetime.now(timezone.utc) - timedelta(minutes=5)
        deadline = time.monotonic() + timeout
        latest: list[str] = []
        while time.monotonic() < deadline:
            # Newest first, as the Messages API lists them.
            messages = self.client.messages.list(
                from_=self.agent_number, to=self.number, date_sent_after=since, limit=50
            )
            for message in messages:
                if message.direction == "inbound" and contains in (message.body or ""):
                    return ReceivedMessage(body=str(message.body), from_=str(message.from_))
            # With the direction, a reply sent but never delivered shows as outbound only.
            latest = [f"{message.direction}: {message.body or ''}" for message in messages[:5]]
            time.sleep(poll_interval)
        raise AssertionError(
            f"No SMS from {self.agent_number} to {self.number} containing {contains!r} "
            f"within {timeout:.0f}s. Latest bodies, newest first: {latest}"
        )
