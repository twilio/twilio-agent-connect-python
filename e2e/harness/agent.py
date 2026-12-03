"""What the agent's account recorded: its side of a call, and the call's turns in CO.

A voice reply is speech, so the test can't read it back the way it reads an SMS.
ConversationRelay records each turn in the Conversation Orchestrator conversation as
a `TRANSCRIPTION` communication instead: what the customer said, as transcribed, and
what the agent answered. The communications carry the agent side's call SID, which
differs from the customer side's.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx
from twilio.rest import Client


@dataclass
class VoiceTurn:
    address: str
    text: str


class AgentAccount:
    """Reads the agent's account: its calls and its Conversation Orchestrator conversations."""

    def __init__(
        self, client: Client, api_key: str, api_secret: str, region: str | None = None
    ) -> None:
        self.client = client
        self._auth = (api_key, api_secret)
        host = f"conversations.{region}.twilio.com" if region else "conversations.twilio.com"
        self._base_url = f"https://{host}/v2"

    def wait_for_inbound_call(
        self, from_: str, to: str, since: datetime, timeout: float = 30.0
    ) -> str:
        """Wait for the agent side of a call from `from_` to `to` made after `since`.

        Returns its call SID.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # Newest first. The list filters by date only, so compare the time here.
            for call in self.client.calls.list(from_=from_, to=to, limit=5):
                # Only the agent side: with the customer number on this account, the
                # customer side's `outbound-api` call has the same From and To.
                if call.direction != "inbound":
                    continue
                if call.date_created and call.date_created >= since - timedelta(seconds=5):
                    return str(call.sid)
            time.sleep(1)
        raise AssertionError(
            f"No call from {from_} to {to} reached the agent within {timeout:.0f}s"
        )

    def wait_for_voice_turns(
        self,
        call_sid: str,
        agent_number: str,
        agent_reply: str,
        timeout: float = 60.0,
        poll_interval: float = 2.0,
    ) -> list[VoiceTurn]:
        """Wait until the call's turns in CO include one by `agent_number` containing `agent_reply`.

        Returns every turn of the call, oldest first.
        """
        deadline = time.monotonic() + timeout
        turns: list[VoiceTurn] = []
        conversation_id: str | None = None
        while time.monotonic() < deadline:
            try:
                conversation_id = conversation_id or self._conversation_for(call_sid)
                if conversation_id:
                    turns = self._turns(conversation_id, call_sid)
            except _TransientCOError:
                pass
            if any(t.address == agent_number and agent_reply in t.text for t in turns):
                return turns
            time.sleep(poll_interval)
        raise AssertionError(
            f"No turn by {agent_number} containing {agent_reply!r} for call {call_sid} within "
            f"{timeout:.0f}s (conversation {conversation_id}). Turns so far: {turns}"
        )

    def _get(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        try:
            response = httpx.get(
                f"{self._base_url}{path}", params=params, auth=self._auth, timeout=20
            )
        except httpx.TransportError as exc:
            raise _TransientCOError from exc
        # A 5xx is CO having a moment: the caller polls again. A 4xx is a real error
        # (credentials, permissions, a bad request) and fails the test.
        if response.status_code >= 500:
            raise _TransientCOError
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data

    def _conversation_for(self, call_sid: str) -> str | None:
        conversations = self._get("/Conversations", {"channelId": call_sid}).get(
            "conversations", []
        )
        return str(conversations[0]["id"]) if conversations else None

    def _turns(self, conversation_id: str, call_sid: str) -> list[VoiceTurn]:
        data = self._get(
            f"/Conversations/{conversation_id}/Communications", {"channelId": call_sid}
        )
        return [
            VoiceTurn(
                address=str(item.get("author", {}).get("address", "")),
                text=str(item.get("content", {}).get("text", "")),
            )
            for item in sorted(data.get("communications", []), key=lambda c: c.get("createdAt", ""))
            if item.get("content", {}).get("type") == "TRANSCRIPTION"
        ]


class _TransientCOError(Exception):
    """A transient CO failure: poll again."""
