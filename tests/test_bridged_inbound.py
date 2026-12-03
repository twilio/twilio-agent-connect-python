"""Inbound SMS and WhatsApp through the Conversations v1 bridge.

The bridge sends the first inbound message with no recipients, so the agent
address the customer texted has to come from the v1 conversation's
participants (``messaging_binding.proxy_address``). Later messages name the
agent participant as a recipient; TAC must reuse that participant rather than
add a second AI_AGENT.
"""

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tac import TAC
from tac.channels.messaging import MessagingChannel
from tac.channels.rcs import RCSChannel
from tac.channels.sms import SMSChannel
from tac.channels.whatsapp import WhatsAppChannel
from tac.models.conversation import (
    ConversationConfiguration,
    ParticipantAddress,
    ParticipantResponse,
    V1ConversationParticipant,
)
from tac.models.session import ConversationSession

AGENT_A = "+15550000001"
AGENT_B = "+15550000002"
CUSTOMER = "+15550000100"
SERVICE_ID = "IS00000000000000000000000000000000"
V1_CONVERSATION = "CH00000000000000000000000000000000"
CONV_ID = "conv_conversation_00000000000000000000000000"


def _participant(pid: str, ptype: str, address: str, channel: str = "SMS") -> ParticipantResponse:
    return ParticipantResponse(
        id=pid,
        conversationId=CONV_ID,
        accountId="ACtest",
        name=address,
        type=ptype,  # type: ignore[arg-type]
        addresses=[ParticipantAddress(channel=channel, address=address)],  # type: ignore[arg-type]
    )


def _customer() -> ParticipantResponse:
    return _participant("PA_cust", "CUSTOMER", CUSTOMER)


def _v1_participants(
    proxy_address: str, customer_address: str = CUSTOMER
) -> list[V1ConversationParticipant]:
    return [
        V1ConversationParticipant.model_validate(
            {"sid": "MB_agent", "identity": proxy_address, "messaging_binding": None}
        ),
        V1ConversationParticipant.model_validate(
            {
                "sid": "MB_cust",
                "identity": None,
                "messaging_binding": {
                    "type": "sms",
                    "address": customer_address,
                    "proxy_address": proxy_address,
                },
            }
        ),
    ]


def _inbound(
    channel_id: str | None = None,
    recipients: list[dict[str, str]] | None = None,
    channel: str = "SMS",
    author: str = CUSTOMER,
) -> dict[str, Any]:
    return {
        "eventType": "COMMUNICATION_CREATED",
        "data": {
            "id": "comms_1",
            "conversationId": CONV_ID,
            "accountId": "ACtest",
            "channelId": channel_id,
            "content": {"type": "TEXT", "text": "hello"},
            "author": {"address": author, "channel": channel, "participantId": "PA_cust"},
            "recipients": [{"channel": channel, **r} for r in (recipients or [])],
        },
    }


@pytest.fixture
def bridge_service_id() -> str | None:
    return SERVICE_ID


@pytest.fixture
def tac(bridge_service_id: str | None) -> Iterator[TAC]:
    configuration = ConversationConfiguration(
        id="conv_configuration_test",
        memory_store_id="MGtest123",
        description="test",
        conversation_grouping_type="GROUP_BY_PARTICIPANT_ADDRESSES",
        **(
            {"conversations_v1_bridge": {"service_id": bridge_service_id}}
            if bridge_service_id
            else {}
        ),
    )
    with patch(
        "tac.context.conversation.ConversationClient.get_configuration",
        return_value=configuration,
    ):
        yield TAC(
            {
                "account_sid": "ACtest",
                "auth_token": "t",
                "api_key": "SK",
                "api_secret": "s",
                "conversation_configuration_id": "conv_configuration_test",
                "phone_numbers": [AGENT_A, AGENT_B],
                "whatsapp_numbers": [f"whatsapp:{AGENT_A}", f"whatsapp:{AGENT_B}"],
                "rcs_sender_ids": ["rcs:agent_a", "rcs:agent_b"],
            }
        )


class Harness:
    """A messaging channel with its Conversation Orchestrator calls mocked."""

    def __init__(
        self,
        tac: TAC,
        participants: list[ParticipantResponse],
        channel_class: type[MessagingChannel] = SMSChannel,
    ) -> None:
        self.channel = channel_class(tac)
        client = tac.conversation_orchestrator_client
        assert client is not None
        self.client = client
        client.list_participants = AsyncMock(return_value=participants)  # type: ignore[method-assign]
        client.add_participant = AsyncMock()  # type: ignore[method-assign]
        client.update_participant = AsyncMock()  # type: ignore[method-assign]
        client.list_v1_conversation_participants = AsyncMock(  # type: ignore[method-assign]
            side_effect=AssertionError("unexpected v1 lookup")
        )
        self.sessions: list[ConversationSession] = []
        self.errors: list[tuple[Exception, dict[str, Any]]] = []

        def on_message(_message: str, session: ConversationSession, _memory: Any) -> None:
            self.sessions.append(session)

        tac.on_message_ready(on_message)
        tac.on_error(lambda error, context: self.errors.append((error, context)))

    @property
    def add(self) -> AsyncMock:
        return self.client.add_participant  # type: ignore[return-value]

    @property
    def update(self) -> AsyncMock:
        return self.client.update_participant  # type: ignore[return-value]

    @property
    def v1_lookup(self) -> AsyncMock:
        return self.client.list_v1_conversation_participants  # type: ignore[return-value]


def test_reads_bridge_service_id_from_configuration(tac: TAC) -> None:
    assert tac.conversations_v1_bridge_service_id == SERVICE_ID


@pytest.mark.asyncio
async def test_bridged_first_message_adds_agent_at_v1_proxy_address(tac: TAC) -> None:
    h = Harness(tac, [_customer()])
    h.v1_lookup.side_effect = None
    h.v1_lookup.return_value = _v1_participants(AGENT_B)
    h.add.return_value = _participant("PA_agent", "AI_AGENT", AGENT_B)

    await h.channel.process_webhook(_inbound(channel_id=V1_CONVERSATION))

    h.v1_lookup.assert_awaited_once_with(SERVICE_ID, V1_CONVERSATION)
    h.add.assert_awaited_once()
    assert h.add.await_args.kwargs["addresses"][0].address == AGENT_B
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_B
    assert h.sessions[0].ai_agent_info.participant_id == "PA_agent"


@pytest.mark.asyncio
async def test_lookup_failure_falls_back_to_default_number(tac: TAC) -> None:
    h = Harness(tac, [_customer()])
    request = httpx.Request("GET", "https://conversations.twilio.com/v1/")
    h.v1_lookup.side_effect = httpx.HTTPStatusError(
        "forbidden", request=request, response=httpx.Response(403, request=request)
    )
    h.add.return_value = _participant("PA_agent", "AI_AGENT", AGENT_A)

    await h.channel.process_webhook(_inbound(channel_id=V1_CONVERSATION))

    assert h.add.await_args.kwargs["addresses"][0].address == AGENT_A
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_A


@pytest.mark.asyncio
async def test_drops_message_when_v1_proxy_address_is_not_configured(tac: TAC) -> None:
    h = Harness(tac, [_customer()])
    h.v1_lookup.side_effect = None
    h.v1_lookup.return_value = _v1_participants("+15550000999")

    await h.channel.process_webhook(_inbound(channel_id=V1_CONVERSATION))

    assert h.sessions == []
    h.add.assert_not_awaited()
    assert len(h.errors) == 1
    error, context = h.errors[0]
    assert "unconfigured agent address" in str(error)
    assert context["dropped_inbound"] is True
    assert context["channel"] == "SMS"
    assert len(context["recipients"]) == 1
    assert "+15550000999" not in json.dumps(context)


@pytest.mark.asyncio
async def test_falls_back_when_no_v1_participant_holds_the_author(tac: TAC) -> None:
    h = Harness(tac, [_customer()])
    h.v1_lookup.side_effect = None
    h.v1_lookup.return_value = _v1_participants(AGENT_B, "+15550000199")
    h.add.return_value = _participant("PA_agent", "AI_AGENT", AGENT_A)

    await h.channel.process_webhook(_inbound(channel_id=V1_CONVERSATION))

    assert h.errors == []
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_A


@pytest.mark.asyncio
async def test_after_failed_lookup_next_message_corrects_agent_instead_of_adding(
    tac: TAC,
) -> None:
    h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_A)])
    h.update.return_value = _participant("PA_agent", "AI_AGENT", AGENT_B)

    await h.channel.process_webhook(
        _inbound(
            channel_id=V1_CONVERSATION,
            recipients=[{"address": AGENT_B, "participantId": "PA_agent"}],
        )
    )

    h.add.assert_not_awaited()
    h.v1_lookup.assert_not_awaited()
    h.update.assert_awaited_once()
    kwargs = h.update.await_args.kwargs
    assert kwargs["participant_id"] == "PA_agent"
    assert kwargs["participant_type"] == "AI_AGENT"
    assert [(a.channel, a.address) for a in kwargs["addresses"]] == [("SMS", AGENT_B)]
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_B
    assert h.sessions[0].ai_agent_info.participant_id == "PA_agent"


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge_service_id", [None])
async def test_does_not_move_agent_recipient_without_bridge(tac: TAC) -> None:
    h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_A)])
    h.add.return_value = _participant("PA_agent2", "AI_AGENT", AGENT_B)

    await h.channel.process_webhook(
        _inbound(
            channel_id=V1_CONVERSATION,
            recipients=[{"address": AGENT_B, "participantId": "PA_agent"}],
        )
    )

    h.update.assert_not_awaited()
    h.add.assert_awaited_once()


@pytest.mark.asyncio
async def test_does_not_move_agent_recipient_on_conversation_not_bridged(tac: TAC) -> None:
    h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_A)])
    h.add.return_value = _participant("PA_agent2", "AI_AGENT", AGENT_B)

    await h.channel.process_webhook(
        _inbound(recipients=[{"address": AGENT_B, "participantId": "PA_agent"}])
    )

    h.update.assert_not_awaited()
    h.add.assert_awaited_once()
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_B
    assert h.sessions[0].ai_agent_info.participant_id == "PA_agent2"


@pytest.mark.asyncio
async def test_still_answers_from_reused_agent_when_correction_fails(tac: TAC) -> None:
    h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_A)])
    request = httpx.Request("PUT", "https://conversations.twilio.com/v2/")
    h.update.side_effect = httpx.HTTPStatusError(
        "conflict", request=request, response=httpx.Response(409, request=request)
    )

    await h.channel.process_webhook(
        _inbound(
            channel_id=V1_CONVERSATION,
            recipients=[{"address": AGENT_B, "participantId": "PA_agent"}],
        )
    )

    h.add.assert_not_awaited()
    assert h.sessions[0].ai_agent_info is not None
    assert h.sessions[0].ai_agent_info.address == AGENT_B
    assert h.sessions[0].ai_agent_info.participant_id == "PA_agent"


class TestNonBridgedPathUnchanged:
    @pytest.mark.asyncio
    async def test_no_v1_call_when_recipient_present_and_owned(self, tac: TAC) -> None:
        h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_B)])

        await h.channel.process_webhook(
            _inbound(
                channel_id=V1_CONVERSATION,
                recipients=[{"address": AGENT_B, "participantId": "PA_agent"}],
            )
        )

        h.v1_lookup.assert_not_awaited()
        h.add.assert_not_awaited()
        h.update.assert_not_awaited()
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == AGENT_B
        assert h.sessions[0].ai_agent_info.participant_id == "PA_agent"

    @pytest.mark.asyncio
    async def test_no_v1_call_when_channel_id_is_not_v1(self, tac: TAC) -> None:
        h = Harness(tac, [_customer()])
        h.add.return_value = _participant("PA_agent", "AI_AGENT", AGENT_A)

        await h.channel.process_webhook(_inbound())

        h.v1_lookup.assert_not_awaited()
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == AGENT_A

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bridge_service_id", [None])
    async def test_no_v1_call_without_bridge(self, tac: TAC) -> None:
        h = Harness(tac, [_customer()])
        h.add.return_value = _participant("PA_agent", "AI_AGENT", AGENT_A)

        await h.channel.process_webhook(_inbound(channel_id=V1_CONVERSATION))

        h.v1_lookup.assert_not_awaited()
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == AGENT_A

    @pytest.mark.asyncio
    async def test_adds_new_agent_when_recipient_is_not_an_agent(self, tac: TAC) -> None:
        h = Harness(tac, [_customer(), _participant("PA_agent", "AI_AGENT", AGENT_A)])
        h.add.return_value = _participant("PA_agent2", "AI_AGENT", AGENT_B)

        await h.channel.process_webhook(
            _inbound(
                channel_id=V1_CONVERSATION,
                recipients=[{"address": AGENT_B, "participantId": "PA_cust"}],
            )
        )

        h.update.assert_not_awaited()
        h.add.assert_awaited_once()
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == AGENT_B
        assert h.sessions[0].ai_agent_info.participant_id == "PA_agent2"


WA_B = f"whatsapp:{AGENT_B}"
WA_CUSTOMER = f"whatsapp:{CUSTOMER}"


class TestOtherChannels:
    @pytest.mark.asyncio
    async def test_whatsapp_adds_agent_at_v1_proxy_address(self, tac: TAC) -> None:
        h = Harness(
            tac,
            [_participant("PA_cust", "CUSTOMER", WA_CUSTOMER, "WHATSAPP")],
            WhatsAppChannel,
        )
        h.v1_lookup.side_effect = None
        h.v1_lookup.return_value = _v1_participants(WA_B, WA_CUSTOMER)
        h.add.return_value = _participant("PA_agent", "AI_AGENT", WA_B, "WHATSAPP")

        await h.channel.process_webhook(
            _inbound(channel_id=V1_CONVERSATION, channel="WHATSAPP", author=WA_CUSTOMER)
        )

        h.v1_lookup.assert_awaited_once_with(SERVICE_ID, V1_CONVERSATION)
        assert [(a.channel, a.address) for a in h.add.await_args.kwargs["addresses"]] == [
            ("WHATSAPP", WA_B)
        ]
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == WA_B

    @pytest.mark.asyncio
    async def test_whatsapp_drops_message_when_proxy_address_is_not_configured(
        self, tac: TAC
    ) -> None:
        h = Harness(
            tac,
            [_participant("PA_cust", "CUSTOMER", WA_CUSTOMER, "WHATSAPP")],
            WhatsAppChannel,
        )
        h.v1_lookup.side_effect = None
        h.v1_lookup.return_value = _v1_participants("whatsapp:+15550000999", WA_CUSTOMER)

        await h.channel.process_webhook(
            _inbound(channel_id=V1_CONVERSATION, channel="WHATSAPP", author=WA_CUSTOMER)
        )

        h.add.assert_not_awaited()
        assert len(h.errors) == 1
        assert h.errors[0][1]["dropped_inbound"] is True

    @pytest.mark.asyncio
    async def test_rcs_never_calls_v1_and_falls_back(self, tac: TAC) -> None:
        h = Harness(
            tac,
            [_participant("PA_cust", "CUSTOMER", "rcs:+15550000100", "RCS")],
            RCSChannel,
        )
        h.add.return_value = _participant("PA_agent", "AI_AGENT", "rcs:agent_a", "RCS")

        await h.channel.process_webhook(
            _inbound(channel_id=V1_CONVERSATION, channel="RCS", author="rcs:+15550000100")
        )

        h.v1_lookup.assert_not_awaited()
        assert h.sessions[0].ai_agent_info is not None
        assert h.sessions[0].ai_agent_info.address == "rcs:agent_a"


@pytest.mark.asyncio
async def test_client_lists_v1_conversation_participants() -> None:
    from tac.context.conversation import ConversationClient

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {
            "participants": [
                {
                    "sid": "MB_cust",
                    "messaging_binding": {"address": CUSTOMER, "proxy_address": AGENT_B},
                }
            ],
            "meta": {"next_page_url": None},
        }
        return httpx.Response(200, content=json.dumps(body))

    client = ConversationClient(api_key="SK", api_secret="s", configuration_id="conv_x")
    with patch.object(
        client,
        "_get_client",
        return_value=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ):
        result = await client.list_v1_conversation_participants(SERVICE_ID, V1_CONVERSATION)

    assert seen[0].url.path == (
        f"/v1/Services/{SERVICE_ID}/Conversations/{V1_CONVERSATION}/Participants"
    )
    assert result[0].messaging_binding is not None
    assert result[0].messaging_binding.proxy_address == AGENT_B
