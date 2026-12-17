"""Tests for SMS Channel."""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from tac import TAC
from tac.channels.sms import SMSChannel
from tac.models.conversation import ParticipantAddress, ParticipantResponse
from tac.models.memory import MemoryRetrievalMeta, MemoryRetrievalResponse
from tac.models.outbound import InitiateMessagingConversationOptions
from tac.models.session import AuthorInfo, ConversationSession
from tac.models.tac import TACMemoryResponse


def create_conversation_created_webhook(conversation_id: str, timestamp: str) -> dict[str, Any]:
    """Create a CONVERSATION_CREATED webhook event."""
    return {
        "eventType": "CONVERSATION_CREATED",
        "timestamp": timestamp,
        "data": {
            "id": conversation_id,
            "accountId": "ACtest123",
            "serviceId": "IStest123",
            "status": "ACTIVE",
            "name": "Test Conversation",
            "createdAt": timestamp,
            "updatedAt": timestamp,
            "configuration": {"intelligenceServiceIds": []},
        },
    }


def create_communication_created_webhook(
    conversation_id: str,
    participant_id: str,
    message_text: str,
    timestamp: str,
    author_address: str = "+12345678901",
) -> dict[str, Any]:
    """Create a COMMUNICATION_CREATED webhook event."""
    # Generate unique communication ID using timestamp to avoid deduplication
    comm_id = f"comms_communication_{timestamp.replace(':', '').replace('.', '').replace('-', '')}"
    return {
        "eventType": "COMMUNICATION_CREATED",
        "timestamp": timestamp,
        "data": {
            "id": comm_id,
            "conversationId": conversation_id,
            "accountId": "ACtest123",
            "serviceId": "IStest123",
            "author": {
                "address": author_address,
                "channel": "SMS",
                "participantId": participant_id,
            },
            "content": {"type": "TEXT", "text": message_text},
            "channelId": None,
            "recipients": [
                {
                    "address": "+15551234567",
                    "channel": "SMS",
                    "participantId": "comms_participant_agent",
                    "deliveryStatus": "DELIVERED",
                }
            ],
            "createdAt": timestamp,
            "updatedAt": timestamp,
        },
    }


def create_conversation_updated_webhook(
    conversation_id: str, status: str, timestamp: str
) -> dict[str, Any]:
    """Create a CONVERSATION_UPDATED webhook event."""
    return {
        "eventType": "CONVERSATION_UPDATED",
        "timestamp": timestamp,
        "data": {
            "id": conversation_id,
            "accountId": "ACtest123",
            "configurationId": "conv_configuration_test1230000000000000000000",
            "serviceId": "IStest123",
            "status": status,
            "name": "Test Conversation",
            "createdAt": "2025-11-18T00:00:00.000Z",
            "updatedAt": timestamp,
            "configuration": {"intelligenceServiceIds": []},
        },
    }


def _agent_participant(
    address: str = "+15551234567", participant_id: str = "comms_participant_agent"
) -> ParticipantResponse:
    return ParticipantResponse(
        id=participant_id,
        conversationId="conv_x",
        accountId="ACtest123",
        name="Agent",
        type="AI_AGENT",
        addresses=[ParticipantAddress(channel="SMS", address=address)],
    )


def _customer_participant() -> ParticipantResponse:
    return ParticipantResponse(
        id="comms_participant_cust",
        conversationId="conv_x",
        accountId="ACtest123",
        name="Customer",
        type="CUSTOMER",
        addresses=[ParticipantAddress(channel="SMS", address="+12345678901")],
    )


def participant(
    pid: str,
    ptype: str,
    address: str,
    conv_id: str = "CH123456",
    profile_id: str | None = None,
) -> ParticipantResponse:
    return ParticipantResponse(
        id=pid,
        conversation_id=conv_id,
        account_id="ACtest123",
        name=address,
        type=ptype,  # type: ignore[arg-type]
        profile_id=profile_id,
        addresses=[ParticipantAddress(channel="SMS", address=address)],
    )


def sms_participants(
    conv_id: str = "CH123456", profile_id: str | None = None
) -> list[ParticipantResponse]:
    """The agent + customer pair Conversation Orchestrator holds for a healthy conversation."""
    return [
        participant("PA_AGENT", "AI_AGENT", "+15551234567", conv_id),
        participant("PA_CUSTOMER", "CUSTOMER", "+12345678901", conv_id, profile_id),
    ]


def reconciled_session(conv_id: str = "CH123456", **kwargs: Any) -> ConversationSession:
    """A session shaped the way an inbound webhook leaves it."""
    return ConversationSession(
        conversation_id=conv_id,
        channel="SMS",
        author_info=AuthorInfo(address="+12345678901", participant_id="PA_CUSTOMER"),
        ai_agent_info=AuthorInfo(address="+15551234567", participant_id="PA_AGENT"),
        **kwargs,
    )


def get_test_config(with_memory: bool = True) -> dict[str, Any]:
    """Get a valid test configuration."""
    config: dict[str, Any] = {
        "account_sid": "ACtest123",
        "auth_token": "test_token_123",
        "api_key": "SK123",
        "api_secret": "test_api_token",
        "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
        "phone_number": "+15551234567",
    }
    if with_memory:
        from tac.core.config import TwilioMemoryConfig

        config["memory_config"] = TwilioMemoryConfig(trait_groups=["Contact"])
    return config


def test_resolve_outbound_from_validates_membership() -> None:
    tac = TAC(get_test_config())  # phone_number "+15551234567"
    channel = SMSChannel(tac)

    # explicit, in-set → returned
    assert (
        channel._resolve_outbound_from(
            "+15551234567", allowlist=tac.config.phone_numbers, default=tac.config.phone_number
        )
        == "+15551234567"
    )
    # omitted → default
    assert (
        channel._resolve_outbound_from(
            None, allowlist=tac.config.phone_numbers, default=tac.config.phone_number
        )
        == "+15551234567"
    )
    # explicit, not in set → ValueError
    with pytest.raises(ValueError):
        channel._resolve_outbound_from(
            "+19998887777", allowlist=tac.config.phone_numbers, default=tac.config.phone_number
        )


def test_is_default_agent_address_matches_any_configured_number() -> None:
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)
    assert channel.is_default_agent_address("+15551234567") is True
    assert channel.is_default_agent_address("+14440000000") is True
    assert channel.is_default_agent_address("+19999999999") is False


@pytest.mark.asyncio
async def test_outbound_from_selects_configured_number() -> None:
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)

    with patch.object(channel, "_initiate_messaging_conversation", new=AsyncMock()) as mock_init:
        await channel.initiate_outbound_conversation(
            InitiateMessagingConversationOptions(
                to="+19998887777", message="hi", from_="+14440000000"
            )
        )
    assert mock_init.await_args.kwargs["from_address"] == "+14440000000"


@pytest.mark.asyncio
async def test_outbound_from_defaults_to_phone_number() -> None:
    tac = TAC(get_test_config())
    channel = SMSChannel(tac)

    with patch.object(channel, "_initiate_messaging_conversation", new=AsyncMock()) as mock_init:
        await channel.initiate_outbound_conversation(
            InitiateMessagingConversationOptions(to="+19998887777", message="hi")
        )
    assert mock_init.await_args.kwargs["from_address"] == "+15551234567"


@pytest.mark.asyncio
async def test_inbound_agent_address_derived_from_recipient() -> None:
    """Reconcile is called with the webhook's recipient number as the agent address."""
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)

    agent_p = _agent_participant()
    customer_p = _customer_participant()
    tac.conversation_orchestrator_client.list_participants = AsyncMock(
        return_value=[agent_p, customer_p]
    )
    seen: list[ConversationSession] = []
    tac.on_message_ready(lambda msg, s, mem: seen.append(s))
    with patch.object(
        channel, "_reconcile_participants", new=AsyncMock(return_value=(agent_p, customer_p))
    ) as mock_reconcile:
        webhook = create_communication_created_webhook(
            "conv1", "cust_pid", "hello", "2025-01-01T00:00:01.000Z"
        )
        await channel.process_webhook(webhook)

    session_arg = mock_reconcile.await_args.args[0]
    assert session_arg.ai_agent_info is not None
    assert session_arg.ai_agent_info.address == "+15551234567"


@pytest.mark.asyncio
async def test_inbound_to_unconfigured_number_is_dropped() -> None:
    """A message whose recipient is not in the allowlist is dropped + reported."""
    tac = TAC(get_test_config())  # only +15551234567
    channel = SMSChannel(tac)

    on_error = AsyncMock()
    tac.on_error(on_error)
    lookup = AsyncMock(return_value=[])
    tac.conversation_orchestrator_client.list_participants = lookup

    with patch.object(channel, "_reconcile_participants", new=AsyncMock()) as mock_reconcile:
        webhook = create_communication_created_webhook(
            "conv2", "cust_pid", "hi", "2025-01-01T00:00:02.000Z"
        )
        webhook["data"]["recipients"][0]["address"] = "+19998887777"  # not configured
        await channel.process_webhook(webhook)

    mock_reconcile.assert_not_awaited()
    on_error.assert_awaited()
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_inbound_second_number_sets_agent_info_address() -> None:
    """Inbound to the SECOND configured number derives that number as the agent
    address end-to-end and sets it on session.ai_agent_info."""
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)

    agent_p = _agent_participant(address="+14440000000", participant_id="comms_participant_agent2")
    customer_p = _customer_participant()
    tac.conversation_orchestrator_client.list_participants = AsyncMock(
        return_value=[agent_p, customer_p]
    )
    seen: list[ConversationSession] = []
    tac.on_message_ready(lambda msg, s, mem: seen.append(s))
    with patch.object(
        channel, "_reconcile_participants", new=AsyncMock(return_value=(agent_p, customer_p))
    ) as mock_reconcile:
        webhook = create_communication_created_webhook(
            "conv_second_number", "cust_pid", "hello", "2025-01-01T00:00:04.000Z"
        )
        webhook["data"]["recipients"][0]["address"] = "+14440000000"
        await channel.process_webhook(webhook)

    session_arg = mock_reconcile.await_args.args[0]
    assert session_arg.ai_agent_info is not None
    assert session_arg.ai_agent_info.address == "+14440000000"

    session = seen[0]
    assert session.ai_agent_info is not None
    assert session.ai_agent_info.address == "+14440000000"
    assert session.ai_agent_info.participant_id == "comms_participant_agent2"


@pytest.mark.asyncio
async def test_inbound_recipient_wins_over_participant_first_address() -> None:
    """When the reconciled agent participant lists several same-channel
    addresses, the webhook's matched recipient stays authoritative on
    session.ai_agent_info — not the participant's first-listed address —
    so digital handoff and outbound replies use the number the customer reached.
    """
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)

    # Agent participant carries BOTH numbers, the default listed first.
    agent_p = ParticipantResponse(
        id="comms_participant_agent_multi",
        conversationId="conv_x",
        accountId="ACtest123",
        name="Agent",
        type="AI_AGENT",
        addresses=[
            ParticipantAddress(channel="SMS", address="+15551234567"),
            ParticipantAddress(channel="SMS", address="+14440000000"),
        ],
    )
    customer_p = _customer_participant()
    tac.conversation_orchestrator_client.list_participants = AsyncMock(
        return_value=[agent_p, customer_p]
    )
    seen: list[ConversationSession] = []
    tac.on_message_ready(lambda msg, s, mem: seen.append(s))
    with patch.object(
        channel, "_reconcile_participants", new=AsyncMock(return_value=(agent_p, customer_p))
    ):
        webhook = create_communication_created_webhook(
            "conv_multi_addr", "cust_pid", "hello", "2025-01-01T00:00:05.000Z"
        )
        webhook["data"]["recipients"][0]["address"] = "+14440000000"  # the second number
        await channel.process_webhook(webhook)

    session = seen[0]
    assert session.ai_agent_info is not None
    # The number the customer contacted, not the participant's first-listed address.
    assert session.ai_agent_info.address == "+14440000000"
    assert session.ai_agent_info.participant_id == "comms_participant_agent_multi"


@pytest.mark.asyncio
async def test_inbound_without_channel_recipients_falls_back() -> None:
    """No SMS recipient in the webhook → the agent address is whichever configured
    number the conversation's participants hold, not blindly the default."""
    cfg = get_test_config()
    cfg["phone_numbers"] = ["+15551234567", "+14440000000"]
    tac = TAC(cfg)
    channel = SMSChannel(tac)

    agent_p = _agent_participant(address="+14440000000")
    customer_p = _customer_participant()
    tac.conversation_orchestrator_client.list_participants = AsyncMock(
        return_value=[agent_p, customer_p]
    )
    with patch.object(
        channel, "_reconcile_participants", new=AsyncMock(return_value=(agent_p, customer_p))
    ) as mock_reconcile:
        webhook = create_communication_created_webhook(
            "conv3", "cust_pid", "hi", "2025-01-01T00:00:03.000Z"
        )
        webhook["data"]["recipients"] = []
        await channel.process_webhook(webhook)

    session_arg = mock_reconcile.await_args.args[0]
    assert session_arg.ai_agent_info is not None
    assert session_arg.ai_agent_info.address == "+14440000000"


class TestSMSChannel:
    """Test SMS Channel functionality."""

    def test_initialization(self) -> None:
        """Test SMS channel initialization."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        assert channel.tac == tac

    def test_initialization_without_phone_number(self) -> None:
        """Test SMS channel construction fails without phone_number(s)."""
        config = get_test_config()
        del config["phone_number"]
        tac = TAC(config)

        with pytest.raises(ValueError, match="phone_number\\(s\\) is required for SMS channel"):
            SMSChannel(tac)

    @pytest.mark.asyncio
    async def test_process_message_auto_initialize(self) -> None:
        """Test processing message auto-initializes conversation if not started."""
        from tac.models.conversation import ParticipantAddress, ParticipantResponse

        tac = TAC(get_test_config())

        # Manually create memory_client for this test
        from tac.context.memory import MemoryClient

        tac.conversation_memory_client = MemoryClient(
            store_id="MGtest123",
            api_key=tac.config.api_key,
            api_secret=tac.config.api_secret,
        )

        channel = SMSChannel(tac)

        # Callback to capture context
        captured_context = None
        captured_memories = None

        def message_callback(
            user_message: str,
            context: ConversationSession,
            memory_response: TACMemoryResponse | None,
        ) -> None:
            nonlocal captured_context, captured_memories
            captured_context = context
            captured_memories = memory_response

        tac.on_message_ready(message_callback)

        webhook_data = create_communication_created_webhook(
            "CH123456", "MB123", "Hello, I need help", "2025-11-18T00:00:00.000Z"
        )

        empty_response = MemoryRetrievalResponse(
            observations=[],
            summaries=[],
            meta=MemoryRetrievalMeta(queryTime=0),
        )
        tac.conversation_memory_client.retrieve_memory = AsyncMock(return_value=empty_response)

        # Mock reconcile to return (agent, customer) so the callback fires.
        mock_agent = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_AGENT",
                "accountId": "ACtest123",
                "conversationId": "CH123456",
                "name": "Test Agent",
                "type": "AI_AGENT",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+15551234567").model_dump(
                        by_alias=True
                    )
                ],
            }
        )
        mock_customer = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_CUSTOMER",
                "accountId": "ACtest123",
                "conversationId": "CH123456",
                "name": "+12345678901",
                "type": "CUSTOMER",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+12345678901").model_dump(
                        by_alias=True
                    )
                ],
            }
        )

        with (
            patch.object(
                tac.conversation_orchestrator_client,
                "list_participants",
                new=AsyncMock(return_value=[mock_agent, mock_customer]),
            ),
            patch.object(
                channel,
                "_reconcile_participants",
                new=AsyncMock(return_value=(mock_agent, mock_customer)),
            ),
        ):
            await channel.process_webhook(webhook_data)

        # Verify callback was invoked
        assert captured_context is not None
        assert captured_context.conversation_id == "CH123456"
        # No profile_id since message auto-initialized without participant.added event
        assert captured_context.profile_id is None
        assert captured_context.channel == "SMS"

    @pytest.mark.asyncio
    async def test_process_message_with_existing_conversation(self) -> None:
        """Test processing message with pre-existing conversation."""
        from tac.models.conversation import ParticipantAddress, ParticipantResponse

        tac = TAC(get_test_config())

        # Manually create memory_client for this test
        from tac.context.memory import MemoryClient

        tac.conversation_memory_client = MemoryClient(
            store_id="MGtest123",
            api_key=tac.config.api_key,
            api_secret=tac.config.api_secret,
        )

        channel = SMSChannel(
            tac, config={"memory_mode": "always"}
        )  # Enable memory retrieval for test

        # Message webhook auto-initializes the session.
        message_webhook = create_communication_created_webhook(
            "CH123456", "MB123", "Test message", "2025-11-18T00:00:02.000Z"
        )

        empty_response = MemoryRetrievalResponse(
            observations=[],
            summaries=[],
            meta=MemoryRetrievalMeta(queryTime=0),
        )
        tac.conversation_memory_client.retrieve_memory = AsyncMock(return_value=empty_response)

        # Mock reconcile to return (agent, customer) so the callback fires.
        # Customer carries a profile_id so retrieve_memory skips the
        # lookup_profile fallback path.
        mock_agent = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_AGENT",
                "accountId": "ACtest123",
                "conversationId": "CH123456",
                "name": "Test Agent",
                "type": "AI_AGENT",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+15551234567").model_dump(
                        by_alias=True
                    )
                ],
            }
        )
        mock_customer = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_CUSTOMER",
                "accountId": "ACtest123",
                "conversationId": "CH123456",
                "name": "+12345678901",
                "type": "CUSTOMER",
                "profileId": "profile_test_123",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+12345678901").model_dump(
                        by_alias=True
                    )
                ],
            }
        )
        tac.conversation_memory_client.get_profile = AsyncMock(
            side_effect=Exception("skip profile")
        )

        with (
            patch.object(
                tac.conversation_orchestrator_client,
                "list_participants",
                new=AsyncMock(return_value=[mock_agent, mock_customer]),
            ),
            patch.object(
                channel,
                "_reconcile_participants",
                new=AsyncMock(return_value=(mock_agent, mock_customer)),
            ),
        ):
            await channel.process_webhook(message_webhook)

        # Verify memory retrieval was called
        tac.conversation_memory_client.retrieve_memory.assert_called_once()

    @pytest.mark.asyncio
    async def test_process_empty_message_ignored(self) -> None:
        """Test that empty messages are ignored."""
        tac = TAC(get_test_config())

        # Manually create memory_client for this test
        from tac.context.memory import MemoryClient

        tac.conversation_memory_client = MemoryClient(
            store_id="MGtest123",
            api_key=tac.config.api_key,
            api_secret=tac.config.api_secret,
        )

        channel = SMSChannel(tac)

        webhook_data = create_communication_created_webhook(
            "CH123456", "MB123", "", "2025-11-18T00:00:00.000Z"
        )

        tac.conversation_memory_client.retrieve_memory = AsyncMock()

        await channel.process_webhook(webhook_data)

        # Verify memory retrieval was NOT called
        tac.conversation_memory_client.retrieve_memory.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_conversation_ended(self) -> None:
        """CLOSED with no handler registered is a no-op — and costs no API call."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        end_webhook = create_conversation_updated_webhook(
            "CH123456", "CLOSED", "2025-11-18T00:10:00.000Z"
        )

        with patch.object(
            tac.conversation_orchestrator_client, "list_participants", new=AsyncMock()
        ) as mock_list:
            await channel.process_webhook(end_webhook)

        mock_list.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_response_with_active_conversation(self) -> None:
        """Test sending response reads ids from the stashed session."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        session = reconciled_session()

        with patch.object(
            tac.conversation_orchestrator_client, "create_action"
        ) as mock_create_action:
            await channel.send_response(session, "Test response")

            # Verify create_action was called
            mock_create_action.assert_called_once()
            call_args = mock_create_action.call_args
            assert call_args[0][0] == "CH123456"  # conversation_id

            # Verify request structure
            request = call_args[0][1]
            assert request.type == "SEND_MESSAGE"
            # from/to send participantId + channel only (no address) for Mode 1 resolution
            assert request.payload.from_.participant_id == "PA_AGENT"
            assert request.payload.from_.channel == "SMS"
            assert request.payload.from_.address is None
            assert request.payload.content.text == "Test response"
            assert len(request.payload.to) == 1
            assert request.payload.to[0].participant_id == "PA_CUSTOMER"
            assert request.payload.to[0].channel == "SMS"
            assert request.payload.to[0].address is None
            # No channel_id in metadata → channelSettings omitted
            assert request.payload.channel_settings is None

    @pytest.mark.asyncio
    async def test_send_response_forwards_channel_id_when_present(self) -> None:
        """When session.metadata has channel_id, it's forwarded as channelSettings.channelId."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        session = reconciled_session("CH_WITH_CH_ID", metadata={"channel_id": "SMabcdef"})

        with patch.object(
            tac.conversation_orchestrator_client, "create_action"
        ) as mock_create_action:
            await channel.send_response(session, "Test response")

            mock_create_action.assert_called_once()
            request = mock_create_action.call_args[0][1]
            assert request.payload.channel_settings is not None
            assert request.payload.channel_settings.channel_id == "SMabcdef"

    @pytest.mark.asyncio
    async def test_closing_one_conversation_does_not_affect_another(self) -> None:
        """Nothing is shared between conversations, because nothing is stored."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)
        ended: list[str] = []
        tac.on_conversation_ended(lambda ctx: ended.append(ctx.conversation_id))

        with patch.object(
            tac.conversation_orchestrator_client,
            "list_participants",
            new=AsyncMock(side_effect=lambda conv_id: sms_participants(conv_id)),
        ):
            await channel.process_webhook(
                create_conversation_updated_webhook("CH111", "CLOSED", "2025-11-18T00:10:00.000Z")
            )

        assert ended == ["CH111"]

    @pytest.mark.asyncio
    async def test_ignores_unsupported_event_types(self) -> None:
        """Test that unsupported event types are ignored."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        webhook_data = {
            "eventType": "SOME_UNSUPPORTED_EVENT",
            "timestamp": "2025-11-18T00:00:00.000Z",
            "data": {"id": "CH123456"},
        }

        # Should not raise, just log debug message
        await channel.process_webhook(webhook_data)

    @pytest.mark.asyncio
    async def test_conversation_ended_callback_fires_on_close(self) -> None:
        """Closing an SMS conversation triggers on_conversation_ended with correct data."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)
        captured: list[ConversationSession] = []

        def handler(ctx: ConversationSession) -> None:
            captured.append(ctx)

        tac.on_conversation_ended(handler)

        with patch.object(
            tac.conversation_orchestrator_client,
            "list_participants",
            new=AsyncMock(return_value=sms_participants("CH_CB1", profile_id="prof_cb1")),
        ):
            await channel.process_webhook(
                create_conversation_updated_webhook("CH_CB1", "CLOSED", "2025-11-18T00:10:00.000Z")
            )

        assert len(captured) == 1
        assert captured[0].conversation_id == "CH_CB1"
        assert captured[0].profile_id == "prof_cb1"
        assert captured[0].channel == "SMS"
        assert captured[0].author_info is not None
        assert captured[0].author_info.address == "+12345678901"

    @pytest.mark.asyncio
    async def test_conversation_ended_callback_error_does_not_fail_the_webhook(self) -> None:
        """A raising handler is logged, not propagated into the webhook response."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        def bad_handler(ctx: ConversationSession) -> None:
            raise RuntimeError("boom")

        tac.on_conversation_ended(bad_handler)

        with patch.object(
            tac.conversation_orchestrator_client,
            "list_participants",
            new=AsyncMock(return_value=sms_participants("CH_CB2")),
        ):
            await channel.process_webhook(
                create_conversation_updated_webhook("CH_CB2", "CLOSED", "2025-11-18T00:10:00.000Z")
            )

    @pytest.mark.asyncio
    async def test_conversation_ended_async_callback(self) -> None:
        """Async on_conversation_ended callback is awaited correctly."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)
        captured: list[ConversationSession] = []

        async def async_handler(ctx: ConversationSession) -> None:
            captured.append(ctx)

        tac.on_conversation_ended(async_handler)

        with patch.object(
            tac.conversation_orchestrator_client,
            "list_participants",
            new=AsyncMock(return_value=sms_participants("CH_ASYNC1")),
        ):
            await channel.process_webhook(
                create_conversation_updated_webhook(
                    "CH_ASYNC1", "CLOSED", "2025-11-18T00:10:00.000Z"
                )
            )

        assert len(captured) == 1
        assert captured[0].conversation_id == "CH_ASYNC1"
        assert captured[0].channel == "SMS"

    @pytest.mark.asyncio
    async def test_conversation_ended_no_callback_registered(self) -> None:
        """No handler → fast exit, no rebuild, no API call."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        with patch.object(
            tac.conversation_orchestrator_client, "list_participants", new=AsyncMock()
        ) as mock_list:
            await channel.process_webhook(
                create_conversation_updated_webhook("CH_NOCB", "CLOSED", "2025-11-18T00:10:00.000Z")
            )

        mock_list.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_response_raises_when_no_customer_on_sms(self) -> None:
        """A session with no recipient can't be replied to — say so, don't guess."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)

        session = ConversationSession(
            conversation_id="CH123456",
            channel="SMS",
            ai_agent_info=AuthorInfo(address="+15551234567", participant_id="PA_AGENT"),
        )

        with pytest.raises(RuntimeError, match="no recipient resolved"):
            await channel.send_response(session, "Reply")

    @pytest.mark.asyncio
    async def test_ignores_chat_messages(self) -> None:
        """COMMUNICATION_CREATED with author.channel=CHAT is filtered by SMSChannel."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)
        captured: list[str] = []

        tac.on_message_ready(lambda msg, ctx, mem: captured.append(msg))

        webhook = create_communication_created_webhook(
            "CH123456", "MB123", "Chat message", "2025-11-18T00:00:00.000Z"
        )
        # Override author channel to CHAT
        webhook["data"]["author"]["channel"] = "CHAT"

        await channel.process_webhook(webhook)
        assert len(captured) == 0

    @pytest.mark.asyncio
    async def test_ignores_messages_without_author_channel(self) -> None:
        """COMMUNICATION_CREATED without author.channel is rejected for safe fanout."""
        tac = TAC(get_test_config())
        channel = SMSChannel(tac)
        captured: list[str] = []

        tac.on_message_ready(lambda msg, ctx, mem: captured.append(msg))

        webhook = create_communication_created_webhook(
            "CH123456", "MB123", "No channel", "2025-11-18T00:00:00.000Z"
        )
        # Remove author channel
        del webhook["data"]["author"]["channel"]

        await channel.process_webhook(webhook)
        assert len(captured) == 0

    @pytest.mark.asyncio
    async def test_callback_auto_send_response(self) -> None:
        """Test callback returning string automatically sends response via create_action."""
        from tac.models.conversation import ParticipantAddress, ParticipantResponse

        tac = TAC(get_test_config(with_memory=False))
        channel = SMSChannel(tac, config={"memory_mode": "never"})

        # Callback that returns a string (should auto-send)
        async def message_callback(
            user_message: str,
            context: ConversationSession,
            memory_response: TACMemoryResponse | None,
        ) -> str:
            return "This is my automated response"

        tac.on_message_ready(message_callback)

        # Mock reconcile to return (agent, customer) — this is what stashes
        # ai_agent_info / author_info on the session pre-callback.
        mock_agent = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_AGENT",
                "accountId": "ACtest123",
                "conversationId": "CH_AUTO_SEND",
                "name": "Test Agent",
                "type": "AI_AGENT",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+15551234567").model_dump(
                        by_alias=True
                    )
                ],
            }
        )
        mock_customer = ParticipantResponse(
            **{  # type: ignore[arg-type]
                "id": "PA_CUSTOMER",
                "accountId": "ACtest123",
                "conversationId": "CH_AUTO_SEND",
                "name": "+12345678901",
                "type": "CUSTOMER",
                "addresses": [
                    ParticipantAddress(channel="SMS", address="+12345678901").model_dump(
                        by_alias=True
                    )
                ],
            }
        )

        with (
            patch.object(
                tac.conversation_orchestrator_client,
                "list_participants",
                new=AsyncMock(return_value=[mock_agent, mock_customer]),
            ),
            patch.object(
                channel,
                "_reconcile_participants",
                new=AsyncMock(return_value=(mock_agent, mock_customer)),
            ),
            patch.object(
                tac.conversation_orchestrator_client, "create_action"
            ) as mock_create_action,
        ):
            # Process message that triggers callback
            message_webhook = create_communication_created_webhook(
                "CH_AUTO_SEND", "PA_AUTO", "Test message", "2025-11-18T00:00:01.000Z"
            )
            await channel.process_webhook(message_webhook)

            # Verify create_action was called once with auto-sent response
            mock_create_action.assert_called_once()
            call_args = mock_create_action.call_args
            assert call_args[0][0] == "CH_AUTO_SEND"
            request = call_args[0][1]
            assert request.payload.content.text == "This is my automated response"
            # Webhook fixture has channelId=None, so channel_settings should be omitted
            assert request.payload.channel_settings is None

    @pytest.mark.asyncio
    async def test_callback_no_auto_send_on_none(self) -> None:
        """Test that callback returning None does not auto-send (manual send_response required)."""
        tac = TAC(get_test_config(with_memory=False))
        channel = SMSChannel(tac, config={"memory_mode": "never"})

        callback_calls = 0

        # Callback that returns None (manual send_response flow)
        async def message_callback(
            user_message: str,
            context: ConversationSession,
            memory_response: TACMemoryResponse | None,
        ) -> None:
            nonlocal callback_calls
            callback_calls += 1
            # User will manually call channel.send_response() later

        tac.on_message_ready(message_callback)

        with (
            patch.object(
                tac.conversation_orchestrator_client,
                "list_participants",
                new=AsyncMock(return_value=sms_participants("CH_NO_AUTO")),
            ),
            patch.object(
                tac.conversation_orchestrator_client, "create_action"
            ) as mock_create_action,
        ):
            # Process message that triggers callback
            message_webhook = create_communication_created_webhook(
                "CH_NO_AUTO", "PA_NO_AUTO", "Test message", "2025-11-18T00:00:01.000Z"
            )
            await channel.process_webhook(message_webhook)

            # Verify create_action was NOT called (callback returned None)
            assert callback_calls == 1
            mock_create_action.assert_not_called()
