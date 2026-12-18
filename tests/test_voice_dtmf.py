"""ConversationRelay DTMF keypresses delivered through `VoiceChannel.on_dtmf`."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tac import TAC
from tac.channels.voice import ConversationRelayProviderConfig, DtmfEvent, VoiceChannel
from tac.channels.websocket_protocol import WebSocketDisconnectError
from tac.models.conversation import ParticipantAddress, ParticipantResponse
from tac.models.voice import DtmfMessage, VoiceMessage
from tac.session import SessionState, ThreadSafeSessionManager
from tests.voice_invariants import assert_no_residual_state

CALLER = "+15559998888"


def get_test_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "account_sid": "ACtest123",
        "auth_token": "test_token_123",
        "api_key": "SK123",
        "api_secret": "test_api_token",
        "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
        "phone_number": "+15551234567",
        "voice_public_domain": "example.com",
    }
    config.update(overrides)
    return config


def setup(call_sid: str, **custom_parameters: str) -> dict[str, Any]:
    msg: dict[str, Any] = {"type": "setup", "callSid": call_sid, "from": CALLER}
    if custom_parameters:
        msg["customParameters"] = custom_parameters
    return msg


def dtmf(digit: str) -> dict[str, Any]:
    return {"type": "dtmf", "digit": digit}


PROMPT = {"type": "prompt", "voicePrompt": "hi", "last": True}


def websocket(*messages: dict[str, Any]) -> Any:
    """A websocket yielding `messages`, then disconnecting."""
    queue = list(messages)
    ws = AsyncMock()

    async def receive_json() -> dict[str, Any]:
        if queue:
            return queue.pop(0)
        raise WebSocketDisconnectError()

    ws.receive_json = receive_json
    return ws


def relay_only_channel(**config: Any) -> VoiceChannel:
    return VoiceChannel(
        TAC(get_test_config(conversation_configuration_id=None)),
        config=ConversationRelayProviderConfig(**config),
    )


def orchestrated_channel() -> VoiceChannel:
    """Orchestrated, with CO answering the pre-created conversation's participants."""
    tac = TAC(get_test_config())
    tac.conversation_orchestrator_client.list_participants = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            ParticipantResponse(
                id="PA_customer",
                conversationId="conv_pre",
                accountId="ACtest123",
                name="Caller",
                type="CUSTOMER",
                addresses=[ParticipantAddress(channel="VOICE", address=CALLER)],
            )
        ]
    )
    return VoiceChannel(tac)


class Recorder:
    """An `on_dtmf` handler recording each event and the live state it saw."""

    def __init__(self, channel: VoiceChannel) -> None:
        self.channel = channel
        self.events: list[DtmfEvent] = []
        self.had_websocket: list[bool] = []

    async def __call__(self, event: DtmfEvent) -> None:
        self.events.append(event)
        manager = self.channel._provider._websocket_manager  # type: ignore[attr-defined]
        self.had_websocket.append(
            event.conversation_id is not None and manager.has_websocket(event.conversation_id)
        )


class TestDtmfMessage:
    def test_parses_each_key(self) -> None:
        for digit in [*"0123456789", "*", "#", *"ABCD"]:
            assert DtmfMessage(**dtmf(digit)).digit == digit

    def test_requires_digit(self) -> None:
        with pytest.raises(ValueError):
            DtmfMessage(type="dtmf")  # type: ignore[call-arg]

    def test_is_a_voice_message(self) -> None:
        assert DtmfMessage in VoiceMessage.__args__  # type: ignore[attr-defined]


class TestOnDtmf:
    @pytest.mark.asyncio
    async def test_delivers_keypress_after_conversation_established(self) -> None:
        channel = relay_only_channel()
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        await channel.handle_websocket(websocket(setup("CA_1"), PROMPT, dtmf("5")))

        assert len(recorder.events) == 1
        event = recorder.events[0]
        assert event.digit == "5"
        assert event.conversation_id == "CA_1"
        assert event.call_sid == "CA_1"
        assert event.session is not None
        assert event.session.call_sid == "CA_1"
        assert_no_residual_state(channel, "CA_1")

    @pytest.mark.asyncio
    async def test_delivers_each_digit_separately_in_order(self) -> None:
        channel = relay_only_channel()
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        await channel.handle_websocket(websocket(setup("CA_2"), dtmf("4"), dtmf("1"), dtmf("#")))

        assert [e.digit for e in recorder.events] == ["4", "1", "#"]
        assert_no_residual_state(channel, "CA_2")

    @pytest.mark.asyncio
    async def test_keypress_before_speech_initializes_relay_only_conversation(self) -> None:
        """A caller answering "press 1" never speaks, so the digit has to set
        up the session, or the handler has nothing to respond on."""
        channel = relay_only_channel()
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        await channel.handle_websocket(websocket(setup("CA_3"), dtmf("1")))

        event = recorder.events[0]
        assert event.conversation_id == "CA_3"
        assert event.session is not None
        assert event.session.author_info is not None
        assert event.session.author_info.address == CALLER
        assert recorder.had_websocket == [True]
        assert_no_residual_state(channel, "CA_3")

    @pytest.mark.asyncio
    async def test_keypress_before_speech_initializes_orchestrated_conversation(self) -> None:
        channel = orchestrated_channel()
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        await channel.handle_websocket(
            websocket(setup("CA_4", tacConversationId="conv_pre"), dtmf("2"))
        )

        event = recorder.events[0]
        assert event.conversation_id == "conv_pre"
        assert event.call_sid == "CA_4"
        assert event.session is not None
        assert event.session.conversation_id == "conv_pre"
        assert recorder.had_websocket == [True]
        assert_no_residual_state(channel, "conv_pre")

    @pytest.mark.asyncio
    async def test_still_delivers_digit_when_initialization_fails(self) -> None:
        tac = TAC(get_test_config())
        channel = VoiceChannel(tac)
        channel._provider._initialize_orchestrated_conversation = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("CO unreachable")
        )
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        await channel.handle_websocket(websocket(setup("CA_5"), dtmf("7"), dtmf("8")))

        assert [e.digit for e in recorder.events] == ["7", "8"]
        assert all(e.conversation_id is None and e.session is None for e in recorder.events)
        assert all(e.call_sid == "CA_5" for e in recorder.events)
        # Looked up once, not retried per keypress.
        channel._provider._initialize_orchestrated_conversation.assert_awaited_once()  # type: ignore[attr-defined]
        assert channel._conversations == {}

    @pytest.mark.asyncio
    async def test_prompt_after_failed_keypress_init_does_not_fall_back_to_relay_only(
        self,
    ) -> None:
        """The failed lookup was consumed by the keypress; the prompt must
        surface that failure, not start a CallSid-keyed relay-only session."""
        tac = TAC(get_test_config())
        channel = VoiceChannel(tac)
        channel._provider._initialize_orchestrated_conversation = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("CO unreachable")
        )
        message_ready = AsyncMock(return_value="hello")
        tac.on_message_ready(message_ready)

        await channel.handle_websocket(websocket(setup("CA_6"), dtmf("1"), PROMPT))

        message_ready.assert_not_called()
        assert channel._conversations == {}
        assert_no_residual_state(channel, "CA_6")

    @pytest.mark.asyncio
    async def test_no_handler_still_initializes_and_continues(self) -> None:
        channel = relay_only_channel()
        message_ready = AsyncMock(return_value=None)
        channel.tac.on_message_ready(message_ready)

        await channel.handle_websocket(websocket(setup("CA_7"), dtmf("3"), PROMPT))

        message_ready.assert_awaited_once()
        assert_no_residual_state(channel, "CA_7")

    @pytest.mark.asyncio
    async def test_handler_error_goes_to_on_error_and_call_continues(self) -> None:
        channel = relay_only_channel()
        digits: list[str] = []

        async def handler(event: DtmfEvent) -> None:
            digits.append(event.digit)
            if event.digit == "1":
                raise RuntimeError("handler bug")

        channel.on_dtmf(handler)
        errors: list[tuple[Exception, dict[str, Any]]] = []
        channel.tac.on_error(lambda e, ctx: errors.append((e, ctx)))

        await channel.handle_websocket(websocket(setup("CA_8"), dtmf("1"), dtmf("2")))

        assert digits == ["1", "2"]
        assert len(errors) == 1
        assert str(errors[0][0]) == "handler bug"
        assert errors[0][1]["conversation_id"] == "CA_8"
        assert errors[0][1]["channel"] == channel.get_channel_name()
        assert_no_residual_state(channel, "CA_8")

    @pytest.mark.asyncio
    async def test_malformed_message_is_skipped(self) -> None:
        channel = relay_only_channel()
        recorder = Recorder(channel)
        channel.on_dtmf(recorder)

        logger = MagicMock()
        channel._provider.logger = logger  # type: ignore[attr-defined]

        await channel.handle_websocket(
            websocket(setup("CA_X"), {"type": "dtmf"}, {"type": "dtmf", "digit": 5}, dtmf("6"))
        )

        assert [e.digit for e in recorder.events] == ["6"]
        skipped = [
            call
            for call in logger.debug.call_args_list
            if call.args == ("Invalid or unrecognized WebSocket message, skipping",)
        ]
        assert [call.kwargs["validation_errors"] for call in skipped] == [
            [{"path": "digit", "message": "Field required"}],
            [{"path": "digit", "message": "Input should be a valid string"}],
        ]
        # pydantic's `input` (the raw value) is never logged.
        assert all("5" not in repr(call) for call in skipped)
        assert_no_residual_state(channel, "CA_X")

    @pytest.mark.asyncio
    async def test_digit_is_never_logged(self) -> None:
        channel = relay_only_channel()
        channel.on_dtmf(AsyncMock())
        logger = MagicMock()
        channel._provider.logger = logger  # type: ignore[attr-defined]

        await channel.handle_websocket(websocket(setup("CA_10"), dtmf("9")))

        for method in (logger.debug, logger.info, logger.warning, logger.error):
            for call in method.call_args_list:
                assert "9" not in repr(call), f"digit leaked into log: {call}"

    @pytest.mark.asyncio
    async def test_digit_is_never_logged_when_handler_raises(self) -> None:
        channel = relay_only_channel()

        async def handler(event: DtmfEvent) -> None:
            raise ValueError(f"unexpected key {event.digit}")

        channel.on_dtmf(handler)
        errors: list[tuple[Exception, dict[str, Any]]] = []
        channel.tac.on_error(lambda e, ctx: errors.append((e, ctx)))
        logger = MagicMock()
        channel._provider.logger = logger  # type: ignore[attr-defined]

        await channel.handle_websocket(websocket(setup("CA_ABC"), dtmf("7"), dtmf("8")))

        logged = [
            call
            for method in (
                logger.debug,
                logger.info,
                logger.warning,
                logger.error,
                logger.exception,
                logger.critical,
            )
            for call in method.call_args_list
        ]
        logger.error.assert_any_call(
            "Error in DTMF callback",
            conversation_id="CA_ABC",
            call_sid="CA_ABC",
            error_type="ValueError",
        )
        for call in logged:
            for digit in ("7", "8"):
                assert digit not in repr(call), f"digit leaked into log: {call}"
            assert not call.kwargs.get("exc_info"), f"traceback logged: {call}"
        # The original exception reaches on_error, without the raw message, and
        # the call carries on to the next keypress.
        assert [str(e) for e, _ in errors] == ["unexpected key 7", "unexpected key 8"]
        assert errors[0][1] == {
            "conversation_id": "CA_ABC",
            "channel": channel.get_channel_name(),
            "call_sid": "CA_ABC",
        }
        assert_no_residual_state(channel, "CA_ABC")

    @pytest.mark.asyncio
    async def test_keypress_does_not_cancel_in_flight_stream(self) -> None:
        """Twilio sends a separate `interrupt` for that when `interruptible`
        includes dtmf; a keypress alone leaves streaming alone."""

        async def cancels(*messages: dict[str, Any]) -> int:
            channel = relay_only_channel(session_manager=ThreadSafeSessionManager())
            channel.on_dtmf(AsyncMock())
            channel.tac.on_message_ready(AsyncMock(return_value=None))
            with patch.object(SessionState, "cancel_stream_task", new_callable=AsyncMock) as cancel:
                await channel.handle_websocket(websocket(setup("CA_11"), PROMPT, *messages))
            assert_no_residual_state(channel, "CA_11")
            return cancel.await_count

        # Same call with and without keypresses: the prompt and teardown
        # cancel either way, and the keypresses add nothing.
        assert await cancels(dtmf("0"), dtmf("0")) == await cancels()
