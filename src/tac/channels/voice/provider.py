"""``VoiceProvider``: the interface that lets ``VoiceChannel`` host more than
one kind of real-time media provider.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field
from twilio.twiml.voice_response import VoiceResponse

from tac.channels.websocket_protocol import WebSocketProtocol
from tac.core.config import CallEventKind, TACConfig
from tac.core.logging import _tac_bound_logger
from tac.models.memory import MemoryMode
from tac.models.outbound import InitiateVoiceConversationOptions, InitiateVoiceConversationResult
from tac.models.voice import TwiMLRequest, VoiceTwiMLOptions

if TYPE_CHECKING:
    from tac.channels.voice.channel import VoiceChannel

# SIP and Twilio Client calls address the agent with a URI, not a phone number,
# so `phone_numbers` can't vouch for them either way.
_NON_PHONE_ADDRESS_PREFIXES = ("sip:", "client:")


def is_unconfigured_dialed_number(dialed: str | None, phone_numbers: list[str]) -> bool:
    """Whether `dialed` is a phone number outside the configured `phone_numbers`."""
    if not dialed or dialed.lower().startswith(_NON_PHONE_ADDRESS_PREFIXES):
        return False
    return dialed not in phone_numbers


def reject_if_unconfigured_call(
    twiml_request: TwiMLRequest, phone_numbers: list[str]
) -> str | None:
    """Return ``<Reject/>`` TwiML for a call to a phone number outside ``phone_numbers``.

    Returns ``None`` when the call is allowed. SIP (``sip:``) and Twilio Client
    (``client:``) calls are never rejected. For hosts that build their own TwiML
    without a ``VoiceChannel``; reporting the rejection (``TAC.on_error``) is the
    caller's job.
    """
    if not is_unconfigured_dialed_number(twiml_request.to_number, phone_numbers):
        return None
    response = VoiceResponse()
    response.reject()
    return str(response)


class VoiceProvider:
    """Base class for a ``VoiceChannel``'s real-time media provider.

    Holds the owning ``channel`` (Calls API lifecycle, conversation
    bookkeeping, ``TAC``).
    """

    def __init__(self, channel: VoiceChannel) -> None:
        self.channel = channel
        self.logger = _tac_bound_logger(self.__class__.__module__, channel.tac._log_fields)

    @property
    def channel_name(self) -> str:
        """Channel name identifier, e.g. ``"VOICE"``.

        Returned by ``VoiceChannel.get_channel_name()`` and stamped onto every
        ``ConversationSession`` this provider creates.
        """
        return "VOICE"

    @property
    def provider_id(self) -> str:
        """Stable snake_case identifier for this provider.

        Reported on voice telemetry events so emissions from different
        transports are distinguishable. Built-in providers override it; a
        provider defined outside the SDK inherits ``"custom"``.
        """
        return "custom"

    @property
    def _conversation_closed_by_orchestrator(self) -> bool:
        """Whether a Conversation Orchestrator ``CLOSED`` webhook will end this
        provider's conversations.

        Decides who owns ``on_conversation_ended``. ``False`` (the default):
        no CO conversation exists, so ``VoiceChannel`` fires it itself at
        teardown. ``True``: only ``on_call_ended`` fires at teardown and the
        CLOSED webhook — which may reach another instance — does the rest.
        """
        return False

    async def handle_incoming_call(
        self,
        twiml_request: TwiMLRequest | None = None,
        *,
        host_twiml_options: VoiceTwiMLOptions | None = None,
    ) -> str:
        """Build the response for an inbound call. Default: not supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support inbound calls.")

    async def handle_twilio_provider_callback(
        self,
        payload_dict: dict[str, str],
    ) -> None:
        """Handle this provider's own out-of-band lifecycle webhook, if it has one.

        Not every provider has an equivalent — Twilio's ConversationRelay posts to
        ``<Connect action=...>`` when the session ends (``ConversationRelayProvider``
        uses this as a WebSocket-disconnect backup); Media Streams instead has its
        own independent ``statusCallback`` (``stream-started``/``stream-stopped``/
        ``stream-error``), which is purely informational and doesn't gate call flow.
        Default no-op for providers with nothing to do here.
        """
        return None

    async def handle_websocket(self, websocket: WebSocketProtocol) -> None:
        """Drive one WebSocket connection from accept to disconnect."""
        raise NotImplementedError(f"{type(self).__name__} does not support WebSocket connections.")

    async def initiate_outbound_conversation(
        self,
        options: InitiateVoiceConversationOptions,
    ) -> InitiateVoiceConversationResult:
        """Place an outbound call. Default: not supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support outbound calls.")

    async def send_response(
        self,
        conversation_id: str,
        response: str | AsyncGenerator[str | dict[str, Any], None],
        role: str | None = None,
    ) -> None:
        """Send a text response back through this provider's transport, if supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support send_response.")

    def get_websocket(self, conversation_id: str) -> WebSocketProtocol | None:
        """Return the Twilio-facing WebSocket for a conversation, if tracked."""
        return None

    def _apply_call_event_callbacks(self, call_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Set callback URLs on ``call_kwargs`` for every registered call-event handler.

        A URL is derived only when its handler is registered — an unwanted
        call-event URL would otherwise surface as silent 11200 alerts for a
        feature nobody asked for. If TAC isn't serving these routes, set the
        URLs explicitly via ``CallOptions`` (or
        ``ConversationRelayProviderConfig.default_call_options``, where available).
        """
        wiring: list[tuple[CallEventKind, str, Callable[..., Any] | None]] = [
            ("status", "status_callback", self.channel._on_call_status),
            ("amd", "async_amd_status_callback", self.channel._on_amd),
            ("recording", "recording_status_callback", self.channel._on_recording),
        ]
        for kind, param, handler in wiring:
            if handler is None:
                continue
            url = self.channel.tac.config.call_event_url(kind)
            if url is not None:
                call_kwargs.setdefault(param, url)
        return call_kwargs

    def _resolve_from_number(self, requested: str | None) -> str:
        """Resolve the outbound caller ID for a voice call.

        Validates `requested` against `config.phone_numbers`, defaulting to
        `config.phone_number` — see `BaseChannel._resolve_outbound_from`.
        """
        cfg = self.channel.tac.config
        return self.channel._resolve_outbound_from(
            requested, allowlist=cfg.phone_numbers, default=cfg.phone_number
        )


class VoiceProviderConfig(BaseModel):
    """Base configuration for a ``VoiceChannel``'s real-time media provider."""

    memory_mode: MemoryMode = Field(
        default="never", description="Memory retrieval mode for this channel"
    )

    def create_provider(self, channel: VoiceChannel, tac_config: TACConfig) -> VoiceProvider:
        """Build the ``VoiceProvider`` this config configures.

        Args:
            channel: The owning ``VoiceChannel``.
            tac_config: ``TACConfig`` — providers that talk TwiML need it to
                derive default URLs (``voice_public_domain`` etc.).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement create_provider() to be usable "
            "as a VoiceChannel config."
        )
