"""``ConversationRelayProvider``: the default ``VoiceProvider``.

Twilio ConversationRelay's managed setup/prompt/interrupt loop over one
WebSocket, with Twilio doing ASR/TTS.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from tac.channels.voice.conversation_relay.twiml import TwiMLBuilderConversationRelay
from tac.channels.voice.provider import VoiceProvider
from tac.channels.websocket_manager import WebSocketManager
from tac.channels.websocket_protocol import WebSocketDisconnectError, WebSocketProtocol
from tac.context.base import describe_error
from tac.core.analytics import track_event
from tac.core.config import TACConfig
from tac.models.conversation import ParticipantAddress, ParticipantRequest
from tac.models.outbound import (
    CallOptions,
    InitiateVoiceConversationOptions,
    InitiateVoiceConversationResult,
)
from tac.models.session import AuthorInfo
from tac.models.voice import (
    ConversationRelayCallbackPayload,
    DtmfEvent,
    DtmfMessage,
    InterruptMessage,
    PromptMessage,
    SetupMessage,
    TwiMLRequest,
    VoiceTwiMLOptions,
    VoiceTwiMLOptionsConversationRelay,
)
from tac.session import SessionState
from tac.utils.redaction import mask_phone, redact_twiml_parameters

if TYPE_CHECKING:
    from tac.channels.voice.channel import VoiceChannel
    from tac.channels.voice.conversation_relay.config import ConversationRelayProviderConfig

_POLL_ATTEMPTS = 10
_POLL_BASE_DELAY = 0.25
# Caps the exponential backoff so a higher _POLL_ATTEMPTS doesn't blow up the
# total wait time — total worst case is comfortably bounded (~11s of sleep)
# instead of growing exponentially with attempt count.
_POLL_MAX_DELAY = 1.5

# <Parameter> carrying a pre-created conversation ID to the WebSocket ``setup`` message.
_PRECREATED_CONVERSATION_PARAMETER = "tacConversationId"

# Limit on the whole conversation pre-create. Twilio waits about 15s for inbound
# TwiML, so a hung create must give up well before that and fall back, leaving
# time for the app's on_inbound_call_twiml customizer.
_PRE_CREATE_TIMEOUT_SECONDS = 5.0


class ConversationRelayProvider(VoiceProvider):
    """Twilio ConversationRelay: Twilio handles ASR/TTS and exchanges JSON
    ``setup``/``prompt``/``interrupt`` messages over one WebSocket.

    This is the default provider ``VoiceChannel`` builds when none is passed
    explicitly.
    """

    def __init__(
        self,
        channel: VoiceChannel,
        tac_config: TACConfig,
        config: ConversationRelayProviderConfig,
    ) -> None:
        super().__init__(channel)
        self.config = config
        self.session_manager = config.session_manager
        self._websocket_manager = WebSocketManager()
        self._twiml = TwiMLBuilderConversationRelay(tac_config, config)

    @property
    def channel_name(self) -> str:
        return "VOICE"

    @property
    def provider_id(self) -> str:
        return "conversation_relay"

    def _track_conversation_initialized(self, conv_id: str) -> None:
        """Report a conversation that is ready to exchange messages.

        Shared by both initialization paths — the Conversation Orchestrator
        lookup and the relay-only fallback — so each reports identically.
        """
        track_event(
            "Conversation Initialized",
            self.channel.tac.config.account_sid,
            channel="voice",
            conversation_id=conv_id,
            provider=self.provider_id,
            orchestrator_enabled=self.channel.tac.is_orchestrator_enabled(),
        )

    @property
    def _conversation_closed_by_orchestrator(self) -> bool:
        # ConversationRelay asks Conversation Orchestrator to create the
        # conversation whenever TAC is orchestrated; in relay-only mode there
        # is no CO conversation and nothing will ever close it for us.
        return self.channel.tac.is_orchestrator_enabled()

    @staticmethod
    def _is_outbound(setup_msg: SetupMessage) -> bool:
        """Whether TAC placed this call.

        TAC places outbound calls through the REST API, which Twilio reports as
        `outbound-api`. Every other direction is treated as inbound.
        """
        return setup_msg.direction == "outbound-api"

    @staticmethod
    def _customer_address(setup_msg: SetupMessage) -> str | None:
        """The customer's number for this call: the caller on inbound, the
        dialed number on outbound (the complement of `_agent_address`)."""
        if ConversationRelayProvider._is_outbound(setup_msg):
            return setup_msg.to_number
        return setup_msg.from_number

    @staticmethod
    def _agent_address(setup_msg: SetupMessage) -> str | None:
        """TAC's own number for this call: the dialed number on inbound, the
        caller ID on outbound (the complement of `_customer_address`)."""
        if ConversationRelayProvider._is_outbound(setup_msg):
            return setup_msg.from_number
        return setup_msg.to_number

    async def handle_incoming_call(
        self,
        twiml_request: TwiMLRequest | None = None,
        *,
        host_twiml_options: VoiceTwiMLOptions | None = None,
    ) -> str:
        """
        Generate TwiML response for incoming voice calls.

        ConversationRelay automatically handles conversation creation and participant
        management via the ``conversation_configuration`` parameter.

        The WebSocket URL and default session-cleanup action URL are derived
        from ``TACConfig.voice_public_domain`` + ``TACConfig.voice_websocket_path``
        / ``voice_action_path``.

        TwiML fields are merged per-field, highest precedence first:
          1. Output of the customizer registered via
             ``VoiceChannel.on_inbound_call_twiml(...)`` if configured
             and ``twiml_request`` is given. (Application-owned.)
          2. ``ConversationRelayProviderConfig.default_twiml_options`` — per-channel defaults.
          3. ``host_twiml_options`` — per-call transport facts supplied by the
             host (the code owning the route), e.g. a per-call ``websocket_url``
             with an affinity token.
          4. TAC defaults: a fixed default ``welcome_greeting``,
             ``conversation_configuration`` from ``TACConfig``,
             ``action_url`` resolved via Studio handoff (when
             ``studio_handoff_flow_sid`` is configured), else derived from
             ``TACConfig.voice_public_domain`` + ``voice_action_path``, and the
             ``websocket_url`` derived from ``TACConfig.voice_public_domain`` +
             ``voice_websocket_path``.

        Fields not set at a layer fall through to lower layers. Lists
        (``languages``) and nested models (``custom_parameters``) replace
        wholesale when set at a higher-priority layer. ``websocket_url`` falls
        back to the ``TACConfig``-derived URL if unset at every layer.

        The two arguments are complementary, not alternatives — a custom host
        typically passes both on the same call: ``twiml_request`` carries the
        inbound call's data (so the application's customizer can run), and
        ``host_twiml_options`` carries the host's own per-call overrides.

        Args:
            twiml_request: The incoming Twilio voice webhook, parsed into a
                framework-neutral form (From, To, CallSid, CallerCountry, …).
                Supplied by Twilio; forwarded to the ``on_inbound_call_twiml``
                customizer so the application can produce per-call overrides.
            host_twiml_options: Per-call TwiML overrides supplied by the *host*
                (the code owning the route — e.g. a custom server), for
                transport facts the SDK can't derive, such as a per-call
                ``websocket_url`` with an affinity token. Layered below
                ``default_twiml_options`` and the application customizer, so a
                developer's explicit settings still win.

        Returns:
            TwiML XML string for call connection.
        """
        if host_twiml_options is not None and not isinstance(
            host_twiml_options, VoiceTwiMLOptionsConversationRelay
        ):
            raise TypeError(
                "ConversationRelayProvider.handle_incoming_call requires host_twiml_options "
                f"to be a VoiceTwiMLOptionsConversationRelay, got "
                f"{type(host_twiml_options).__name__}"
            )

        customized: VoiceTwiMLOptionsConversationRelay | None = None
        if self.channel._on_inbound_call_twiml is not None and twiml_request is not None:
            result = await self.channel._on_inbound_call_twiml(twiml_request)
            if not isinstance(result, VoiceTwiMLOptionsConversationRelay):
                raise TypeError(
                    "ConversationRelayProvider.handle_incoming_call requires the "
                    "on_inbound_call_twiml customizer to return a "
                    f"VoiceTwiMLOptionsConversationRelay, got {type(result).__name__}"
                )
            customized = result

        resolved = self._twiml.resolve_options(host_twiml_options, customized)
        if twiml_request is not None:
            resolved = await self._with_pre_created_conversation(
                resolved,
                twiml_request.call_sid,
                twiml_request.from_number,
                twiml_request.to_number,
            )
        return self._twiml.build_resolved("handle_incoming_call", resolved)

    async def _with_pre_created_conversation(
        self,
        resolved: VoiceTwiMLOptionsConversationRelay,
        call_sid: str | None,
        customer_address: str | None,
        agent_address: str | None,
    ) -> VoiceTwiMLOptionsConversationRelay:
        """Pre-create the call's conversation and route the TwiML to it by
        ``conversation_id``, appending ``tacConversationId`` to the resolved
        ``custom_parameters``.

        Skipped, returning ``resolved`` unchanged, when the options already
        select a conversation or use a ``conversation_configuration`` other
        than TAC's: the conversation would be created under TAC's
        configuration, so ConversationRelay creates it from the selected one
        instead."""
        if (
            resolved.conversation_id
            or resolved.conversation_configuration is None
            or resolved.conversation_configuration
            != self.channel.tac.config.conversation_configuration_id
        ):
            return resolved

        conversation_id = await self._pre_create_conversation(
            call_sid, customer_address, agent_address
        )
        if not conversation_id:
            return resolved

        existing = resolved.custom_parameters
        if isinstance(existing, BaseModel):
            existing = existing.model_dump(by_alias=True, exclude_none=True)
        routed = resolved.model_copy()
        routed.conversation_id = conversation_id
        routed.custom_parameters = {
            **(existing or {}),
            _PRECREATED_CONVERSATION_PARAMETER: conversation_id,
        }
        return routed

    async def _pre_create_conversation(
        self,
        call_sid: str | None,
        customer_address: str | None,
        agent_address: str | None,
    ) -> str | None:
        """Create (or reuse, on a 409) the conversation for a call before its
        TwiML is returned, so ConversationRelay routes to it instead of creating
        one on the first communication. Returns None outside orchestrated mode,
        on failure, or after ``_PRE_CREATE_TIMEOUT_SECONDS`` (the request is
        cancelled), leaving ConversationRelay to create it."""
        client = self.channel.tac.conversation_orchestrator_client
        if (
            not self.channel.tac.is_orchestrator_enabled()
            or client is None
            or not customer_address
            or not agent_address
        ):
            return None

        try:
            conv_id, reused = await asyncio.wait_for(
                client.create_or_reuse_conversation(
                    [
                        ParticipantRequest(
                            type="CUSTOMER",
                            addresses=[
                                ParticipantAddress(channel="VOICE", address=customer_address)
                            ],
                        ),
                        ParticipantRequest(
                            type="AI_AGENT",
                            addresses=[ParticipantAddress(channel="VOICE", address=agent_address)],
                        ),
                    ]
                ),
                timeout=_PRE_CREATE_TIMEOUT_SECONDS,
            )
        except Exception as e:
            self.logger.warning(
                "Voice conversation pre-create failed, ConversationRelay will create it "
                "on the first communication",
                call_sid=call_sid,
                error=describe_error(e),
                timed_out=isinstance(e, asyncio.TimeoutError),
            )
            return None
        self.logger.debug(
            "Pre-created voice conversation",
            call_sid=call_sid,
            conversation_id=conv_id,
            reused=reused,
        )
        return conv_id

    async def handle_twilio_provider_callback(
        self,
        payload_dict: dict[str, str],
    ) -> None:
        """Handle ConversationRelay callback webhook from Twilio.

        In relay-only mode, this is a secondary mechanism for cleaning up
        conversation state when a call ends (the primary mechanism is websocket
        disconnect). In orchestrated mode, conversation lifecycle is managed by
        CO webhooks, so this is a no-op.

        Args:
            payload_dict: Raw form data dict from the webhook request.
        """
        try:
            payload = ConversationRelayCallbackPayload(**payload_dict)
        except ValidationError:
            self.logger.warning(
                "Invalid ConversationRelay callback payload, ignoring",
                payload_keys=list(payload_dict.keys()),
            )
            return

        if payload.account_sid != self.channel.tac.config.account_sid:
            self.logger.warning(
                "ConversationRelay callback account_sid mismatch, ignoring",
                expected=self.channel.tac.config.account_sid,
                received=payload.account_sid,
            )
            return

        self.logger.debug(
            "ConversationRelay callback received",
            call_sid=payload.call_sid,
            call_status=payload.call_status,
        )

        if payload.call_status == "completed" and not self.channel.tac.is_orchestrator_enabled():
            # Relay-only: conv_id == call_sid. No-ops when the WebSocket
            # teardown already released the session, which is the usual case.
            await self.channel._release_session(payload.call_sid)

    async def _initialize_orchestrated_conversation(
        self,
        call_sid: str,
        setup_msg: SetupMessage,
        websocket: WebSocketProtocol,
    ) -> tuple[str, SessionState | None]:
        """Poll CO for the conversation created by ConversationRelay, resolve
        the customer participant, and initialize the local session."""
        conversation_orchestrator_client = self.channel.tac.conversation_orchestrator_client
        if conversation_orchestrator_client is None:
            raise RuntimeError(
                "_initialize_orchestrated_conversation called without Conversation Orchestrator"
            )

        conversations: list[Any] = []
        for attempt in range(_POLL_ATTEMPTS):
            conversations = await conversation_orchestrator_client.list_conversations(
                channel_id=call_sid,
                status=["ACTIVE"],
            )
            if len(conversations) == 1:
                break
            if attempt < _POLL_ATTEMPTS - 1:
                self.logger.debug(
                    "Conversation not ready yet, polling again",
                    call_sid=call_sid,
                    attempt=attempt + 1,
                    found=len(conversations),
                )
                await asyncio.sleep(min(_POLL_BASE_DELAY * (2**attempt), _POLL_MAX_DELAY))

        if len(conversations) != 1:
            raise RuntimeError(
                f"Expected exactly 1 conversation for "
                f"call_sid {call_sid}, but found "
                f"{len(conversations)} after "
                f"{_POLL_ATTEMPTS} attempts."
            )

        return await self._register_conversation(
            conversations[0].id, call_sid, setup_msg, websocket
        )

    async def _register_conversation(
        self,
        conv_id: str,
        call_sid: str,
        setup_msg: SetupMessage,
        websocket: WebSocketProtocol,
    ) -> tuple[str, SessionState | None]:
        """Register the local session and WebSocket for a known orchestrated
        conversation, reading the caller's address and profile from its
        participants."""
        conversation_orchestrator_client = self.channel.tac.conversation_orchestrator_client
        if conversation_orchestrator_client is None:
            raise RuntimeError("_register_conversation called without Conversation Orchestrator")

        participants = await conversation_orchestrator_client.list_participants(conv_id)

        # A conversation grouped across channels may list another channel's
        # customer first; the caller is the CUSTOMER on VOICE.
        customer_participant = next(
            (
                p
                for p in participants
                if p.type == "CUSTOMER" and any(a.channel == "VOICE" for a in p.addresses)
            ),
            None,
        )
        customer_address = (
            next(
                (a.address for a in customer_participant.addresses if a.channel == "VOICE"),
                None,
            )
            if customer_participant and customer_participant.addresses
            else None
        )
        profile_lookup_address = customer_address or self._customer_address(setup_msg)
        profile_id = customer_participant.profile_id if customer_participant else None

        # Resolve the agent participant so ai_agent_info is populated on the
        # session, matching the messaging channels. The agent is the participant
        # that owns TAC's address on the VOICE channel and has an agent type. A
        # HUMAN_AGENT added by a redirected/escalated call is NOT TAC and is not
        # adopted here.
        #
        # TAC's address for THIS call is the dialed number from the setup
        # message, not blindly the default `phone_number` — a call may have
        # come in on any number in the configured allowlist. Fall back to the
        # default (guaranteed non-None: VoiceChannel requires at least one of
        # phone_number/phone_numbers and TACConfig back-fills the default)
        # if the dialed number is missing or not one of ours.
        cfg = self.channel.tac.config
        dialed = self._agent_address(setup_msg)
        if dialed is not None and dialed not in cfg.phone_numbers:
            self.logger.warning(
                "Inbound call to a number not in the configured set; using default",
                dialed=mask_phone(dialed),
            )
            dialed = None
        agent_number = dialed or cfg.phone_number
        agent_participant = (
            self.channel._find_agent_participant(participants, "VOICE", agent_number)
            if agent_number is not None
            else None
        )
        agent_address = (
            next(
                (a.address for a in agent_participant.addresses if a.channel == "VOICE"),
                None,
            )
            if agent_participant and agent_participant.addresses
            else None
        )

        self._websocket_manager.add_websocket(conv_id, websocket)
        session = self.channel._start_conversation(conv_id, profile_id)
        # In orchestrator mode conv_id is the Orchestrator conversation id, so
        # record the CallSid so out-of-band call webhooks can reach this session
        # (resolved via get_conversation_session_by_call_sid).
        session.call_sid = call_sid

        session_state = None
        if self.session_manager is not None:
            session_state = self.session_manager.get_or_create_session(conv_id)

        if profile_lookup_address:
            session.author_info = AuthorInfo(address=profile_lookup_address)

        if agent_participant:
            # agent_participant is only ever resolved when agent_number is not
            # None (see the guarded _find_agent_participant call above).
            assert agent_number is not None
            # Fall back to the number we matched on — the participant owns it
            # by definition, so it's a meaningful address even in the unlikely
            # case it carries no explicit VOICE address.
            session.ai_agent_info = AuthorInfo(
                address=agent_address or agent_number,
                participant_id=agent_participant.id,
            )

        self._track_conversation_initialized(conv_id)

        return conv_id, session_state

    async def handle_websocket(self, websocket: WebSocketProtocol) -> None:
        """
        Handle voice streaming WebSocket connection lifecycle.

        This method manages the entire websocket connection:
        - Accepts the connection
        - Processes incoming messages
        - Tracks and cancels in-flight tasks (if session_manager provided)
        - Cleans up on disconnect

        Args:
            websocket: Any WebSocket implementation satisfying WebSocketProtocol
        """
        await websocket.accept()
        self.logger.debug("WebSocket connection established")

        conv_id: str | None = None
        session_state = None
        # This call's background CO conversation lookup task (kicked off
        # below on "setup"), consumed and reset to None on the first
        # "prompt" or "dtmf". Still non-None in `finally` means the call ended
        # before either arrived.
        init_task: asyncio.Task[tuple[str, SessionState | None]] | None = None

        try:
            # First message should be 'setup'
            data = await websocket.receive_json()
            if data.get("type") == "setup":
                setup_msg = SetupMessage(**data)
                call_sid = setup_msg.call_sid

                # Start initialization now, in the background, so it overlaps
                # the wait for the caller's first utterance instead of delaying
                # the first prompt. A pre-created conversation is registered by
                # id; otherwise poll by call SID for the call's conversation.
                if call_sid and self.channel.tac.is_orchestrator_enabled():
                    pre_created_id = (setup_msg.custom_parameters or {}).get(
                        _PRECREATED_CONVERSATION_PARAMETER
                    )
                    init_task = asyncio.create_task(
                        self._register_conversation(pre_created_id, call_sid, setup_msg, websocket)
                        if isinstance(pre_created_id, str) and pre_created_id
                        else self._initialize_orchestrated_conversation(
                            call_sid, setup_msg, websocket
                        )
                    )

                # Set when the background lookup failed on a keypress, which
                # swallows it; a later prompt re-raises it instead of falling
                # through to the relay-only branch below.
                init_error: Exception | None = None

                async def ensure_conversation() -> None:
                    """Resolve this call's conversation on the first message needing one.

                    Shared by "prompt" and "dtmf": a caller can press a key
                    before ever speaking, and until the session and WebSocket
                    are registered a handler has nothing to respond on.
                    """
                    nonlocal conv_id, session_state, init_task, init_error
                    if conv_id or not call_sid:
                        return
                    if init_error is not None:
                        raise init_error
                    if init_task is not None:
                        # Clear before awaiting so a failure here doesn't
                        # leave `finally` re-awaiting (and re-logging) this
                        # same task. If still polling, this just waits it
                        # out. (None here only means relay-only mode — see
                        # "setup".)
                        task_to_await = init_task
                        init_task = None
                        try:
                            conv_id, session_state = await task_to_await
                        except Exception as e:
                            init_error = e
                            raise
                        return

                    conv_id = call_sid
                    self._websocket_manager.add_websocket(conv_id, websocket)
                    session = self.channel._start_conversation(conv_id, profile_id=None)
                    # Relay-only: conv_id == call_sid.
                    session.call_sid = call_sid

                    customer = self._customer_address(setup_msg)
                    if customer:
                        session.author_info = AuthorInfo(address=customer)

                    if self.session_manager is not None:
                        session_state = self.session_manager.get_or_create_session(conv_id)

                    self._track_conversation_initialized(conv_id)

                # Process all subsequent messages
                while True:
                    data = await websocket.receive_json()
                    msg_type = data.get("type")

                    if msg_type == "prompt":
                        await ensure_conversation()

                        if conv_id:
                            await self._handle_prompt_async(conv_id, data, session_state)
                        else:
                            self.logger.warning("Received prompt before conversation initialized")
                    elif msg_type == "interrupt":
                        if conv_id:
                            await self._handle_interrupt_async(conv_id, data, session_state)
                        else:
                            self.logger.warning(
                                "Received interrupt before conversation initialized"
                            )
                    elif msg_type == "dtmf":
                        # Unlike a prompt, an init failure here is logged, not
                        # raised: the digit is still worth delivering, just
                        # without a conversation.
                        try:
                            await ensure_conversation()
                        except Exception as e:
                            self.logger.warning(
                                "Conversation initialization failed on DTMF keypress, "
                                "delivering digit without a conversation",
                                call_sid=call_sid,
                                error=describe_error(e),
                            )
                        await self._handle_dtmf(conv_id, call_sid, data)
                    else:
                        self.logger.debug(f"Skip message type received: {msg_type}")
            else:
                self.logger.warning("First message was not 'setup'. Closing connection.")
                await websocket.close()
                return
        except WebSocketDisconnectError:
            self.logger.info("WebSocket connection closed", conversation_id=conv_id)
        except Exception as e:
            self.logger.error(f"WebSocket error: {str(e)}")
        finally:
            cancelled_error: asyncio.CancelledError | None = None
            we_cancelled_it = False
            if init_task is not None:
                # Call ended before any prompt or keypress arrived, so the
                # background lookup was never awaited.
                if not init_task.done():
                    init_task.cancel()
                    we_cancelled_it = True
                result: tuple[str, SessionState | None] | None
                try:
                    result = await init_task
                except asyncio.CancelledError as e:
                    # Defer re-raise decision until after cleanup below;
                    # we_cancelled_it (not init_task.cancelled(), which can't
                    # tell the two apart) decides whether to.
                    cancelled_error = e
                    result = None
                except Exception as e:
                    # No prompt or keypress claimed the lookup to surface this
                    # failure, so log it here instead.
                    self.logger.error(
                        f"Background CO conversation lookup failed: {e}",
                        call_sid=call_sid,
                    )
                    result = None
                if result is not None and conv_id is None:
                    # The lookup already registered the session/websocket
                    # before anyone claimed conv_id — adopt it so it's
                    # cleaned up instead of leaked.
                    conv_id = result[0]
            if conv_id:
                self.logger.debug("Cleanup - removing WebSocket", conversation_id=conv_id)
                await self._cleanup_connection(conv_id)
            if cancelled_error is not None and not we_cancelled_it:
                # A real external cancellation, not the one we caused above —
                # propagate it now that cleanup ran.
                raise cancelled_error

    def _merge_call_options(self, per_call: CallOptions | None) -> CallOptions | None:
        """Overlay ``per_call`` onto ``ConversationRelayProviderConfig.default_call_options``.

        Per-field via ``model_fields_set``, same as ``_overlay_fields`` does for
        VoiceTwiMLOptionsConversationRelay. The merged result is re-validated so a combination only
        reachable by layering — per-call clearing ``machine_detection`` while the
        default set ``async_amd`` — still fails instead of reaching Twilio.
        """
        default = self.config.default_call_options
        if default is None or per_call is None:
            return per_call or default

        merged = default.model_dump(by_alias=True, exclude_none=True)
        # model_fields_set covers extras too, since CallOptions allows them.
        for field in per_call.model_fields_set:
            merged[field] = getattr(per_call, field)
        return CallOptions(**merged)

    def _build_call_kwargs(self, call_options: CallOptions | None) -> dict[str, Any]:
        """Build the extra kwargs for ``client.calls.create``.

        Layers, highest precedence first: this call's ``call_options``,
        ``ConversationRelayProviderConfig.default_call_options``, then callback URLs derived
        from ``voice_public_domain`` + ``voice_call_event_path``.
        """
        merged = self._merge_call_options(call_options)
        call_kwargs = merged.to_call_kwargs() if merged else {}
        return self._apply_call_event_callbacks(call_kwargs)

    async def initiate_outbound_conversation(
        self,
        options: InitiateVoiceConversationOptions,
    ) -> InitiateVoiceConversationResult:
        """Initiate an outbound voice conversation.

        Places an outbound call with inline TwiML that connects to ConversationRelay.
        The conversationConfiguration attribute tells CO to create and manage the
        conversation during passive hydration. The session is initialized lazily
        on the first prompt when the conversation is discovered by callSid.

        TwiML fields are merged per-field, highest precedence first:
          1. ``options.twiml_options`` — per-call overrides
          2. ``ConversationRelayProviderConfig.default_twiml_options`` — channel-wide defaults
          3. TAC defaults: welcome greeting, ``conversation_configuration``
             from ``TACConfig``, and ``action_url`` from Studio handoff (if
             configured), else derived from ``TACConfig.voice_public_domain``
             + ``voice_action_path``.

        Fields not set at a layer fall through to lower layers. Lists
        (``languages``) and nested models (``custom_parameters``) replace
        wholesale when set at a higher-priority layer.

        The WebSocket URL is derived from ``TACConfig.voice_public_domain`` +
        ``TACConfig.voice_websocket_path``, unless overridden per-call via
        ``options.websocket_url``.
        """
        twiml_options = options.twiml_options
        if twiml_options is not None and not isinstance(
            twiml_options, VoiceTwiMLOptionsConversationRelay
        ):
            raise TypeError(
                "ConversationRelayProvider.initiate_outbound_conversation requires "
                "options.twiml_options to be a VoiceTwiMLOptionsConversationRelay, got "
                f"{type(twiml_options).__name__}"
            )

        from_number = self._resolve_from_number(options.from_)

        self.logger.info(
            "Initiating outbound voice conversation",
            to=mask_phone(options.to),
            from_number=mask_phone(from_number),
        )

        # Outbound has no inbound customizer and no server layer; the per-call
        # override is options.twiml_options. ``options.websocket_url`` is the
        # dedicated per-call override and wins over any websocket_url that came
        # through the layered merge; both fall back to the TACConfig-derived URL.
        resolved = await self._with_pre_created_conversation(
            self._twiml.resolve_options(None, twiml_options), None, options.to, from_number
        )
        twiml_xml = self._twiml.build_resolved(
            "initiate_outbound_conversation", resolved, websocket_url=options.websocket_url
        )

        call_kwargs = self._build_call_kwargs(options.call_options)

        try:
            # The inline TwiML handed to Twilio, useful for debugging the
            # <Connect action> handoff target. custom_parameters values are
            # masked — they're arbitrary developer data (profile IDs, caller
            # names), unlike the WS/action URLs and conversation config.
            self.logger.debug(
                "Outbound call TwiML",
                twiml=redact_twiml_parameters(twiml_xml),
                to=mask_phone(options.to),
            )

            client = self.channel._get_twilio_client()
            call = await asyncio.to_thread(
                client.calls.create,
                to=options.to,
                from_=from_number,
                twiml=twiml_xml,
                **call_kwargs,
            )

            self.logger.info(
                "Outbound voice call placed",
                call_sid=call.sid,
                to=mask_phone(options.to),
            )

            return InitiateVoiceConversationResult(call_sid=call.sid)

        except Exception as e:
            self.logger.error(
                "Failed to initiate outbound call",
                to=mask_phone(options.to),
                error=str(e),
                exc_info=True,
            )
            raise

    async def _handle_prompt_async(
        self,
        conv_id: str,
        data: dict[str, Any],
        session_state: SessionState | None,
    ) -> None:
        """
        Handle prompt message asynchronously with task tracking.

        Args:
            conv_id: Conversation ID
            data: Raw message data
            session_state: Session state object (if session_manager provided)
        """
        try:
            # A partial prompt (last: false) isn't a turn.
            if data.get("last", True) is not False:
                prompt_msg = PromptMessage(**data)
                conv_id = prompt_msg.conversation_id or conv_id

                # Cancel previous stream task if session manager is enabled
                if session_state:
                    await session_state.cancel_stream_task()

                    # Create new task using unified flow (memory retrieval + callback)
                    session_state.stream_task = asyncio.create_task(
                        self._handle_prompt(conv_id, prompt_msg)
                    )
                    # Yield to event loop to let task start
                    await asyncio.sleep(0)
                else:
                    await self._handle_prompt(conv_id, prompt_msg)
        except Exception as e:
            self.logger.error(f"Failed to handle prompt: {str(e)}")

    async def _handle_interrupt_async(
        self,
        conv_id: str,
        data: dict[str, Any],
        session_state: SessionState | None,
    ) -> None:
        """
        Handle interrupt message asynchronously with task cancellation.

        Args:
            conv_id: Conversation ID
            data: Raw message data
            session_state: Session state object (if session_manager provided)
        """
        try:
            interrupt_msg = InterruptMessage(**data)
            conv_id = interrupt_msg.conversation_id or conv_id

            # Cancel in-flight stream task if session manager is enabled
            if session_state:
                await session_state.cancel_stream_task()

                # Send acknowledgment to Twilio after cancelling
                websocket = self._websocket_manager.get_websocket(conv_id)
                if websocket:
                    try:
                        await websocket.send_text(
                            json.dumps({"type": "text", "token": "", "last": True})
                        )
                    except (WebSocketDisconnectError, RuntimeError):
                        self.logger.debug(
                            f"WebSocket closed before sending interrupt acknowledgment "
                            f"for {conv_id}."
                        )

            # Call the interrupt handler
            self._handle_interrupt(conv_id, interrupt_msg)
        except Exception as e:
            self.logger.error(f"Failed to handle interrupt: {str(e)}")

    async def _handle_dtmf(
        self,
        conv_id: str | None,
        call_sid: str | None,
        data: dict[str, Any],
    ) -> None:
        """Deliver one caller keypress to the `on_dtmf` handler.

        Never logs the digit: callers type account numbers and PINs on the
        keypad, and nothing downstream scrubs it. Handler exceptions are logged
        and passed to `TAC.on_error` so one bad keypress doesn't end the call.
        """
        try:
            dtmf_msg = DtmfMessage(**data)
        except ValidationError as e:
            # Only each error's location and message: pydantic's `input` would
            # carry the raw value.
            self.logger.debug(
                "Invalid or unrecognized WebSocket message, skipping",
                validation_errors=[
                    {"path": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
                    for err in e.errors()
                ],
            )
            return

        self.logger.debug("DTMF keypress", conversation_id=conv_id, call_sid=call_sid)

        handler = self.channel._on_dtmf
        if handler is None:
            return

        session = self.channel._conversations.get(conv_id) if conv_id else None
        event = DtmfEvent(
            conversation_id=conv_id,
            call_sid=call_sid,
            digit=dtmf_msg.digit,
            session=session,
        )
        try:
            await handler(event)
        except Exception as e:
            # Log only the exception type: its message and traceback can carry
            # the digit (e.g. `ValueError(event.digit)`). `on_error` still gets
            # the original exception.
            self.logger.error(
                "Error in DTMF callback",
                conversation_id=conv_id,
                call_sid=call_sid,
                error_type=type(e).__name__,
            )
            await self.channel.tac.trigger_error(
                e,
                {
                    "conversation_id": conv_id,
                    "channel": self.channel.get_channel_name(),
                    "call_sid": call_sid,
                },
            )

    async def send_response(
        self,
        conversation_id: str,
        response: str | AsyncGenerator[str | dict[str, Any], None],
        role: str | None = None,
    ) -> None:
        """
        Send voice response through the websocket connection for this conversation.

        Supports both simple string responses and streaming async generators.

        Args:
            conversation_id: Conversation ID
            response: Response text (string) or async generator for streaming
            role: Optional message role (not used in this implementation, but kept
                  for API consistency with BaseChannel interface)
        """
        # Validate response type before processing
        if not isinstance(response, (str, AsyncGenerator)):
            raise TypeError("Voice channel requires string or async generator for response")

        # Get WebSocket from manager
        websocket = self._websocket_manager.get_websocket(conversation_id)
        if not websocket:
            self.logger.error("No websocket connection", conversation_id=conversation_id)
            return

        full_response = ""
        # Set only once a terminal send has been acknowledged, so the four
        # ways a send can fall short — a socket that dies mid-stream, a final
        # marker that never lands, an empty stream, an empty string — are not
        # reported as a delivered response.
        delivered = False

        try:
            # Check if response is an async generator (streaming)
            if isinstance(response, AsyncGenerator):
                # Streaming response
                json_template = {"type": "text", "token": "", "last": False}
                closed = False
                response_gen: AsyncGenerator[str | dict[str, Any], None] = response

                try:
                    async for chunk in response_gen:
                        # Handle different chunk types (plain text or dict with metadata)
                        if isinstance(chunk, dict):
                            if "output" in chunk:
                                token = chunk["output"]
                            else:
                                token = str(chunk)
                        else:
                            token = chunk

                        full_response += token
                        json_template["token"] = token

                        try:
                            await websocket.send_text(json.dumps(json_template))
                        except (WebSocketDisconnectError, RuntimeError):
                            self.logger.info(
                                "WebSocket closed during streaming",
                                conversation_id=conversation_id,
                            )
                            closed = True
                            break

                    # Send final message marker
                    if not closed:
                        try:
                            await websocket.send_text(
                                json.dumps({"type": "text", "token": "", "last": True})
                            )
                            delivered = bool(full_response)
                        except (WebSocketDisconnectError, RuntimeError):
                            self.logger.info(
                                "WebSocket closed before sending final marker",
                                conversation_id=conversation_id,
                            )
                except asyncio.CancelledError:
                    # Let Python's async generator cleanup handle closing the generator
                    raise
            else:
                await websocket.send_text(
                    json.dumps({"type": "text", "token": response, "last": True})
                )
                delivered = bool(response)

            # If a handoff is pending, send the WS "end" message now that the
            # LLM's final response has been delivered to the caller.
            if conversation_id in self.channel._conversations:
                session = self.channel._conversations[conversation_id]
                if session.pending_handoff_data is not None:
                    try:
                        await websocket.send_text(
                            session.pending_handoff_data.model_dump_json(by_alias=True)
                        )
                        session.pending_handoff_data = None
                    except (WebSocketDisconnectError, RuntimeError):
                        self.logger.warning(
                            "WebSocket closed before sending handoff end message; "
                            "caller will not be transferred",
                            conversation_id=conversation_id,
                        )

            # Tracked here rather than in `VoiceChannel.send_response` because
            # a reply produced by the message-ready callback is auto-sent
            # straight through this method, never through the channel.
            if delivered:
                track_event(
                    "Response Sent",
                    self.channel.tac.config.account_sid,
                    channel="voice",
                    conversation_id=conversation_id,
                    response_type="full" if isinstance(response, str) else "streaming",
                    provider=self.provider_id,
                    orchestrator_enabled=self.channel.tac.is_orchestrator_enabled(),
                )

        except asyncio.CancelledError:
            # Re-raise to propagate cancellation up the call stack.
            # Partial responses from interrupted streams are NOT saved to
            # Conversation Orchestrator. Incomplete responses shouldn't be
            # part of conversation history.
            raise
        except (WebSocketDisconnectError, RuntimeError):
            self.logger.info(
                "WebSocket closed before sending response", conversation_id=conversation_id
            )
        except Exception as e:
            self.logger.error(
                f"Error sending response: {e}", conversation_id=conversation_id, exc_info=True
            )

    def get_websocket(self, conversation_id: str) -> WebSocketProtocol | None:
        """
        Get the WebSocket connection for a specific conversation.

        Args:
            conversation_id: Conversation ID

        Returns:
            WebSocket connection if exists, None otherwise
        """
        return self._websocket_manager.get_websocket(conversation_id)

    async def _handle_prompt(self, conv_id: str, message: PromptMessage) -> None:
        """
        Handle incoming voice prompt (user speech).

        Args:
            conv_id: Conversation ID
            message: Parsed PromptMessage containing user's transcribed speech
        """
        if conv_id not in self.channel._conversations:
            self.logger.error(
                f"Received prompt for unknown conversation {conv_id}. "
                "Conversation should be initialized on first prompt.",
                conversation_id=conv_id,
            )
            return

        message_body = message.voice_prompt or ""
        session = self.channel._conversations[conv_id]

        # Retrieve memory if memory_mode is enabled and Twilio Memory is configured
        memory_response = await self.channel._retrieve_memory_if_enabled(
            session, message_body, conv_id
        )

        # Trigger message ready callback
        try:
            response = await self.channel.tac.trigger_message_ready(
                message_body, session, memory_response
            )
            # Auto-send if callback returned a string (None = manual send_response flow)
            if response is not None:
                await self.send_response(conv_id, response, role="assistant")
        except Exception as e:
            self.logger.error(
                "Error in message ready callback",
                conversation_id=conv_id,
                error=str(e),
                exc_info=True,
            )

    def _handle_interrupt(self, conv_id: str, message: InterruptMessage) -> None:
        """
        Handle interrupt message when user interrupts the agent.

        Note: Task cancellation is handled by the async wrapper (_handle_interrupt_async)
        when called from the WebSocket message handler. This method only triggers the
        TAC interrupt callback.

        Args:
            conv_id: Conversation ID
            message: Parsed InterruptMessage with interruption details
        """
        # Trigger interrupt callback if conversation exists
        if conv_id in self.channel._conversations:
            session = self.channel._conversations[conv_id]

            # Before the callback, not after: `trigger_interrupt` does not
            # guard a synchronous callback, so a raising one would otherwise
            # erase the record of an interrupt that really happened.
            # ConversationRelay doesn't always report the duration; None is
            # dropped rather than sent as a null.
            track_event(
                "Voice Interrupt",
                self.channel.tac.config.account_sid,
                channel="voice",
                conversation_id=conv_id,
                duration_until_interrupt_ms=message.duration_until_interrupt_ms,
                provider=self.provider_id,
                orchestrator_enabled=self.channel.tac.is_orchestrator_enabled(),
            )

            self.channel.tac.trigger_interrupt(session, message)
        else:
            self.logger.warning(
                f"Received interrupt for unknown conversation {conv_id}, skipping callback"
            )

    async def _cleanup_connection(self, conv_id: str) -> None:
        """
        Clean up WebSocket and session resources when the connection closes.

        Runs unconditionally — the call is over in every mode once its socket
        is gone, so nothing local is kept waiting for a Conversation
        Orchestrator webhook that may land on a different instance.
        ``_release_session`` fires ``on_call_ended`` here and defers
        ``on_conversation_ended`` to CO's CLOSED webhook when orchestrated.

        Idempotent: a second run for a call already torn down does nothing.

        Args:
            conv_id: Conversation ID
        """
        if (
            not self._websocket_manager.has_websocket(conv_id)
            and not (self.session_manager is not None and self.session_manager.has_session(conv_id))
            and conv_id not in self.channel._conversations
        ):
            return

        # Remove WebSocket from manager
        if self._websocket_manager.has_websocket(conv_id):
            self._websocket_manager.remove_websocket(conv_id)

        # Cancel running stream task and cleanup session if session manager is enabled
        if self.session_manager is not None and self.session_manager.has_session(conv_id):
            session_state = self.session_manager.get_or_create_session(conv_id)
            # Cancel any running task (user hung up, no point continuing)
            await session_state.cancel_stream_task()
            self.session_manager.remove_session(conv_id)

        # Before the release below, so Websocket Disconnected always
        # precedes any Conversation Ended that teardown reports (relay-only).
        track_event(
            "Websocket Disconnected",
            self.channel.tac.config.account_sid,
            channel="voice",
            conversation_id=conv_id,
            provider=self.provider_id,
            orchestrator_enabled=self.channel.tac.is_orchestrator_enabled(),
        )

        await self.channel._release_session(conv_id)

        self.logger.debug(
            "Cleaned up WebSocket and session resources",
            conversation_id=conv_id,
        )
