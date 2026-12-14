import asyncio
import functools
import inspect
from collections.abc import Awaitable, Callable
from time import monotonic as _monotonic
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from tac.context.base import BaseAPIClient, PartnerConnector, describe_error
from tac.context.conversation import ConversationClient
from tac.context.knowledge import KnowledgeClient
from tac.context.memory import MemoryClient
from tac.core.config import TACConfig
from tac.core.logging import (
    _configure_tac_logger_once,
    _constructing_tac,
    _new_tac_log_fields,
    _tac_bound_logger,
)
from tac.intelligence.operator_result_processor import OperatorResultProcessor
from tac.models.conversation import ParticipantResponse
from tac.models.intelligence import OperatorProcessingResult
from tac.models.memory import ProfileLookupResponse, ProfileResponse
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.models.voice import InterruptMessage
from tac.utils.expiring_dict import ExpiringDict
from tac.utils.redaction import mask_address

if TYPE_CHECKING:
    from tac.channels.base import BaseChannel

#: How long a participant lookup is shared between the channels handling one
#: CO webhook. Long enough to span a fan-out and its retries, short enough
#: that participants can't drift meaningfully.
_SHARED_PARTICIPANTS_TTL_SECONDS = 60.0


class TAC:
    """
    Main Twilio Agent Connect class for processing webhook events with configuration.

    This class accepts configuration and provides methods to process webhook events.
    """

    def __init__(self, config: TACConfig | dict[str, Any]):
        """Initialize TAC instance with configuration.

        Args:
            config: TACConfig instance or dictionary with configuration parameters.
        """
        if isinstance(config, dict):
            try:
                self.config = TACConfig(**config)
            except ValidationError as e:
                raise ValueError(f"Invalid configuration: {e}") from e
        elif isinstance(config, TACConfig):
            self.config = config
        else:
            raise ValueError("Config must be TACConfig instance or dictionary")

        _configure_tac_logger_once(self.config.log_level)
        # Shared by this TAC's loggers and those of its clients, channels and
        # providers; a multi-tenant server adds `account_sid` on first use.
        self._log_fields = _new_tac_log_fields()
        self.logger = _tac_bound_logger(__name__, self._log_fields)
        with _constructing_tac(self._log_fields):
            self._init_clients()

        self._message_ready_callback: (
            Callable[[str, ConversationSession, TACMemoryResponse | None], str | None]
            | Callable[[str, ConversationSession, TACMemoryResponse | None], Awaitable[str | None]]
            | None
        ) = None

        self._interrupt_callback: (
            Callable[[ConversationSession, InterruptMessage], None]
            | Callable[[ConversationSession, InterruptMessage], Awaitable[None]]
            | None
        ) = None

        self._conversation_ended_callback: (
            Callable[[ConversationSession], None]
            | Callable[[ConversationSession], Awaitable[None]]
            | None
        ) = None

        self._error_callback: (
            Callable[[Exception, dict[str, Any]], None]
            | Callable[[Exception, dict[str, Any]], Awaitable[None]]
            | None
        ) = None

        # In-flight or recent participant lookups, keyed by conversation id —
        # see _list_participants_shared.
        self._participant_lookups: ExpiringDict[asyncio.Future[list[ParticipantResponse]]] = (
            ExpiringDict(ttl_seconds=_SHARED_PARTICIPANTS_TTL_SECONDS)
        )

        self._channels: dict[str, BaseChannel] = {}
        self._open_activities = 0
        self._idle_since = _monotonic()

    def _init_clients(self) -> None:
        self.conversation_orchestrator_client: ConversationClient | None = None
        self.conversation_memory_client: MemoryClient | None = None

        if self.config.conversation_configuration_id:
            self.conversation_orchestrator_client = ConversationClient(
                api_key=self.config.api_key,
                api_secret=self.config.api_secret,
                configuration_id=self.config.conversation_configuration_id,
                region=self.config.region,
            )

            try:
                configuration = self.conversation_orchestrator_client.get_configuration(
                    self.config.conversation_configuration_id
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to fetch Conversation Orchestrator configuration: {e}. "
                    "Please check your conversation_configuration_id and credentials, or "
                    "omit conversation_configuration_id to run in ConversationRelay-only mode."
                ) from e

            self.conversation_memory_client = MemoryClient(
                store_id=configuration.memory_store_id,
                api_key=self.config.api_key,
                api_secret=self.config.api_secret,
                region=self.config.region,
            )
            self.logger.info(
                "TAC initialized with Conversation Orchestrator and Memory",
                configuration_id=self.config.conversation_configuration_id,
            )
        else:
            self.logger.info(
                "TAC initialized in ConversationRelay-only mode "
                "(no conversation_configuration_id). Only the Voice channel is usable; "
                "messaging and Memory features are disabled."
            )

        self.knowledge_client: KnowledgeClient | None = None
        if self.config.knowledge_base_id:
            self.knowledge_client = KnowledgeClient(
                api_key=self.config.api_key,
                api_secret=self.config.api_secret,
                region=self.config.region,
            )

        self.ci_processor: OperatorResultProcessor | None = None
        if self.config.conversation_intelligence_config:
            if self.conversation_memory_client is None:
                raise ValueError(
                    "conversation_intelligence_config requires Conversation Orchestrator to be "
                    "configured (set conversation_configuration_id). CI observations/summaries "
                    "are written via the Memory API."
                )
            self.ci_processor = OperatorResultProcessor(
                conversation_memory_client=self.conversation_memory_client,
                config=self.config.conversation_intelligence_config,
            )
            self.logger.info("Conversation Intelligence processor initialized")

    def _enable_account_sid_in_callback_urls(self) -> None:
        """Add `accountSid` to the callback URLs this TAC mints.

        Called by the multi-tenant `TACFastAPIServer` and
        `create_tac_instance_cache()`, which route callbacks by that tag.
        """
        self.config._account_sid_in_callback_urls = True

    def _tag_logs_with_account_sid(self) -> None:
        """Add `account_sid` to every log record from this TAC and its components.

        Called by the multi-tenant `TACFastAPIServer` when it serves the TAC, so
        a TAC from a custom `get_tac` is tagged like a cache-built one.
        """
        self._log_fields["account_sid"] = self.config.account_sid

    def register_channel(self, channel: "BaseChannel") -> None:
        """Register a channel built for this TAC, so a server can find it.

        A multi-tenant `TACFastAPIServer` serves each account's requests with
        the channels registered on that account's TAC. A different channel of
        the same kind replaces the registered one. Registering the same channel
        again does nothing.

        Raises:
            ValueError: If the channel was built for another TAC.
        """
        if channel.tac is not self:
            raise ValueError("Channel was built for another TAC instance")
        # Not get_channel_name(): Media Streams voice providers return a
        # transport label there, but every voice channel must register as VOICE.
        name = channel._co_channel.upper()
        existing = self._channels.get(name)
        if existing is channel:
            return
        if existing is not None:
            self.logger.info("Replacing existing channel registration", channel=name.lower())
        self._channels[name] = channel

    def get_channel(self, name: str) -> "BaseChannel | None":
        """The registered channel named `name` (`"SMS"`, `"VOICE"`, ...), case-insensitive."""
        return self._channels.get(name.upper())

    @property
    def channels(self) -> "tuple[BaseChannel, ...]":
        """Registered channels, in registration order."""
        return tuple(self._channels.values())

    def track_activity(self) -> Callable[[], None]:
        """Mark this TAC busy until the returned function is called.

        A multi-tenant server holds one for each request and each open voice
        WebSocket, so the instance cache never evicts a TAC in use. Call it
        yourself only for work you run outside the server. Calling the
        release more than once has no effect.
        """
        self._open_activities += 1
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._open_activities -= 1
            if self._open_activities == 0:
                self._idle_since = _monotonic()

        return release

    def is_idle(self) -> bool:
        """True when no activity from `track_activity` is open."""
        return self._open_activities == 0

    @property
    def last_active_at(self) -> float:
        """`time.monotonic()` when this TAC was last in use.

        Now while busy, else when it went idle.
        """
        return self._idle_since if self.is_idle() else _monotonic()

    def is_orchestrator_enabled(self) -> bool:
        """True if TAC is configured with Conversation Orchestrator (not relay-only mode)."""
        return self.conversation_orchestrator_client is not None

    def _has_conversation_ended_callback(self) -> bool:
        """Whether an ``on_conversation_ended`` handler is registered.

        Channels check this before rebuilding a session from Conversation
        Orchestrator: with no handler, there is nothing to hand it to.
        """
        return self._conversation_ended_callback is not None

    async def _list_participants_shared(self, conversation_id: str) -> list[ParticipantResponse]:
        """List a conversation's participants, shared across channels briefly.

        A CO webhook is handed to every channel, and several may need the
        same conversation's participants — to rebuild a closed conversation's
        session, or to report it ended. Concurrent callers share one in-flight
        request, and later callers reuse its result until a minute after the
        request started. A failure isn't cached. Not for paths that need fresh
        participants, like reconciliation or resolving a session by CallSid.

        Raises:
            RuntimeError: If Conversation Orchestrator isn't configured.
            Exception: Whatever ``list_participants`` raises.
        """
        client = self.conversation_orchestrator_client
        if client is None:
            raise RuntimeError("Conversation Orchestrator is not configured")
        try:
            lookup = self._participant_lookups[conversation_id]
        except KeyError:
            lookup = asyncio.create_task(client.list_participants(conversation_id))
            self._participant_lookups[conversation_id] = lookup
            lookup.add_done_callback(functools.partial(self._evict_failed_lookup, conversation_id))
        # Shielded so one caller being cancelled doesn't cancel the lookup
        # the other channels are waiting on.
        return await asyncio.shield(lookup)

    def _evict_failed_lookup(
        self, conversation_id: str, lookup: asyncio.Future[list[ParticipantResponse]]
    ) -> None:
        """Drop a lookup that failed or was cancelled, so it isn't served from the cache.

        Runs as the lookup's done-callback, so it fires even when no caller is
        left waiting; reading ``exception()`` also marks the error retrieved.
        """
        if not lookup.cancelled() and lookup.exception() is None:
            return
        try:
            if self._participant_lookups[conversation_id] is lookup:
                self._participant_lookups.pop(conversation_id)
        except KeyError:
            pass

    async def retrieve_memory(
        self,
        conversation_context: ConversationSession,
        query: str | None = None,
        conversation_id: str | None = None,
    ) -> TACMemoryResponse:
        """Retrieve memories from Memory Store with fallback to Conversation Orchestrator.

        Three-tier resolution:
        1. Memory API (when conversation_memory_client is configured).
        2. Conversation Orchestrator list_communications fallback (when CO is configured).
        3. Empty TACMemoryResponse (relay-only mode).

        Also fetches the profile's traits into ``profile``, in parallel with the recall,
        unless ``memory_config.fetch_profile_traits`` is False.

        Args:
            conversation_context: Session containing conversation and profile information.
            query: Optional search query to filter memories.
            conversation_id: Passed through to the /Recall request as-is; the
                caller decides whether (and which) conversation_id to send.
                Passing one without a query makes Twilio Memory infer a query
                from that conversation's history — an expensive server-side
                step — so leave this unset for fetches with no per-turn topic
                to justify that cost (e.g. "once" mode's cache-priming fetch).

        Returns:
            Memory response containing observations, summaries and communications.
            Profile traits go on ``conversation_context.profile``, not in the response.
        """
        if self.conversation_memory_client is None:
            if self.conversation_orchestrator_client is not None:
                communications = await self.conversation_orchestrator_client.list_communications(
                    conversation_id=conversation_context.conversation_id
                )
                return TACMemoryResponse(communications)
            self.logger.debug("Memory retrieval skipped (relay-only mode)")
            return TACMemoryResponse([])

        try:
            if not conversation_context.profile_id:
                self.logger.debug(
                    "profile_id not found, attempting to lookup profile using address"
                )

                if conversation_context.author_info and conversation_context.author_info.address:
                    address = conversation_context.author_info.address
                    id_type = "email" if "@" in address else "phone"
                    lookup_response: ProfileLookupResponse = (
                        await self.conversation_memory_client.lookup_profile(
                            id_type=id_type,
                            value=address,
                        )
                    )

                    if lookup_response.profiles:
                        conversation_context.profile_id = lookup_response.profiles[0]
                        self.logger.debug(f"Found profile_id: {conversation_context.profile_id}")
                    else:
                        self.logger.debug(f"No profile found for address {mask_address(address)}")
                        raise ValueError("No profile found for address")
                else:
                    self.logger.debug(
                        "profile_id not found and author_info.address not available for lookup"
                    )
                    raise ValueError("No profile_id or author_info available")

            memory_client = self.conversation_memory_client

            async def fetch_profile_traits() -> None:
                if (
                    not self.config.memory_config.fetch_profile_traits
                    or not conversation_context.profile_id
                    or conversation_context.profile
                ):
                    return
                try:
                    profile_response = await memory_client.get_profile(
                        profile_id=conversation_context.profile_id,
                        trait_groups=self.config.memory_config.trait_groups,
                    )
                    conversation_context.profile = profile_response
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self.logger.warning(
                        f"Failed to fetch profile for {conversation_context.profile_id}: {e}. "
                        "Continuing without profile data.",
                        exc_info=True,
                    )

            # Get memory retrieval configuration
            cfg = self.config.memory_config
            memory_response, _ = await asyncio.gather(
                memory_client.retrieve_memory(
                    profile_id=conversation_context.profile_id,
                    conversation_id=conversation_id,
                    query=query,
                    observations_limit=cfg.observations_limit,
                    summaries_limit=cfg.summaries_limit,
                    communications_limit=cfg.communications_limit,
                    relevance_threshold=cfg.relevance_threshold,
                ),
                fetch_profile_traits(),
            )
            self.logger.debug("Recall query_time", query_time_ms=memory_response.meta.query_time)
            return TACMemoryResponse(memory_response)

        except Exception as e:
            if self.conversation_orchestrator_client is None:
                self.logger.warning(
                    f"Memory retrieval failed: {describe_error(e)}. No Conversation "
                    "Orchestrator fallback available; returning empty memory."
                )
                return TACMemoryResponse([])
            self.logger.warning(
                f"Memory retrieval failed: {describe_error(e)}. "
                "Falling back to Conversation Orchestrator Communications API."
            )
            communications = await self.conversation_orchestrator_client.list_communications(
                conversation_id=conversation_context.conversation_id
            )
            return TACMemoryResponse(communications)

    async def fetch_profile(self, profile_id: str) -> ProfileResponse | None:
        """Fetch a profile with its traits on demand.

        Uses ``memory_config.trait_groups`` to filter the traits. ``retrieve_memory()``
        already does this automatically unless ``memory_config.fetch_profile_traits``
        is False.

        Args:
            profile_id: Profile ID to fetch.

        Returns:
            The profile, or None when ``profile_id`` is empty, no Conversation Memory
            client is configured, or the request fails.
        """
        if not profile_id:
            self.logger.warning("profile_id is required for profile fetching but was not provided")
            return None

        if self.conversation_memory_client is None:
            self.logger.warning("Memory client is not available (relay-only mode)")
            return None

        try:
            return await self.conversation_memory_client.get_profile(
                profile_id=profile_id,
                trait_groups=self.config.memory_config.trait_groups,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.logger.error(f"Failed to fetch profile for {profile_id}: {e}", exc_info=True)
            return None

    async def process_cintel_event(
        self,
        payload: dict[str, Any],
    ) -> OperatorProcessingResult:
        """Process Conversation Intelligence webhook and create observations/summaries in Memory.

        Args:
            payload: Webhook payload from Conversation Intelligence service.

        Returns:
            Processing result with created observations and summaries.
        """
        if not self.ci_processor:
            raise ValueError(
                "Conversation Intelligence processor is not initialized. "
                "Ensure conversation_intelligence_config is provided when creating TACConfig."
            )

        return await self.ci_processor.process_event(payload)

    def on_message_ready(
        self,
        callback: (
            Callable[[str, ConversationSession, TACMemoryResponse | None], str | None]
            | Callable[[str, ConversationSession, TACMemoryResponse | None], Awaitable[str | None]]
        ),
    ) -> None:
        """Register callback invoked when a message is ready.

        Callback can return a string (TAC auto-sends to channel) or None (manual handling).

        Example:
            ```python
            async def handle_message(
                message: str, context: ConversationSession, memory: TACMemoryResponse | None
            ) -> str:
                response = await openai_client.responses.create(...)
                return response.output_text  # TAC routes to appropriate channel


            tac.on_message_ready(handle_message)
            ```

        Args:
            callback: Function with (message, context, memory). Returns str or None.
        """
        self._message_ready_callback = callback

    def on_interrupt(
        self,
        callback: (
            Callable[[ConversationSession, InterruptMessage], None]
            | Callable[[ConversationSession, InterruptMessage], Awaitable[None]]
        ),
    ) -> None:
        """Register callback invoked when the caller interrupts the agent on a voice call.

        Currently fired by the ConversationRelay voice provider. The callback receives:

        - `context`: the `ConversationSession` for the call (`context.conversation_id`
          identifies the conversation)
        - `interrupt_data`: an `InterruptMessage` with `utterance_until_interrupt` (the
          text the agent had spoken when interrupted) and `duration_until_interrupt_ms`
          (how long it had been speaking); either may be `None` if ConversationRelay
          doesn't report it

        Example:
            ```python
            from tac.models import ConversationSession, InterruptMessage


            def handle_interrupt(context: ConversationSession, interrupt_data: InterruptMessage):
                print(
                    f"{context.conversation_id} interrupted after "
                    f"{interrupt_data.duration_until_interrupt_ms} ms: "
                    f"{interrupt_data.utterance_until_interrupt!r}"
                )


            tac.on_interrupt(handle_interrupt)
            ```

        Args:
            callback: Function to call with (context, interrupt_data). Supports sync and async.
        """
        self._interrupt_callback = callback

    def on_conversation_ended(
        self,
        callback: (
            Callable[[ConversationSession], None] | Callable[[ConversationSession], Awaitable[None]]
        ),
    ) -> None:
        """Register callback invoked when conversation ends.

        Example:
            ```python
            def handle_conversation_ended(context: ConversationSession):
                # Clean up conversation...
                pass


            tac.on_conversation_ended(handle_conversation_ended)
            ```

        Args:
            callback: Function to call with conversation context. Supports sync and async.
        """
        self._conversation_ended_callback = callback

    def on_error(
        self,
        callback: (
            Callable[[Exception, dict[str, Any]], None]
            | Callable[[Exception, dict[str, Any]], Awaitable[None]]
        ),
    ) -> None:
        """Register callback invoked when TAC encounters a recoverable error.

        Use this to surface failures that TAC handles internally but that would
        otherwise be invisible to your application — for example, an inbound
        message that is dropped because participant reconciliation failed
        (Conversation Orchestrator unreachable, a participant-promotion conflict,
        or no resolvable customer). Without a handler these are only logged;
        registering ``on_error`` lets you alert, retry, or reconcile.

        The callback receives the exception and a context dict with details such
        as ``conversation_id``, ``channel``, and ``dropped_inbound`` (True when an
        inbound message was discarded). Keys present depend on the error site, so
        read them defensively.

        Example:
            ```python
            def handle_error(error: Exception, context: dict) -> None:
                if context.get("dropped_inbound"):
                    alert(f"Dropped inbound on {context.get('conversation_id')}: {error}")


            tac.on_error(handle_error)
            ```

        Args:
            callback: Function to call with (error, context). Supports sync and async.
        """
        self._error_callback = callback

    def register_partner_connector(
        self,
        connector: PartnerConnector,
        package_version: str,
    ) -> None:
        """Tag outbound Twilio requests with a partner connector identifier.

        Partner packages built on top of TAC (e.g. ``tac_aws``, ``tac_azure``)
        call this from their connector's ``__init__`` to append a suffix to
        the User-Agent header of every outbound Twilio request.

        Args:
            connector: A :class:`PartnerConnector` enum value identifying the
                partner package and connector.
            package_version: Version string of the partner package (e.g.
                ``"0.1.0"``).

        Example:
            ```python
            from tac import PartnerConnector

            tac.register_partner_connector(PartnerConnector.AZURE_AGENT_FRAMEWORK, "0.1.0")
            ```
        """
        if not isinstance(connector, PartnerConnector):
            raise TypeError(
                f"connector must be a PartnerConnector enum value, got {type(connector).__name__}"
            )
        if not package_version:
            raise ValueError("package_version must be a non-empty string")

        for attr in vars(self).values():
            if isinstance(attr, BaseAPIClient):
                attr._set_partner_connector(connector, package_version)

    async def trigger_message_ready(
        self,
        user_message: str,
        conversation_context: ConversationSession,
        memory_response: TACMemoryResponse | None = None,
    ) -> str | None:
        """Trigger the registered message ready callback.

        Args:
            user_message: User's message text.
            conversation_context: Session containing conversation information.
            memory_response: Optional memory data to pass to callback.

        Returns:
            Response string if callback returns one (for auto-send), None otherwise.

        Raises:
            TypeError: If callback returns a value that is neither None nor str.
        """
        if self._message_ready_callback:
            result = self._message_ready_callback(
                user_message, conversation_context, memory_response
            )
            if inspect.isawaitable(result):
                result = await result

            # Validate callback return type (must be str or None)
            if result is not None and not isinstance(result, str):
                raise TypeError(
                    f"on_message_ready callback must return str or None, "
                    f"got {type(result).__name__}. "
                    f"To send responses manually, return None and call channel.send_response()."
                )
            return result
        return None

    def trigger_interrupt(
        self,
        conversation_context: ConversationSession,
        interrupt_data: InterruptMessage,
    ) -> None:
        """Trigger the registered interrupt callback.

        Args:
            conversation_context: Session containing conversation information.
            interrupt_data: Parsed interrupt message from the voice channel.
        """
        if self._interrupt_callback:
            result = self._interrupt_callback(conversation_context, interrupt_data)
            if inspect.isawaitable(result):
                try:
                    asyncio.ensure_future(result)
                except RuntimeError:
                    # Close the coroutine to prevent "was never awaited" warning
                    if inspect.iscoroutine(result):
                        result.close()
                    self.logger.warning(
                        "Async interrupt callback registered but no event loop running. "
                        "Callback will not be executed."
                    )

    async def trigger_conversation_ended(
        self,
        conversation_context: ConversationSession,
    ) -> None:
        """Trigger the registered conversation ended callback.

        Args:
            conversation_context: Session containing conversation information.
        """
        if self._conversation_ended_callback:
            result = self._conversation_ended_callback(conversation_context)
            if inspect.isawaitable(result):
                await result

    async def trigger_error(
        self,
        error: Exception,
        context: dict[str, Any],
    ) -> None:
        """Trigger the registered error callback.

        No-op when no handler is registered, so callers can invoke it
        unconditionally. The handler is invoked defensively: an exception
        raised by the handler itself is logged and swallowed so error
        reporting never breaks the caller's flow.

        Args:
            error: The exception that occurred.
            context: Details about the error site (e.g. ``conversation_id``,
                ``channel``, ``dropped_inbound``).
        """
        if self._error_callback is None:
            return
        try:
            result = self._error_callback(error, context)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.error(
                "on_error callback raised an exception",
                exc_info=True,
            )
