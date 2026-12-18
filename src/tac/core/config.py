"""Configuration models for the Twilio Agent Connect."""

import os
import re
from typing import Literal, get_args
from urllib.parse import unquote

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)

CallEventKind = Literal["status", "amd", "recording"]
"""The three Twilio call callbacks TAC serves, one route per kind."""

CALL_EVENT_KINDS: tuple[CallEventKind, ...] = get_args(CallEventKind)
"""Iterable form of :data:`CallEventKind`, for registering every route."""

_CONVERSATION_CONFIGURATION_ID_RE = re.compile(r"conv_configuration_[0-9a-z]{26}")
_STUDIO_FLOW_SID_RE = re.compile(r"FW[0-9a-f]{32}")
_RCS_SENDER_ID_RE = re.compile(r"rcs:.+")
_RCS_SENDER_ID_MESSAGE = (
    "RCS sender ID must be in format: rcs:<sender-id-or-phone> "
    "(e.g., rcs:brand_acme_agent or rcs:+1234567890)"
)
_WHATSAPP_NUMBER_RE = re.compile(r"whatsapp:\+\d+")
_WHATSAPP_NUMBER_MESSAGE = "WhatsApp number must be in format: whatsapp:+1234567890"


def _split_csv_env(name: str) -> list[str]:
    """Parse a comma-separated env var into a stripped, non-empty list."""
    raw = os.environ.get(name, "")
    return [part.strip() for part in raw.split(",") if part.strip()]


class ConversationIntelligenceConfig(BaseModel):
    """
    Configuration for Conversation Intelligence webhook filtering.

    This config specifies which CI configuration and operators to process.
    Events that don't match are filtered out.
    """

    configuration_id: str = Field(
        description="Conversation Intelligence Configuration ID",
    )
    summary_operator_sid: str | None = Field(
        default=None,
        description="Operator SID for summary extraction (e.g., LY...)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "configuration_id": "your_ci_configuration_id",
                "summary_operator_sid": "LY00000000000000000000000000000002",
            }
        },
    )

    @classmethod
    def from_env(cls) -> "ConversationIntelligenceConfig | None":
        """Create ConversationIntelligenceConfig from CONVERSATION_INTELLIGENCE_* env vars.

        Blank or whitespace-only operator SIDs are treated as not configured.
        """
        configuration_id = os.environ.get("CONVERSATION_INTELLIGENCE_CONFIGURATION_ID")

        if not configuration_id:
            return None

        summary_operator_sid = os.environ.get("CONVERSATION_INTELLIGENCE_SUMMARY_OPERATOR_SID")
        if summary_operator_sid is not None and not summary_operator_sid.strip():
            summary_operator_sid = None

        return cls(
            configuration_id=configuration_id,
            summary_operator_sid=summary_operator_sid,
        )


class TwilioMemoryConfig(BaseModel):
    """
    Configuration for Twilio Memory Store integration.

    Controls memory retrieval limits, relevance filtering, and profile trait groups.
    Memory client is auto-initialized from Conversation Orchestrator configuration.
    """

    trait_groups: list[str] | None = Field(
        default=None,
        description=(
            "Trait groups to include when retrieving profiles. "
            "If None, all trait groups are included."
        ),
    )

    observations_limit: int = Field(
        default=20,
        ge=0,
        le=100,
        description="Max observations to return (0-100). Set to 0 to disable.",
    )

    summaries_limit: int = Field(
        default=5,
        ge=0,
        le=100,
        description="Max summaries to return (0-100). Set to 0 to disable.",
    )

    communications_limit: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Max communications to return (0-100). Set to 0 to disable.",
    )

    relevance_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Min relevance score for observations and summaries (0.0-1.0).",
    )

    fetch_profile_traits: bool = Field(
        default=True,
        description="Whether to fetch profile traits alongside a recall. Recall returns "
        "observations, summaries and communications but never traits, so this is a second "
        "API call. Traits populate `ConversationSession.profile`, which is what "
        "`build_profile_prompt()` renders — set False if your prompts don't use them.",
    )

    phone_trait_group: str = Field(
        default="Contact",
        description="Trait group name that holds the phone identifier on newly created profiles. "
        "Must match the promoted-to-identifier configuration of the Conversation Memory store.",
    )
    phone_trait_field: str = Field(
        default="phone",
        description="Trait field name within phone_trait_group that holds the phone identifier.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trait_groups": ["Contact", "Preferences"],
                "phone_trait_group": "Contact",
                "phone_trait_field": "phone",
                "observations_limit": 20,
                "summaries_limit": 5,
                "communications_limit": 0,
                "relevance_threshold": 0.0,
            }
        },
    )

    @classmethod
    def from_env(cls) -> "TwilioMemoryConfig":
        """Create TwilioMemoryConfig from TWILIO_MEMORY_* environment variables."""
        # Get defaults from model to avoid duplication
        defaults = cls()

        trait_groups_str = os.environ.get("TWILIO_MEMORY_PROFILE_TRAIT_GROUPS")

        # Parse trait groups from environment variable, filtering out empty strings
        trait_groups = None
        if trait_groups_str:
            parsed_groups = [g.strip() for g in trait_groups_str.split(",") if g.strip()]
            trait_groups = parsed_groups or None

        # Parse retrieval limits from environment variables
        # Treat empty strings and whitespace-only strings as unset so model defaults
        # are applied consistently.
        # Note: Pydantic will validate that limits are 0-100 and threshold is 0.0-1.0
        def _get_int_env(name: str, default: int) -> int:
            value = os.environ.get(name)
            if value is None:
                return default
            value = value.strip()
            if not value:
                return default
            return int(value)

        def _get_float_env(name: str, default: float) -> float:
            value = os.environ.get(name)
            if value is None:
                return default
            value = value.strip()
            if not value:
                return default
            return float(value)

        try:
            observations_limit = _get_int_env(
                "TWILIO_MEMORY_OBSERVATIONS_LIMIT", defaults.observations_limit
            )
            summaries_limit = _get_int_env(
                "TWILIO_MEMORY_SUMMARIES_LIMIT", defaults.summaries_limit
            )
            communications_limit = _get_int_env(
                "TWILIO_MEMORY_COMMUNICATIONS_LIMIT", defaults.communications_limit
            )
            relevance_threshold = _get_float_env(
                "TWILIO_MEMORY_RELEVANCE_THRESHOLD", defaults.relevance_threshold
            )
        except ValueError as e:
            raise ValueError(
                "Invalid memory configuration in environment variables. "
                "Ensure TWILIO_MEMORY_*_LIMIT values are integers "
                f"and TWILIO_MEMORY_RELEVANCE_THRESHOLD is a float. Error: {e}"
            ) from e

        phone_trait_group = (
            os.environ.get("TWILIO_MEMORY_PHONE_TRAIT_GROUP") or defaults.phone_trait_group
        )
        phone_trait_field = (
            os.environ.get("TWILIO_MEMORY_PHONE_TRAIT_FIELD") or defaults.phone_trait_field
        )

        return cls(
            trait_groups=trait_groups,
            observations_limit=observations_limit,
            summaries_limit=summaries_limit,
            communications_limit=communications_limit,
            relevance_threshold=relevance_threshold,
            phone_trait_group=phone_trait_group,
            phone_trait_field=phone_trait_field,
        )


def trim_voice_path(value: object) -> object:
    """Trim a voice route path; an empty one becomes ``None``, meaning the default.

    `TACConfig` and a multi-tenant `TACFastAPIServer` both read paths through this:
    a tenant whose paths differ from its server's gets a 500, so the same input
    must give the same path on both sides.
    """
    if not isinstance(value, str):
        return value
    return value.strip() or None


class TACConfig(BaseModel):
    """Configuration model for Twilio Agent Connect settings."""

    conversation_configuration_id: str | None = Field(
        default=None,
        description=(
            "Twilio Conversation Configuration ID. When omitted, TAC runs in "
            "ConversationRelay-only mode: only the Voice channel is usable, "
            "messaging channels cannot be constructed, and "
            "TAC.retrieve_memory() returns an empty TACMemoryResponse."
        ),
    )

    memory_config: TwilioMemoryConfig = Field(
        default_factory=TwilioMemoryConfig,
        description="Twilio Memory configuration for controlling retrieval limits, relevance "
        "threshold, and trait groups. Memory client is always initialized automatically from "
        "Conversation Orchestrator configuration.",
    )

    account_sid: str = Field(description="Twilio Account SID")
    auth_token: str = Field(description="Twilio Auth Token")
    api_key: str = Field(description="Twilio API Key SID (starts with SK)")
    api_secret: str = Field(description="Twilio API Key Secret")

    region: str | None = Field(
        default=None,
        description="Optional Twilio region (e.g., 'au1', 'ie1'). "
        "When set, API base URLs become https://product.<region>.twilio.com",
    )

    @field_validator("region", mode="before")
    @classmethod
    def _normalize_and_validate_region(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("region must be a string or None")
        v = v.strip()
        if not v:
            return None
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*[a-z0-9]", v):
            raise ValueError(
                f"Invalid Twilio region format: '{v}' (must be a valid DNS label, "
                "e.g., 'au1', 'ie1')"
            )
        return v

    @field_validator("conversation_configuration_id", mode="before")
    @classmethod
    def _validate_conversation_configuration_id(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        v = v.strip()
        if not v:
            return None
        if not _CONVERSATION_CONFIGURATION_ID_RE.fullmatch(v):
            raise ValueError("Invalid Conversation Configuration ID format")
        return v

    @field_validator("studio_handoff_flow_sid", mode="before")
    @classmethod
    def _validate_studio_handoff_flow_sid(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        v = v.strip()
        if not v:
            return None
        if not _STUDIO_FLOW_SID_RE.fullmatch(v):
            raise ValueError(
                "Invalid Studio Flow SID format (expected FW followed by 32 hex chars)"
            )
        return v

    phone_number: str | None = Field(
        default=None,
        description="Default Twilio phone number for Voice (inbound) and SMS "
        "(send/receive) — the sender used for outbound when a call does not "
        "specify `from_`. Optional; back-filled from `phone_numbers` when "
        "omitted, and always a member of `phone_numbers` when set. Required "
        "(this or `phone_numbers`) by the Voice and SMS channels, and for "
        "Studio handoff from Chat.",
    )

    phone_numbers: list[str] = Field(
        default_factory=list,
        description="Full set of Twilio phone numbers this instance serves for "
        "Voice and SMS (the inbound allowlist). Defaults to `[phone_number]` "
        "when omitted; `phone_number` is always included as the default sender.",
    )

    rcs_sender_id: str | None = Field(
        default=None,
        description="Default Twilio RCS Sender ID. Optional; symmetric with `rcs_sender_ids`.",
    )

    rcs_sender_ids: list[str] = Field(
        default_factory=list,
        description="Full set of Twilio RCS Sender IDs this instance serves. "
        "Defaults to `[rcs_sender_id]` when a default is set.",
    )

    whatsapp_number: str | None = Field(
        default=None,
        description="Default Twilio WhatsApp-enabled number (format: "
        "whatsapp:+1234567890). Optional; symmetric with `whatsapp_numbers`.",
    )

    whatsapp_numbers: list[str] = Field(
        default_factory=list,
        description="Full set of Twilio WhatsApp numbers this instance serves. "
        "Defaults to `[whatsapp_number]` when a default is set.",
    )

    knowledge_base_id: str | None = Field(
        default=None,
        description="Optional Knowledge Base ID for knowledge search functionality",
    )

    log_level: str = Field(
        default="INFO",
        description=(
            "Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL). TAC writes to the "
            "`tac` logger, on stdout, with phone numbers and emails masked. The logger "
            "is process-wide: only the first TAC sets its level, and only if it has no "
            "handler yet. A multi-tenant cache or server configures it first, from "
            "`TWILIO_LOG_LEVEL`, so a tenant's level is ignored.\n\n"
            "- `ERROR`: failed API calls and handlers. A failed API call logs its "
            "method, path (with the conversation or profile ID), status code and "
            "Twilio error code.\n"
            "- `WARNING`: recoverable problems, such as a dropped webhook or an "
            "invalid item in a Conversation Memory response.\n"
            "- `INFO`: lifecycle events, such as calls placed and conversations "
            "reused, with their IDs.\n"
            "- `DEBUG`: control flow, such as the name of each tool the model calls.\n\n"
            "No level logs request or response bodies, message text, transcripts, "
            "memory queries, profile traits, or tool arguments and results. An "
            "exception raised by your own code, such as a tool or a callback, is "
            "logged at `ERROR` with its message and traceback, so keep user content "
            "out of the exceptions it raises."
        ),
    )

    studio_handoff_flow_sid: str | None = Field(
        default=None,
        description="Twilio Studio Flow SID (FWxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx) "
        "for handoff. TAC constructs both the digital-handoff Studio Executions "
        "URL (studio.twilio.com/v2/Flows/{SID}/Executions) and the voice "
        "<Connect action> webhook URL "
        "(webhooks.twilio.com/v1/Accounts/{AccountSid}/Flows/{SID}?Trigger=incomingCall) "
        "from this SID.",
    )

    voice_public_domain: str | None = Field(
        default=None,
        description="Public domain where voice routes are reachable (e.g. "
        "'example.ngrok.app'). Used by VoiceChannel to construct the public "
        "WebSocket URL and ConversationRelay action URL. Required when using "
        "the Voice channel. Schemes (https://, wss://) and trailing slashes "
        "are stripped automatically.",
    )

    instance_public_domain: str | None = Field(
        default=None,
        description="Directly-routable host for *this process* (e.g. a Kubernetes pod's own "
        "address). When set, the URLs TAC hands Twilio for a call point here instead of at "
        "`voice_public_domain`: the WebSocket and action callback always, and the "
        "status/AMD/recording callbacks on calls TAC places. So those webhooks return to the "
        "process holding the call's socket. An inbound call's status/AMD/recording webhooks "
        "come from the phone number's own configuration and still reach `voice_public_domain`. "
        "Requires per-pod addressability; without it, leave this unset and route by `CallSid` "
        "at the load balancer. Schemes and trailing slashes are stripped, same as "
        "`voice_public_domain`.",
    )

    voice_websocket_path: str = Field(
        default="/ws",
        description="Path the voice WebSocket is served at. Combined with "
        "voice_public_domain to build the public WebSocket URL the voice "
        "channel hands to Twilio in TwiML; TACFastAPIServer also registers "
        "its WebSocket route at this path. Override only if you mount the "
        "route at a non-default path.",
    )

    voice_action_path: str = Field(
        default="/conversation-relay-callback",
        description="Path the ConversationRelay action callback is served at. "
        "Same role as voice_websocket_path but for the <Connect action=...> "
        "cleanup callback.",
    )

    voice_call_event_path: str = Field(
        default="/twilio/call-events",
        description="Base path for the call-event callbacks (status, async AMD, "
        "recording). TACFastAPIServer registers one route per callback under it — "
        "<base>/status, <base>/amd, <base>/recording — so the route identifies the "
        "event. Same role as voice_action_path.",
    )

    # Off unless a multi-tenant server or the instance cache turns it on
    # (`TAC._enable_account_sid_in_callback_urls`): only that server reads the
    # tag back, so it is not an app setting.
    _account_sid_in_callback_urls: bool = PrivateAttr(default=False)

    @property
    def voice_callback_domain(self) -> str | None:
        """Host Twilio should reach for a call in progress.

        `instance_public_domain` if set, else the shared `voice_public_domain`.
        """
        return self.instance_public_domain or self.voice_public_domain

    def call_event_path(self, kind: CallEventKind) -> str:
        """Path a call-event callback is served at.

        Single source of truth: the channel builds callback URLs from this and
        TACFastAPIServer registers routes at it, so the two can't drift.
        """
        return f"{self.voice_call_event_path.rstrip('/')}/{kind}"

    def call_event_url(self, kind: CallEventKind) -> str | None:
        """Public URL for a call-event callback, or None without a public domain."""
        domain = self.voice_callback_domain
        if not domain:
            return None
        return self._tag_callback_url(f"https://{domain}{self.call_event_path(kind)}")

    def _tag_callback_url(self, url: str) -> str:
        """`url` with `accountSid` set when this TAC is served by a multi-tenant server.

        The voice WebSocket upgrade carries no Account SID in a body, so the
        URL is how that server routes it. Only the query changes: the first
        `accountSid` parameter is replaced in place and any others are dropped,
        else `accountSid` is appended. Names are compared percent-decoded, as
        the server reads them, so `%61ccountSid` is replaced too. Everything
        else stays exactly as written.
        """
        if not self._account_sid_in_callback_urls:
            return url
        before_fragment, hash_mark, fragment = url.partition("#")
        base, _, query = before_fragment.partition("?")
        tag = f"accountSid={self.account_sid}"
        segments: list[str] = []
        tagged = False
        for segment in query.split("&") if query else []:
            if unquote(segment.split("=", 1)[0]) != "accountSid":
                segments.append(segment)
            elif not tagged:
                segments.append(tag)
                tagged = True
        if not tagged:
            segments.append(tag)
        return f"{base}?{'&'.join(segments)}{hash_mark}{fragment}"

    @field_validator(
        "voice_websocket_path", "voice_action_path", "voice_call_event_path", mode="before"
    )
    @classmethod
    def _normalize_voice_path(cls, v: object, info: ValidationInfo) -> object:
        """Trim a voice path; an empty one means the default. It must start with '/'.

        A path without one would concatenate into a malformed URL
        (``wss://example.comws``).
        """
        v = trim_voice_path(v)
        if v is None:
            return cls.model_fields[str(info.field_name)].default
        if isinstance(v, str) and not v.startswith("/"):
            raise ValueError('Path must start with "/"')
        return v

    @field_validator("voice_public_domain", "instance_public_domain", mode="before")
    @classmethod
    def _normalize_voice_public_domain(cls, v: str | None) -> str | None:
        """Strip whitespace, schemes, and trailing slashes from a public domain.

        A naive copy-paste from a browser address bar produces values like
        ``https://example.ngrok.app/`` which would otherwise concatenate into
        ``wss://https://example.ngrok.app//ws`` — clean them up at parse time.
        """
        if v is None:
            return v
        v = v.strip()
        if not v:
            return None
        for scheme in ("https://", "http://", "wss://", "ws://"):
            if v.lower().startswith(scheme):
                v = v[len(scheme) :]
                break
        return v.rstrip("/") or None

    @staticmethod
    def _normalize_sender_pair(
        default: str | None,
        plural: list[str],
    ) -> tuple[str | None, list[str]]:
        """Reconcile a (default, allowlist) sender pair.

        Strips entries, back-fills whichever side is missing, guarantees the
        default is a member of the allowlist, and de-duplicates while keeping
        the default first.
        """
        default = default.strip() if isinstance(default, str) else None
        if not default:
            default = None

        cleaned: list[str] = []
        for entry in plural:
            trimmed = entry.strip()
            if trimmed and trimmed not in cleaned:
                cleaned.append(trimmed)

        if default is None and not cleaned:
            return None, []

        if default is None:
            default = cleaned[0]
        # Guarantee the default is present AND first.
        if default in cleaned:
            cleaned.remove(default)
        cleaned.insert(0, default)

        return default, cleaned

    @model_validator(mode="after")
    def _normalize_sender_sets(self) -> "TACConfig":
        self.phone_number, self.phone_numbers = self._normalize_sender_pair(
            self.phone_number, self.phone_numbers
        )
        self.rcs_sender_id, self.rcs_sender_ids = self._normalize_sender_pair(
            self.rcs_sender_id, self.rcs_sender_ids
        )
        self.whatsapp_number, self.whatsapp_numbers = self._normalize_sender_pair(
            self.whatsapp_number, self.whatsapp_numbers
        )
        # The default sender is always the allowlist's first entry, so checking
        # the allowlist covers both. Checked after normalization: blank entries
        # are dropped and the rest are stripped first.
        for sender in self.rcs_sender_ids:
            if not _RCS_SENDER_ID_RE.fullmatch(sender):
                raise ValueError(_RCS_SENDER_ID_MESSAGE)
        for sender in self.whatsapp_numbers:
            if not _WHATSAPP_NUMBER_RE.fullmatch(sender):
                raise ValueError(_WHATSAPP_NUMBER_MESSAGE)
        return self

    conversation_intelligence_config: ConversationIntelligenceConfig | None = Field(
        default=None,
        description="Optional Conversation Intelligence configuration for filtering webhook "
        "events. When provided to OperatorResultProcessor, only matching events are processed.",
    )

    model_config = ConfigDict(
        use_enum_values=True,
        json_schema_extra={
            "example": {
                "conversation_configuration_id": "conv_configuration_xxxxxxxxxxxxxxxxxxxxxxxxxx",
                "account_sid": "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                "auth_token": "your_auth_token_here",
                "api_key": "SKxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                "api_secret": "your_api_secret_here",
                "phone_number": "your_phone_number_here",
                "memory_config": {
                    "trait_groups": ["Contact", "Preferences"],
                },
                "conversation_intelligence_config": {
                    "configuration_id": "GAxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                    "summary_operator_sid": "LYyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy",
                },
            }
        },
    )

    @classmethod
    def from_env(cls) -> "TACConfig":
        """
        Create TACConfig from environment variables.

        **Required:**

        - `TWILIO_ACCOUNT_SID`: Twilio Account SID
        - `TWILIO_AUTH_TOKEN`: Twilio Auth Token for API authentication
        - `TWILIO_API_KEY`: Twilio API Key SID (starts with SK)
        - `TWILIO_API_SECRET`: Twilio API Secret for API Key authentication

        **Required for Conversation Orchestrator / Memory / Knowledge:**

        - `TWILIO_CONVERSATION_CONFIGURATION_ID`: Conversation Orchestrator configuration ID
          (when omitted, TAC runs in ConversationRelay-only mode)

        **Optional:**

        - `TWILIO_PHONE_NUMBER` and/or `TWILIO_PHONE_NUMBERS`: phone number(s)
          for the voice and SMS channels, which require at least one, and for
          Studio handoff from Chat — see **Multi-Value Senders** below.
        - `TWILIO_RCS_SENDER_ID` and/or `TWILIO_RCS_SENDER_IDS`: RCS Sender ID(s)
          for RCS channel
        - `TWILIO_WHATSAPP_NUMBER` and/or `TWILIO_WHATSAPP_NUMBERS`:
          WhatsApp-enabled phone number(s) (format: `whatsapp:+1234567890`)
        - `TWILIO_KNOWLEDGE_BASE_ID`: Knowledge Base ID for RAG search functionality
        - `TWILIO_LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
          Default: INFO
        - `TWILIO_REGION`: Twilio region for data residency (e.g., 'au1', 'ie1')
        - `TWILIO_STUDIO_HANDOFF_FLOW_SID`: Studio Flow SID (FWxxx...) for handoff tool
        - `TWILIO_VOICE_PUBLIC_DOMAIN`: Public domain for voice routes (required for voice)
        - `TWILIO_INSTANCE_PUBLIC_DOMAIN`: This process's own directly-routable host, for
          pinning a call's out-of-band webhooks to the instance holding its WebSocket
        - `TWILIO_VOICE_WEBSOCKET_PATH`: Path for voice WebSocket (default: /ws)
        - `TWILIO_VOICE_ACTION_PATH`: Path for ConversationRelay action callback
          (default: /conversation-relay-callback)

        **Multi-Value Senders:**

        Each singular env var (`TWILIO_PHONE_NUMBER`, `TWILIO_RCS_SENDER_ID`,
        `TWILIO_WHATSAPP_NUMBER`) pairs with a plural, comma-separated one
        (`TWILIO_PHONE_NUMBERS`, `TWILIO_RCS_SENDER_IDS`,
        `TWILIO_WHATSAPP_NUMBERS`), e.g. `TWILIO_PHONE_NUMBERS=+1555,+1444`.
        Whichever side is set backfills the other: the singular becomes the
        default sender and the plural becomes the full allowlist. Entries are
        whitespace-trimmed and de-duplicated, with the default always kept
        first. All three pairs are optional at the config level; each channel
        requires its own pair at construction (Voice and SMS need
        `phone_number`/`phone_numbers`).

        **Memory Configuration:**

        - `TWILIO_MEMORY_PROFILE_TRAIT_GROUPS`: Trait groups to include
          (comma-separated, e.g., "Contact,Preferences")
        - `TWILIO_MEMORY_OBSERVATIONS_LIMIT`: Max observations in memory retrieval.
          Default: 20
        - `TWILIO_MEMORY_SUMMARIES_LIMIT`: Max summaries in memory retrieval. Default: 5
        - `TWILIO_MEMORY_COMMUNICATIONS_LIMIT`: Max communications in memory retrieval.
          Default: 0
        - `TWILIO_MEMORY_RELEVANCE_THRESHOLD`: Min relevance score (0.0-1.0). Default: 0.0

        **Conversation Intelligence:**

        - `CONVERSATION_INTELLIGENCE_CONFIGURATION_ID`: CI Service configuration ID
          for webhook filtering
        - `CONVERSATION_INTELLIGENCE_SUMMARY_OPERATOR_SID`: Operator SID for summary
          extraction
        """
        # Load memory configuration from optional env vars (config object is always present)
        memory_config = TwilioMemoryConfig.from_env()

        # Load optional conversation intelligence configuration
        conversation_intelligence_config = ConversationIntelligenceConfig.from_env()

        return cls(
            conversation_configuration_id=os.environ.get("TWILIO_CONVERSATION_CONFIGURATION_ID"),
            account_sid=os.environ["TWILIO_ACCOUNT_SID"],
            auth_token=os.environ["TWILIO_AUTH_TOKEN"],
            api_key=os.environ["TWILIO_API_KEY"],
            api_secret=os.environ["TWILIO_API_SECRET"],
            phone_number=os.environ.get("TWILIO_PHONE_NUMBER"),
            phone_numbers=_split_csv_env("TWILIO_PHONE_NUMBERS"),
            rcs_sender_id=os.environ.get("TWILIO_RCS_SENDER_ID"),
            rcs_sender_ids=_split_csv_env("TWILIO_RCS_SENDER_IDS"),
            whatsapp_number=os.environ.get("TWILIO_WHATSAPP_NUMBER"),
            whatsapp_numbers=_split_csv_env("TWILIO_WHATSAPP_NUMBERS"),
            knowledge_base_id=os.environ.get("TWILIO_KNOWLEDGE_BASE_ID"),
            log_level=os.environ.get("TWILIO_LOG_LEVEL", "INFO"),
            region=os.environ.get("TWILIO_REGION"),
            studio_handoff_flow_sid=os.environ.get("TWILIO_STUDIO_HANDOFF_FLOW_SID"),
            voice_public_domain=os.environ.get("TWILIO_VOICE_PUBLIC_DOMAIN"),
            instance_public_domain=os.environ.get("TWILIO_INSTANCE_PUBLIC_DOMAIN"),
            voice_websocket_path=os.environ.get("TWILIO_VOICE_WEBSOCKET_PATH", "/ws"),
            voice_action_path=os.environ.get(
                "TWILIO_VOICE_ACTION_PATH", "/conversation-relay-callback"
            ),
            voice_call_event_path=os.environ.get(
                "TWILIO_VOICE_CALL_EVENT_PATH", "/twilio/call-events"
            ),
            memory_config=memory_config,
            conversation_intelligence_config=conversation_intelligence_config,
        )
