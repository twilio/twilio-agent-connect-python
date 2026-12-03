import re
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    StringConstraints,
    field_validator,
)

# Memory retrieval mode for channels
MemoryMode = Literal["always", "never", "once"]

# Field formats below follow the Conversation Memory API spec (twilio_memory_v1).

_TTID_SUFFIX = "[0-7][0-9a-z]{25}"

ProfileId = Annotated[str, StringConstraints(pattern=rf"^mem_profile_{_TTID_SUFFIX}$")]
"""Conversation Memory profile ID (`mem_profile_` followed by 26 characters)."""

ObservationId = Annotated[str, StringConstraints(pattern=rf"^mem_observation_{_TTID_SUFFIX}$")]
"""Conversation Memory observation ID."""

SummaryId = Annotated[str, StringConstraints(pattern=rf"^mem_summary_{_TTID_SUFFIX}$")]
"""Conversation Memory summary ID."""

ConversationId = Annotated[str, StringConstraints(pattern=rf"^conv_conversation_{_TTID_SUFFIX}$")]
"""Conversation Orchestrator conversation ID."""

CommunicationId = Annotated[str, StringConstraints(pattern=rf"^conv_communication_{_TTID_SUFFIX}$")]
"""Conversation Orchestrator communication ID."""

ParticipantId = Annotated[str, StringConstraints(pattern=rf"^conv_participant_{_TTID_SUFFIX}$")]
"""Conversation Orchestrator participant ID."""

_SOURCE_PATTERN = r"^[a-zA-Z0-9 _./-]+$"

_DATE_TIME = re.compile(
    r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+)?"
    r"(Z|[+-]([01]\d|2[0-3]):[0-5]\d)$"
)


def _check_date_time(value: str) -> str:
    if not _DATE_TIME.match(value):
        raise ValueError("must be an RFC 3339 date-time, such as 2025-01-15T10:30:45Z")
    return value


DateTime = Annotated[str, AfterValidator(_check_date_time)]
"""RFC 3339 date-time string with a `Z` or `±HH:MM` offset."""


def _reject_null(value: Any) -> Any:
    if value is None:
        raise ValueError("must not be null; the API omits the field instead")
    return value


_NotNull = BeforeValidator(_reject_null)
"""Optional response field that the spec doesn't mark nullable: it may be absent
(and then defaults to `None`), but an explicit `null` is rejected."""

TraitGroups = Annotated[
    dict[str, Annotated[dict[str, Any], Field(max_length=99)]], Field(max_length=50)
]
"""Trait group name → trait name → value. At most 50 groups of 99 traits each."""


class MemoryRetrievalRequest(BaseModel):
    """Request payload for retrieving conversation memories."""

    conversation_id: ConversationId | None = Field(
        default=None,
        alias="conversationId",
        description="A unique identifier for the conversation using Twilio Type ID (TTID) format",
        json_schema_extra={"example": "conv_conversation_00000000000000000000000000"},
    )
    query: str | None = Field(
        default=None,
        max_length=1024,
        description="Semantic search query for finding relevant memories",
        json_schema_extra={"example": "customer satisfaction feedback"},
    )
    begin_date: DateTime | None = Field(
        default=None,
        alias="beginDate",
        description="Start date for filtering memories (inclusive)",
        json_schema_extra={"example": "2025-01-01T00:00:00Z"},
    )
    end_date: DateTime | None = Field(
        default=None,
        alias="endDate",
        description="End date for filtering memories (exclusive)",
        json_schema_extra={"example": "2025-01-31T23:59:59Z"},
    )
    observations_limit: int | None = Field(
        default=20,
        alias="observationsLimit",
        ge=0,
        le=100,
        description="Max observations to return (0-100). Set to 0 to disable.",
        json_schema_extra={"example": 20},
    )
    summaries_limit: int | None = Field(
        default=5,
        alias="summariesLimit",
        ge=0,
        le=100,
        description="Max summaries to return (0-100). Set to 0 to disable.",
        json_schema_extra={"example": 5},
    )
    communications_limit: int | None = Field(
        default=0,
        alias="communicationsLimit",
        ge=0,
        le=100,
        description="Max communications to return (0-100). Set to 0 to disable.",
        json_schema_extra={"example": 0},
    )
    relevance_threshold: float | None = Field(
        default=0.0,
        alias="relevanceThreshold",
        ge=0.0,
        le=1.0,
        description=(
            "Min relevance score (0.0-1.0). Only applies when results are ranked by relevance."
        ),
        json_schema_extra={"example": 0.5},
    )

    model_config = {"populate_by_name": True}


class MemoryParticipant(BaseModel):
    """Participant in a Memory communication (author or recipient)."""

    id: ParticipantId = Field(
        ...,
        description="Participant identifier",
        json_schema_extra={"example": "conv_participant_00000000000000000000000000"},
    )
    name: str = Field(
        ...,
        max_length=256,
        description="Participant display name",
    )
    address: str = Field(
        ...,
        max_length=254,
        description="Address of the Participant (e.g., phone number, email address)",
        json_schema_extra={"example": "+12025551234"},
    )
    channel: Literal["VOICE", "SMS", "RCS", "EMAIL", "WHATSAPP", "CHAT", "API", "SYSTEM"] = Field(
        ..., description="The channel on which the message originated"
    )
    type: Annotated[
        Literal["HUMAN_AGENT", "CUSTOMER", "AI_AGENT", "AGENT", "UNKNOWN"] | None, _NotNull
    ] = Field(
        default=None,
        description="Type of Participant in the Conversation",
    )
    profile_id: Annotated[ProfileId | None, _NotNull] = Field(
        default=None,
        alias="profileId",
        description="The canonical profile ID",
        json_schema_extra={"example": "mem_profile_00000000000000000000000000"},
    )
    delivery_status: Annotated[
        Literal["INITIATED", "IN_PROGRESS", "DELIVERED", "COMPLETED", "FAILED"] | None, _NotNull
    ] = Field(
        default=None,
        alias="deliveryStatus",
        description="Delivery status of the Communication to this recipient (only for recipients)",
    )

    model_config = {"populate_by_name": True}


class MemoryCommunicationContent(BaseModel):
    """Content of a Memory communication."""

    text: Annotated[str | None, _NotNull] = Field(
        default=None,
        max_length=8388608,
        description="Primary text content (optional)",
        json_schema_extra={"example": "Hello, I need help with my account"},
    )

    model_config = {"populate_by_name": True}


class MemoryCommunication(BaseModel):
    """A communication from Memory API (historical conversation data)."""

    id: CommunicationId = Field(
        ...,
        description="Unique communication identifier",
        json_schema_extra={"example": "conv_communication_00000000000000000000000000"},
    )
    author: MemoryParticipant = Field(..., description="Author of the communication")
    content: MemoryCommunicationContent = Field(..., description="Content of the communication")
    recipients: list[MemoryParticipant] = Field(
        ..., max_length=100, description="Communication recipients"
    )
    channel_id: Annotated[str | None, _NotNull] = Field(
        default=None,
        alias="channelId",
        max_length=256,
        description="Channel-specific ID (optional)",
        json_schema_extra={"example": "SM00000000000000000000000000000000"},
    )
    created_at: Annotated[DateTime | None, _NotNull] = Field(
        default=None,
        alias="createdAt",
        description="When communication was created",
        json_schema_extra={"example": "2025-01-15T10:15:30Z"},
    )
    updated_at: Annotated[DateTime | None, _NotNull] = Field(
        default=None,
        alias="updatedAt",
        description="When communication was last updated",
        json_schema_extra={"example": "2025-01-15T10:20:30Z"},
    )

    model_config = {"populate_by_name": True}


class CiOperator(BaseModel):
    """Information about the Conversational Intelligence operator."""

    ci_service_id: str = Field(
        ...,
        alias="ciServiceId",
        max_length=34,
        description="SID of the Conversational Intelligence Service",
        json_schema_extra={"example": "GA00000000000000000000000000000000"},
    )
    id: str = Field(
        ...,
        max_length=34,
        description="ID of the language operator that extracted this observation",
        json_schema_extra={"example": "LY00000000000000000000000000000000"},
    )
    version: str = Field(
        ...,
        min_length=5,
        max_length=50,
        description="Version of the language operator that extracted this observation",
        json_schema_extra={"example": "1.2.3"},
    )

    model_config = {"populate_by_name": True}


class ObservationInfo(BaseModel):
    """An observation memory from the API response."""

    content: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The main content of the observation",
        json_schema_extra={
            "example": "Customer expressed satisfaction with recent product update."
        },
    )
    occurred_at: DateTime = Field(
        ...,
        alias="occurredAt",
        description="Timestamp when the observation originally occurred",
        json_schema_extra={"example": "2025-01-15T10:15:30Z"},
    )
    source: str = Field(
        ...,
        min_length=1,
        max_length=100,
        pattern=_SOURCE_PATTERN,
        description="Source system that generated this observation",
        json_schema_extra={"example": "conversational-intelligence"},
    )
    conversation_ids: Annotated[list[ConversationId] | None, _NotNull] = Field(
        default=None,
        alias="conversationIds",
        max_length=10,
        description="Array of conversation IDs associated with this observation",
        json_schema_extra={"example": ["conv_conversation_00000000000000000000000000"]},
    )
    id: ObservationId = Field(
        ...,
        description="Unique identifier for the observation using Twilio Type ID (TTID) format",
        json_schema_extra={"example": "mem_observation_00000000000000000000000000"},
    )
    created_at: DateTime = Field(
        ...,
        alias="createdAt",
        description="Timestamp when the observation was created",
        json_schema_extra={"example": "2025-01-15T10:30:45Z"},
    )
    updated_at: DateTime = Field(
        ...,
        alias="updatedAt",
        description="Timestamp when the observation was last updated",
        json_schema_extra={"example": "2025-01-15T10:30:45Z"},
    )
    score: Annotated[float | None, _NotNull] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Relevance score (0.0-1.0), present when results are ranked by relevance",
        json_schema_extra={"example": 0.85},
    )

    model_config = {"populate_by_name": True}


class SummaryInfo(BaseModel):
    """A summary memory derived from observations at the end of conversations."""

    source: Annotated[str | None, _NotNull] = Field(
        default=None,
        max_length=100,
        pattern=_SOURCE_PATTERN,
        description="Source system that generated the summary",
        json_schema_extra={"example": "conversations"},
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The main content of the summary",
        json_schema_extra={
            "example": "Customer discussed billing concerns and was satisfied with resolution."
        },
    )
    occurred_at: DateTime = Field(
        ...,
        alias="occurredAt",
        description="Timestamp when the summarized conversation occurred",
        json_schema_extra={"example": "2025-01-15T10:15:30Z"},
    )
    conversation_id: ConversationId = Field(
        ...,
        alias="conversationId",
        description="Unique identifier for the conversation using Twilio Type ID (TTID) format",
        json_schema_extra={"example": "conv_conversation_00000000000000000000000000"},
    )
    id: SummaryId = Field(
        ...,
        description="Unique identifier for the summary using Twilio Type ID (TTID) format",
        json_schema_extra={"example": "mem_summary_00000000000000000000000000"},
    )
    created_at: DateTime = Field(
        ...,
        alias="createdAt",
        description="Timestamp when the summary was created",
        json_schema_extra={"example": "2025-01-15T10:30:45Z"},
    )
    updated_at: DateTime = Field(
        ...,
        alias="updatedAt",
        description="Timestamp when the summary was last updated",
        json_schema_extra={"example": "2025-01-15T10:30:45Z"},
    )
    score: Annotated[float | None, _NotNull] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Relevance score (0.0-1.0), present when results are ranked by relevance",
        json_schema_extra={"example": 0.85},
    )

    model_config = {"populate_by_name": True}


class MemoryRetrievalMeta(BaseModel):
    """Metadata about the memory retrieval operation."""

    query_time: Annotated[int | None, _NotNull] = Field(
        default=None,
        alias="queryTime",
        ge=0,
        le=600000,
        description="Query execution time in milliseconds",
        json_schema_extra={"example": 156},
    )

    model_config = {"populate_by_name": True}


class MemoryRetrievalResponse(BaseModel):
    """Response from the Memory API /Recall endpoint."""

    observations: list[ObservationInfo] = Field(
        default_factory=list, max_length=100, description="Array of observation memories"
    )
    summaries: list[SummaryInfo] = Field(
        default_factory=list,
        max_length=100,
        description="Array of summary memories from end of conversations",
    )
    communications: list[MemoryCommunication] = Field(
        default_factory=list,
        max_length=100,
        description="Array of communication memories from Memory API",
    )
    meta: MemoryRetrievalMeta = Field(
        default_factory=MemoryRetrievalMeta, description="Metadata about the retrieval operation"
    )

    model_config = {"populate_by_name": True}


class ProfileResponse(BaseModel):
    """Response from the profile retrieval API."""

    id: Annotated[ProfileId | None, _NotNull] = Field(
        default=None,
        description="Unique identifier for the profile",
        json_schema_extra={"example": "mem_profile_00000000000000000000000000"},
    )
    created_at: Annotated[DateTime | None, _NotNull] = Field(
        default=None,
        alias="createdAt",
        description="Timestamp when the profile was created",
        json_schema_extra={"example": "2025-01-15T10:30:45Z"},
    )
    traits: Annotated[TraitGroups | None, _NotNull] = Field(
        default=None,
        description="Profile traits organized by trait groups",
        json_schema_extra={
            "example": {
                "Contact": {
                    "firstName": "Alyssa",
                    "lastName": "Mock",
                    "address": {
                        "street": "123 Main St",
                        "city": "San Francisco",
                        "state": "CA",
                        "postalCode": "94107",
                        "country": "US",
                    },
                }
            }
        },
    )

    model_config = {"populate_by_name": True}


class ProfileLookupRequest(BaseModel):
    """Request payload for looking up profiles by identifier."""

    id_type: str = Field(
        ...,
        alias="idType",
        min_length=2,
        max_length=30,
        description="Identifier type as configured in the service's Identity Resolution Settings",
        json_schema_extra={"example": "phone"},
    )
    value: str = Field(
        ...,
        max_length=255,
        description="Raw value captured for the identifier",
        json_schema_extra={"example": "+13175556789"},
    )

    model_config = {"populate_by_name": True}


class ProfileLookupResponse(BaseModel):
    """Response from the profile lookup API."""

    normalized_value: Annotated[str | None, _NotNull] = Field(
        default=None,
        alias="normalizedValue",
        max_length=255,
        description="Identifier value after normalization that was used for the lookup",
        json_schema_extra={"example": "+13175556789"},
    )
    profiles: list[ProfileId] = Field(
        default_factory=list,
        max_length=100,
        description="Array of profile IDs matching the identifier",
        json_schema_extra={"example": ["mem_profile_00000000000000000000000000"]},
    )

    model_config = {"populate_by_name": True}

    @field_validator("profiles", mode="before")
    @classmethod
    def _coerce_null_profiles(cls, v: Any) -> Any:
        # The spec doesn't mark `profiles` nullable, but the Lookup endpoint returns
        # `profiles: null` when nothing matches; treat it like an omitted field.
        return [] if v is None else v


class ObservationCreateRequest(BaseModel):
    """A single observation in a create-observations request."""

    content: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The main content of the observation",
    )
    occurred_at: DateTime = Field(
        ...,
        alias="occurredAt",
        description="Timestamp when the observation originally occurred",
        json_schema_extra={"example": "2025-01-15T10:15:30Z"},
    )
    source: str = Field(
        ...,
        min_length=1,
        max_length=100,
        pattern=_SOURCE_PATTERN,
        description="Source system that generated this observation",
        json_schema_extra={"example": "conversation-intelligence"},
    )
    conversation_ids: list[ConversationId] | None = Field(
        default=None,
        alias="conversationIds",
        max_length=10,
        description="Conversation IDs associated with this observation",
    )

    model_config = {"populate_by_name": True}


class CreateObservationsRequest(BaseModel):
    """Request body for the Observations endpoint (1-10 observations)."""

    observations: list[ObservationCreateRequest] = Field(..., min_length=1, max_length=10)

    model_config = {"populate_by_name": True}


class SummaryCreateRequest(BaseModel):
    """A single summary in a create-conversation-summaries request."""

    source: str | None = Field(
        default=None,
        max_length=100,
        pattern=_SOURCE_PATTERN,
        description="Source system that generated the summary",
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The main content of the summary",
    )
    occurred_at: DateTime = Field(
        ...,
        alias="occurredAt",
        description="Timestamp when the summarized conversation occurred",
    )
    conversation_id: ConversationId = Field(
        ...,
        alias="conversationId",
        description="The summarized conversation",
    )

    model_config = {"populate_by_name": True}


class CreateSummariesRequest(BaseModel):
    """Request body for the ConversationSummaries endpoint (1-10 summaries)."""

    summaries: list[SummaryCreateRequest] = Field(..., min_length=1, max_length=10)

    model_config = {"populate_by_name": True}


class CreateProfileRequest(BaseModel):
    """Request body for creating a profile."""

    traits: TraitGroups | None = Field(default=None, description="Profile traits by trait group")

    model_config = {"populate_by_name": True}


class CreateAcceptedResponse(BaseModel):
    """202 response from the Observations and ConversationSummaries endpoints."""

    message: str = Field(..., min_length=1, max_length=255, description="Confirmation message")

    model_config = {"populate_by_name": True}


class CreateProfileResponse(BaseModel):
    """202 response from creating a profile."""

    id: ProfileId = Field(..., description="Canonical profile ID")
    message: str = Field(..., max_length=255, description="Confirmation message")

    model_config = {"populate_by_name": True}
