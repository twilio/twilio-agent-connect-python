"""Tests for Memory API models."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from tac.models.memory import (
    MemoryCommunication,
    MemoryCommunicationContent,
    MemoryParticipant,
    MemoryRetrievalMeta,
    ObservationInfo,
    ProfileLookupResponse,
    ProfileResponse,
    SummaryInfo,
)


class TestMemoryModels:
    """Test Pydantic models for Memory API."""

    def test_memory_participant_with_customer_type(self):
        """Test MemoryParticipant with CUSTOMER type."""
        participant_data = {
            "id": "conv_participant_00000000000000000000000123",
            "name": "John Doe",
            "address": "+12025551234",
            "channel": "SMS",
            "type": "CUSTOMER",
            "profileId": "mem_profile_00000000000000000000000123",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_00000000000000000000000123"
        assert participant.name == "John Doe"
        assert participant.type == "CUSTOMER"
        assert participant.profile_id == "mem_profile_00000000000000000000000123"

    def test_memory_participant_with_agent_type(self):
        """Test MemoryParticipant with AGENT type."""
        participant_data = {
            "id": "conv_participant_0000000000000000000000agnt",
            "name": "Agent Bot",
            "address": "+18887608751",
            "channel": "SMS",
            "type": "AGENT",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_0000000000000000000000agnt"
        assert participant.type == "AGENT"
        assert participant.name == "Agent Bot"

    def test_memory_participant_with_unknown_type(self):
        """Test MemoryParticipant with UNKNOWN type."""
        participant_data = {
            "id": "conv_participant_00000000000000000000unknwn",
            "name": "Unknown Entity",
            "address": "unknown@example.com",
            "channel": "EMAIL",
            "type": "UNKNOWN",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_00000000000000000000unknwn"
        assert participant.type == "UNKNOWN"
        assert participant.name == "Unknown Entity"

    def test_memory_participant_with_ai_agent_type(self):
        """Test MemoryParticipant with AI_AGENT type."""
        participant_data = {
            "id": "conv_participant_000000000000000000000000ai",
            "name": "AI Assistant",
            "address": "ai@chat.example.com",
            "channel": "CHAT",
            "type": "AI_AGENT",
            "profileId": "mem_profile_000000000000000000000ai123",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_000000000000000000000000ai"
        assert participant.type == "AI_AGENT"
        assert participant.profile_id == "mem_profile_000000000000000000000ai123"

    def test_memory_participant_with_human_agent_type(self):
        """Test MemoryParticipant with HUMAN_AGENT type."""
        participant_data = {
            "id": "conv_participant_0000000000000000000000humn",
            "name": "Support Agent",
            "address": "+15551234567",
            "channel": "VOICE",
            "type": "HUMAN_AGENT",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_0000000000000000000000humn"
        assert participant.type == "HUMAN_AGENT"
        assert participant.name == "Support Agent"

    def test_memory_participant_all_types(self):
        """Test MemoryParticipant accepts all valid participant types."""
        valid_types = ["HUMAN_AGENT", "CUSTOMER", "AI_AGENT", "AGENT", "UNKNOWN"]

        for index, participant_type in enumerate(valid_types):
            participant_data = {
                "id": f"conv_participant_{index:026d}",
                "name": f"{participant_type} Participant",
                "address": "+12025551234",
                "channel": "SMS",
                "type": participant_type,
            }

            participant = MemoryParticipant(**participant_data)
            assert participant.type == participant_type

    def test_memory_participant_without_type(self):
        """Test MemoryParticipant with type=None (optional field)."""
        participant_data = {
            "id": "conv_participant_00000000000000000000000123",
            "name": "John Doe",
            "address": "+12025551234",
            "channel": "SMS",
        }

        participant = MemoryParticipant(**participant_data)

        assert participant.id == "conv_participant_00000000000000000000000123"
        assert participant.type is None

    def test_memory_participant_serialization(self):
        """Test MemoryParticipant serializes correctly with AGENT type."""
        participant = MemoryParticipant(
            id="conv_participant_0000000000000000000000agnt",
            name="Agent System",
            address="+18887608751",
            channel="SMS",
            type="AGENT",
            profile_id="mem_profile_000000000000000000000agent",
        )

        payload = participant.model_dump(by_alias=True, exclude_none=True)

        assert payload["id"] == "conv_participant_0000000000000000000000agnt"
        assert payload["type"] == "AGENT"
        assert payload["profileId"] == "mem_profile_000000000000000000000agent"
        assert "profile_id" not in payload  # Should use alias


class TestProfileLookupResponse:
    """Conversation Memory's Lookup endpoint returns `profiles` as optional per its OpenAPI
    spec, so null and omitted variants must both parse to an empty list."""

    def test_accepts_null_profiles(self):
        response = ProfileLookupResponse.model_validate(
            {"normalizedValue": "+13175556789", "profiles": None}
        )
        assert response.profiles == []

    def test_accepts_missing_profiles(self):
        response = ProfileLookupResponse.model_validate({"normalizedValue": "+13175556789"})
        assert response.profiles == []

    def test_accepts_populated_profiles(self):
        response = ProfileLookupResponse.model_validate(
            {
                "normalizedValue": "+13175556789",
                "profiles": ["mem_profile_00000000000000000000000000"],
            }
        )
        assert response.profiles == ["mem_profile_00000000000000000000000000"]


class TestExplicitNullRejected:
    """The spec marks none of these optional response fields nullable: the API omits them
    instead. An absent field defaults to `None`; an explicit `null` is rejected, the same as
    the TypeScript SDK."""

    _PARTICIPANT = {
        "id": "conv_participant_00000000000000000000000123",
        "name": "John Doe",
        "address": "+12025551234",
        "channel": "SMS",
    }
    _COMMUNICATION = {
        "id": "conv_communication_00000000000000000000000123",
        "author": _PARTICIPANT,
        "content": {"text": "hi"},
        "recipients": [],
    }
    _OBSERVATION = {
        "content": "Prefers email",
        "occurredAt": "2025-01-15T10:15:30Z",
        "source": "conversational-intelligence",
        "id": "mem_observation_00000000000000000000000123",
        "createdAt": "2025-01-15T10:15:30Z",
        "updatedAt": "2025-01-15T10:15:30Z",
    }
    _SUMMARY = {
        "content": "Asked about billing",
        "occurredAt": "2025-01-15T10:15:30Z",
        "conversationId": "conv_conversation_00000000000000000000000123",
        "id": "mem_summary_00000000000000000000000123",
        "createdAt": "2025-01-15T10:15:30Z",
        "updatedAt": "2025-01-15T10:15:30Z",
    }

    @pytest.mark.parametrize(
        ("model", "base", "field"),
        [
            (MemoryParticipant, _PARTICIPANT, "type"),
            (MemoryParticipant, _PARTICIPANT, "profileId"),
            (MemoryParticipant, _PARTICIPANT, "deliveryStatus"),
            (MemoryCommunicationContent, {}, "text"),
            (MemoryCommunication, _COMMUNICATION, "channelId"),
            (MemoryCommunication, _COMMUNICATION, "createdAt"),
            (MemoryCommunication, _COMMUNICATION, "updatedAt"),
            (ObservationInfo, _OBSERVATION, "conversationIds"),
            (ObservationInfo, _OBSERVATION, "score"),
            (SummaryInfo, _SUMMARY, "source"),
            (SummaryInfo, _SUMMARY, "score"),
            (MemoryRetrievalMeta, {}, "queryTime"),
            (ProfileResponse, {}, "id"),
            (ProfileResponse, {}, "createdAt"),
            (ProfileResponse, {}, "traits"),
            (ProfileLookupResponse, {}, "normalizedValue"),
        ],
    )
    def test_absent_is_none_but_null_is_rejected(
        self, model: type[BaseModel], base: dict[str, Any], field: str
    ) -> None:
        parsed = model.model_validate(base)
        attr = next(n for n, f in model.model_fields.items() if (f.alias or n) == field)
        assert getattr(parsed, attr) is None

        with pytest.raises(ValidationError, match="must not be null"):
            model.model_validate({**base, field: None})
