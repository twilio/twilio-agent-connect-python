"""Tests for how ``MemoryClient.retrieve_memory`` handles bad /Recall responses.

A single malformed item (bad field value or missing required field) must not
collapse the entire response to empty; valid items should still be returned.
A failed request, a response that isn't a JSON object, or one missing the
`observations`/`summaries`/`communications` arrays or `meta.queryTime` the spec
requires raises, so
``TAC.retrieve_memory`` can fall back to Conversation Orchestrator.
"""

from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from tac.context.memory import MemoryClient
from tac.models.memory import MemoryRetrievalResponse

OBS_1 = "mem_observation_00000000000000000000000001"
OBS_2 = "mem_observation_00000000000000000000000002"
SUM_1 = "mem_summary_00000000000000000000000001"
SUM_2 = "mem_summary_00000000000000000000000002"
COMM_1 = "conv_communication_00000000000000000000000001"
COMM_2 = "conv_communication_00000000000000000000000002"
COMM_BAD = "conv_communication_0000000000000000000000000b"
PROFILE_ID = "mem_profile_00000000000000000000000001"


def _make_client() -> MemoryClient:
    return MemoryClient(
        store_id="mem_store_01abc",
        api_key="SK123",
        api_secret="secret",
    )


def _valid_observation(obs_id: str) -> dict:
    return {
        "content": "Customer prefers email contact.",
        "source": "conversational-intelligence",
        "id": obs_id,
        "occurredAt": "2025-01-15T10:15:30Z",
        "createdAt": "2025-01-15T10:30:45Z",
        "updatedAt": "2025-01-15T10:30:45Z",
    }


def _valid_summary(summary_id: str) -> dict:
    return {
        "content": "Customer resolved a billing issue.",
        "id": summary_id,
        "conversationId": "conv_conversation_00000000000000000000000001",
        "occurredAt": "2025-01-15T10:15:30Z",
        "createdAt": "2025-01-15T10:30:45Z",
        "updatedAt": "2025-01-15T10:30:45Z",
    }


def _valid_communication(comm_id: str) -> dict:
    return {
        "id": comm_id,
        "author": {
            "id": "conv_participant_00000000000000000000000001",
            "name": "John Doe",
            "address": "+12025551234",
            "channel": "SMS",
        },
        "content": {"text": "Hello"},
        "recipients": [],
        "createdAt": "2025-01-15T10:15:30Z",
    }


async def _call_retrieve(recall_payload: dict) -> MemoryRetrievalResponse:
    client = _make_client()

    mock_response = Mock()
    mock_response.json.return_value = recall_payload
    mock_response.raise_for_status = Mock()

    mock_http = AsyncMock()
    mock_http.post = AsyncMock(return_value=mock_response)

    mock_client = Mock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_http)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("httpx.AsyncClient", return_value=mock_client):
        return await client.retrieve_memory(profile_id=PROFILE_ID)


class TestRecallParsingResilience:
    @pytest.mark.asyncio
    async def test_invalid_observation_does_not_drop_valid_items(self) -> None:
        payload = {
            "observations": [
                _valid_observation(OBS_1),
                {"content": "missing required id and timestamps"},  # invalid
                _valid_observation(OBS_2),
            ],
            "summaries": [_valid_summary(SUM_1)],
            "communications": [_valid_communication(COMM_1)],
            "meta": {"queryTime": 100},
        }

        result = await _call_retrieve(payload)

        # The two valid observations survive; the invalid one is dropped.
        assert [o.id for o in result.observations] == [
            OBS_1,
            OBS_2,
        ]
        # Other sections are untouched.
        assert [s.id for s in result.summaries] == [SUM_1]
        assert [c.id for c in result.communications] == [COMM_1]
        assert result.meta.query_time == 100

    @pytest.mark.asyncio
    async def test_invalid_summary_does_not_drop_valid_items(self) -> None:
        payload = {
            "observations": [],
            "summaries": [
                _valid_summary(SUM_1),
                {"content": ""},  # invalid: content min_length=1, missing id/timestamps
                _valid_summary(SUM_2),
            ],
            "communications": [],
            "meta": {"queryTime": 100},
        }

        result = await _call_retrieve(payload)

        assert [s.id for s in result.summaries] == [SUM_1, SUM_2]

    @pytest.mark.asyncio
    async def test_invalid_communication_does_not_drop_valid_items(self) -> None:
        payload = {
            "observations": [],
            "summaries": [],
            "communications": [
                _valid_communication(COMM_1),
                {"id": COMM_BAD},  # invalid: missing author/content/recipients
                _valid_communication(COMM_2),
            ],
            "meta": {"queryTime": 100},
        }

        result = await _call_retrieve(payload)

        assert [c.id for c in result.communications] == [
            COMM_1,
            COMM_2,
        ]

    @pytest.mark.asyncio
    async def test_invalid_meta_raises(self) -> None:
        payload = {
            "observations": [_valid_observation(OBS_1)],
            "summaries": [_valid_summary(SUM_1)],
            "communications": [_valid_communication(COMM_1)],
            "meta": {"queryTime": "not-a-number"},  # invalid: queryTime must be an int
        }

        # The spec requires meta.queryTime, so an invalid meta rejects the whole response
        # (and TAC falls back to Conversation Orchestrator) rather than defaulting it.
        with pytest.raises(ValueError, match="Invalid Conversation Memory Recall meta"):
            await _call_retrieve(payload)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("drop", "match"),
        [
            ("observations", "'observations' must be an array"),
            ("summaries", "'summaries' must be an array"),
            ("communications", "'communications' must be an array"),
            ("meta", "missing meta.queryTime"),
        ],
    )
    async def test_missing_required_field_raises(self, drop: str, match: str) -> None:
        payload = {
            "observations": [],
            "summaries": [],
            "communications": [],
            "meta": {"queryTime": 100},
        }
        del payload[drop]

        with pytest.raises(ValueError, match=match):
            await _call_retrieve(payload)


class TestRecallFailures:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response", "error"),
        [
            (httpx.Response(503), httpx.HTTPStatusError),
            (httpx.Response(200, text="not json"), ValueError),
            (httpx.Response(200, json=["not", "an", "object"]), ValueError),
        ],
        ids=["http-error", "invalid-json", "not-an-object"],
    )
    async def test_failed_recall_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        response: httpx.Response,
        error: type[Exception],
    ) -> None:
        original = httpx.AsyncClient
        transport = httpx.MockTransport(lambda request: response)
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **k: original(*a, **{**k, "transport": transport}),
        )

        with pytest.raises(error):
            await _make_client().retrieve_memory(profile_id=PROFILE_ID)
