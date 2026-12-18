"""Tests for ConversationClient and related models."""

from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from tac.context.conversation import ConversationClient
from tac.models.conversation import (
    ActionChannelSettings,
    ActionParticipantRef,
    ActionResponse,
    ActionTextContent,
    Communication,
    CommunicationContent,
    CommunicationParticipant,
    CommunicationRequest,
    ConversationRequest,
    ConversationResponse,
    ParticipantAddress,
    ParticipantRequest,
    ParticipantResponse,
    SendMessageActionPayload,
    SendMessageActionRequest,
)


class TestConversationModels:
    """Test Pydantic models for conversation API."""

    def test_response_metadata_drops_non_string_entries(self):
        """Metadata written by other tools may hold non-strings; they are dropped."""
        response = ConversationResponse.model_validate(
            {"id": "CH1", "accountId": "AC1", "metadata": {"n": 1, "x": None, "ok": "yes"}}
        )

        assert response.metadata == {"ok": "yes"}

    def test_response_metadata_keeps_string_entries_and_none(self):
        with_strings = ConversationResponse.model_validate(
            {"id": "CH1", "accountId": "AC1", "metadata": {"a": "1", "b": "2"}}
        )
        without = ConversationResponse.model_validate({"id": "CH1", "accountId": "AC1"})

        assert with_strings.metadata == {"a": "1", "b": "2"}
        assert without.metadata is None

    def test_response_metadata_that_is_not_a_dict_becomes_none(self):
        response = ConversationResponse.model_validate(
            {"id": "CH1", "accountId": "AC1", "metadata": ["a", "b"]}
        )

        assert response.metadata is None

    def test_conversation_configuration_grouping_types(self):
        """Test ConversationConfiguration accepts all valid grouping types."""
        from tac.models.conversation import ConversationConfiguration

        # Test all three valid grouping types
        grouping_types = [
            "GROUP_BY_PROFILE",
            "GROUP_BY_PARTICIPANT_ADDRESSES",
            "GROUP_BY_PARTICIPANT_ADDRESSES_AND_CHANNEL_TYPE",
        ]

        for grouping_type in grouping_types:
            config_data = {
                "id": "conv_configuration_test0000000000000000000000",
                "description": f"Test config with {grouping_type}",
                "conversationGroupingType": grouping_type,
                "memoryStoreId": "MGtest123",
            }

            config = ConversationConfiguration(**config_data)

            assert config.conversation_grouping_type == grouping_type
            assert config.id == "conv_configuration_test0000000000000000000000"
            assert config.memory_store_id == "MGtest123"

            # Verify model_dump uses alias
            payload = config.model_dump(by_alias=True, exclude_none=True)
            assert payload["conversationGroupingType"] == grouping_type

    def test_conversation_response_model(self):
        """Test ConversationResponse model with all fields."""
        response_data = {
            "id": "CH123456",
            "account_id": "AC123456",
            "configuration_id": "conv_configuration_test1230000000000000000000",
            "status": "ACTIVE",
            "name": "Test Conversation",
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T01:00:00Z",
        }

        conversation = ConversationResponse(**response_data)

        assert conversation.id == "CH123456"
        assert conversation.account_id == "AC123456"
        assert conversation.configuration_id == "conv_configuration_test1230000000000000000000"
        assert conversation.status == "ACTIVE"
        assert conversation.name == "Test Conversation"
        assert conversation.created_at == "2025-01-01T00:00:00Z"
        assert conversation.updated_at == "2025-01-01T01:00:00Z"

    def test_conversation_response_minimal_fields(self):
        """Test ConversationResponse with only required fields."""
        response_data = {
            "id": "CH123456",
            "account_id": "AC123456",
        }

        conversation = ConversationResponse(**response_data)

        assert conversation.id == "CH123456"
        assert conversation.account_id == "AC123456"
        assert conversation.configuration_id is None
        assert conversation.status is None
        assert conversation.name is None
        assert conversation.created_at is None
        assert conversation.updated_at is None

    def test_conversation_request_model(self):
        """Test ConversationRequest model with all fields."""
        request_data = {
            "configuration_id": "conv_configuration_test1230000000000000000000",
            "name": "Test Conversation",
        }

        request = ConversationRequest(**request_data)

        assert request.configuration_id == "conv_configuration_test1230000000000000000000"
        assert request.name == "Test Conversation"

    def test_conversation_request_minimal(self):
        """Test ConversationRequest with only required fields."""
        request = ConversationRequest(
            configuration_id="conv_configuration_test1230000000000000000000"
        )

        assert request.configuration_id == "conv_configuration_test1230000000000000000000"
        assert request.name is None

    def test_participant_request_model(self):
        """Test ParticipantRequest model with all fields."""
        request_data = {
            "name": "John Doe",
            "type": "CUSTOMER",
            "profile_id": "profile_123",
            "addresses": [{"channel": "SMS", "address": "+15551234567"}],
        }

        request = ParticipantRequest(**request_data)

        assert request.name == "John Doe"
        assert request.type == "CUSTOMER"
        assert request.profile_id == "profile_123"
        assert len(request.addresses) == 1
        assert request.addresses[0].channel == "SMS"
        assert request.addresses[0].address == "+15551234567"

    def test_participant_request_minimal(self):
        """Test ParticipantRequest with no fields (all optional)."""
        request = ParticipantRequest()

        assert request.name is None
        assert request.type is None
        assert request.profile_id is None
        assert request.addresses == []

    def test_participant_request_model_dump(self):
        """Test ParticipantRequest model_dump excludes None values."""
        request = ParticipantRequest(name="John", profile_id="profile_123")

        payload = request.model_dump(by_alias=True, exclude_none=True)

        # addresses has default_factory=list, so it's included as empty list
        assert payload == {"name": "John", "profileId": "profile_123", "addresses": []}
        assert "type" not in payload

    def test_participant_response_model(self):
        """Test ParticipantResponse model with all fields."""
        response_data = {
            "id": "MB123456",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "John Doe",
            "type": "CUSTOMER",
            "profileId": "profile_123",
            "addresses": [{"channel": "SMS", "address": "+15551234567"}],
            "createdAt": "2025-01-01T00:00:00Z",
            "updatedAt": "2025-01-01T01:00:00Z",
        }

        participant = ParticipantResponse(**response_data)

        assert participant.id == "MB123456"
        assert participant.conversation_id == "CH123456"
        assert participant.account_id == "AC123456"
        assert participant.name == "John Doe"
        assert participant.type == "CUSTOMER"
        assert participant.profile_id == "profile_123"
        assert len(participant.addresses) == 1
        assert participant.addresses[0].channel == "SMS"
        assert participant.addresses[0].address == "+15551234567"
        assert participant.created_at == "2025-01-01T00:00:00Z"
        assert participant.updated_at == "2025-01-01T01:00:00Z"

    def test_participant_response_minimal_fields(self):
        """Test ParticipantResponse with only required fields."""
        response_data = {
            "id": "MB123456",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "Participant",
        }

        participant = ParticipantResponse(**response_data)

        assert participant.id == "MB123456"
        assert participant.conversation_id == "CH123456"
        assert participant.account_id == "AC123456"
        assert participant.name == "Participant"
        assert participant.type is None
        assert participant.profile_id is None
        assert participant.addresses == []
        assert participant.created_at is None
        assert participant.updated_at is None

    def test_participant_request_with_agent_type(self):
        """Test ParticipantRequest accepts AGENT type."""
        request = ParticipantRequest(
            name="Agent Bot",
            type="AGENT",
            profile_id="profile_agent_123",
        )

        assert request.type == "AGENT"
        payload = request.model_dump(by_alias=True, exclude_none=True)
        assert payload["type"] == "AGENT"

    def test_participant_request_with_unknown_type(self):
        """Test ParticipantRequest accepts UNKNOWN type."""
        request = ParticipantRequest(
            name="Unknown Participant",
            type="UNKNOWN",
        )

        assert request.type == "UNKNOWN"
        payload = request.model_dump(by_alias=True, exclude_none=True)
        assert payload["type"] == "UNKNOWN"

    def test_participant_response_with_agent_type(self):
        """Test ParticipantResponse validates webhook payload with AGENT type."""
        # Simulates webhook payload from API with new AGENT type
        response_data = {
            "id": "MB123456",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "Agent System",
            "type": "AGENT",
            "addresses": [{"channel": "SMS", "address": "+18887608751"}],
        }

        participant = ParticipantResponse(**response_data)

        assert participant.id == "MB123456"
        assert participant.type == "AGENT"
        assert participant.name == "Agent System"

    def test_participant_response_with_unknown_type(self):
        """Test ParticipantResponse validates webhook payload with UNKNOWN type."""
        # Simulates webhook payload from API with new UNKNOWN type
        response_data = {
            "id": "MB123456",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "Unknown Entity",
            "type": "UNKNOWN",
        }

        participant = ParticipantResponse(**response_data)

        assert participant.id == "MB123456"
        assert participant.type == "UNKNOWN"
        assert participant.name == "Unknown Entity"

    def test_participant_response_all_types(self):
        """Test ParticipantResponse accepts all valid participant types."""
        valid_types = ["HUMAN_AGENT", "CUSTOMER", "AI_AGENT", "AGENT", "UNKNOWN"]

        for participant_type in valid_types:
            response_data = {
                "id": f"MB_{participant_type}",
                "conversationId": "CH123456",
                "accountId": "AC123456",
                "name": f"{participant_type} Participant",
                "type": participant_type,
            }

            participant = ParticipantResponse(**response_data)
            assert participant.type == participant_type

    def test_communication_request_model(self):
        """Test CommunicationRequest model with all fields."""
        request_data = {
            "author": {
                "address": "+12025551234",
                "channel": "SMS",
                "participantId": "comms_participant_01k1etx3jbfx88476ccja0889c",
            },
            "content": {"type": "TEXT", "text": "Hello World!"},
            "recipients": [
                {
                    "address": "+12025551234",
                    "channel": "SMS",
                    "participantId": "comms_participant_01k1etx3jbfx88476ccja0889c",
                }
            ],
        }

        request = CommunicationRequest(**request_data)

        assert request.author.address == "+12025551234"
        assert request.author.channel == "SMS"
        assert request.author.participant_id == "comms_participant_01k1etx3jbfx88476ccja0889c"
        assert request.content.text == "Hello World!"
        assert len(request.recipients) == 1
        assert request.recipients[0].address == "+12025551234"

    def test_communication_request_model_dump(self):
        """Test CommunicationRequest model_dump with alias mapping."""
        author = CommunicationParticipant(
            address="+12025551234",
            channel="SMS",
            participantId="comms_participant_123",
        )
        content = CommunicationContent(type="TEXT", text="Hello World!")
        recipient = CommunicationParticipant(
            address="+12025555678", channel="SMS", participantId="comms_participant_456"
        )
        request = CommunicationRequest(author=author, content=content, recipients=[recipient])

        payload = request.model_dump(by_alias=True, exclude_none=True)

        assert payload == {
            "author": {
                "address": "+12025551234",
                "channel": "SMS",
                "participantId": "comms_participant_123",
            },
            "content": {"type": "TEXT", "text": "Hello World!"},
            "recipients": [
                {
                    "address": "+12025555678",
                    "channel": "SMS",
                    "participantId": "comms_participant_456",
                }
            ],
        }

    def test_communication_response_model(self):
        """Test Communication model with all fields."""
        response_data = {
            "id": "comms_communication_01k1etk2y5f1y9fpe2epfdtvv2",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "author": {
                "address": "+12025551234",
                "channel": "SMS",
                "participantId": "comms_participant_01k1etx3jbfx88476ccja0889c",
            },
            "content": {"type": "TEXT", "text": "Hello World!"},
            "channelId": "SM123456",
            "recipients": [
                {
                    "address": "+12025551234",
                    "channel": "SMS",
                    "participantId": "comms_participant_01k1etx3jbfx88476ccja0889c",
                    "deliveryStatus": "INITIATED",
                }
            ],
            "createdAt": "2019-08-24T14:15:22Z",
            "updatedAt": "2019-08-24T14:15:22Z",
        }

        response = Communication(**response_data)

        assert response.id == "comms_communication_01k1etk2y5f1y9fpe2epfdtvv2"
        assert response.conversation_id == "CH123456"
        assert response.account_id == "AC123456"
        assert response.author.address == "+12025551234"
        assert response.content.text == "Hello World!"
        assert response.channel_id == "SM123456"
        assert len(response.recipients) == 1
        assert response.created_at == "2019-08-24T14:15:22Z"
        assert response.updated_at == "2019-08-24T14:15:22Z"

    def test_conversation_response_parses_metadata(self):
        response = ConversationResponse(
            **{"id": "CH1", "accountId": "AC1", "metadata": {"appointment_id": "apt_42"}}
        )
        assert response.metadata == {"appointment_id": "apt_42"}

    def test_conversation_response_metadata_defaults_to_none(self):
        assert ConversationResponse(**{"id": "CH1", "accountId": "AC1"}).metadata is None


class TestConversationClient:
    """Test ConversationClient API interactions."""

    def test_client_initialization(self):
        """Test ConversationClient initialization."""
        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        assert client.base_url == "https://conversations.twilio.com"
        assert client.configuration_id == "conv_configuration_test1230000000000000000000"
        assert client.api_key == "SK123456"
        assert client.api_secret == "test_token"

    def test_client_initialization_with_region(self):
        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
            region="au1",
        )
        assert client.base_url == "https://conversations.au1.twilio.com"

    def test_client_initialization_without_region(self):
        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )
        assert client.base_url == "https://conversations.twilio.com"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_conversation_success(self, mock_async_client_class):
        """Test successful conversation creation."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "CH123456",
            "accountId": "AC123456",
            "configurationId": "conv_configuration_test1230000000000000000000",
            "status": "ACTIVE",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.create_conversation()

        # Verify API call
        mock_client.post.assert_called_once_with(
            "https://conversations.twilio.com/v2/Conversations",
            json={"configurationId": "conv_configuration_test1230000000000000000000"},
        )

        # Verify response
        assert isinstance(result, ConversationResponse)
        assert result.id == "CH123456"
        assert result.account_id == "AC123456"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_conversation_with_parameters(self, mock_async_client_class):
        """Test conversation creation with optional parameters."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "CH123456",
            "accountId": "AC123456",
            "configurationId": "conv_configuration_test1230000000000000000000",
            "name": "Customer Support",
            "status": "ACTIVE",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.create_conversation(name="Customer Support")

        # Verify API call includes all parameters
        mock_client.post.assert_called_once_with(
            "https://conversations.twilio.com/v2/Conversations",
            json={
                "configurationId": "conv_configuration_test1230000000000000000000",
                "name": "Customer Support",
            },
        )

        # Verify response
        assert isinstance(result, ConversationResponse)
        assert result.id == "CH123456"
        assert result.name == "Customer Support"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_conversation_api_error(self, mock_async_client_class):
        """Test create_conversation handles API errors."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.HTTPError("API Error"))
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with pytest.raises(httpx.HTTPError, match="API Error"):
            await client.create_conversation()

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_update_participant_success(self, mock_async_client_class):
        """Test update_participant promotes to AI_AGENT and returns updated record."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "conv_participant_01",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "+15551234567",
            "type": "AI_AGENT",
            "addresses": [{"channel": "SMS", "address": "+15551234567"}],
            "createdAt": "2025-01-01T00:00:00Z",
            "updatedAt": "2025-01-01T01:00:00Z",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.put = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.update_participant(
            conversation_id="CH123456",
            participant_id="conv_participant_01",
            participant_type="AI_AGENT",
            addresses=[ParticipantAddress(channel="SMS", address="+15551234567")],
            name="+15551234567",
        )

        expected_url = (
            "https://conversations.twilio.com/v2/Conversations/CH123456"
            "/Participants/conv_participant_01"
        )
        mock_client.put.assert_called_once_with(
            expected_url,
            json={
                "name": "+15551234567",
                "type": "AI_AGENT",
                "addresses": [{"channel": "SMS", "address": "+15551234567"}],
            },
        )

        assert isinstance(result, ParticipantResponse)
        assert result.id == "conv_participant_01"
        assert result.type == "AI_AGENT"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_update_participant_api_error(self, mock_async_client_class):
        """Test update_participant surfaces API errors."""
        mock_client = AsyncMock()
        mock_client.put = AsyncMock(side_effect=httpx.HTTPError("API Error"))
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with pytest.raises(httpx.HTTPError, match="API Error"):
            await client.update_participant(
                conversation_id="CH123456",
                participant_id="conv_participant_01",
                participant_type="CUSTOMER",
                addresses=[ParticipantAddress(channel="SMS", address="+15551234567")],
            )

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_add_participant_posts_ai_agent(self, mock_async_client_class):
        """add_participant POSTs to the Participants collection with alias keys."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "conv_participant_new",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "+15551234567",
            "type": "AI_AGENT",
            "addresses": [{"channel": "SMS", "address": "+15551234567"}],
            "createdAt": "2025-01-01T00:00:00Z",
            "updatedAt": "2025-01-01T00:00:00Z",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.add_participant(
            conversation_id="CH123456",
            addresses=[ParticipantAddress(channel="SMS", address="+15551234567")],
            participant_type="AI_AGENT",
        )

        expected_url = "https://conversations.twilio.com/v2/Conversations/CH123456/Participants"
        mock_client.post.assert_called_once_with(
            expected_url,
            json={
                "addresses": [{"channel": "SMS", "address": "+15551234567"}],
                "type": "AI_AGENT",
            },
        )
        assert isinstance(result, ParticipantResponse)
        assert result.id == "conv_participant_new"
        assert result.type == "AI_AGENT"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_add_participant_omits_none_fields(self, mock_async_client_class):
        """add_participant uses exclude_none so unset channelId etc. don't leak."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "conv_participant_new",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "name": "+15551234567",
            "type": "AI_AGENT",
            "addresses": [{"channel": "SMS", "address": "+15551234567"}],
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        await client.add_participant(
            conversation_id="CH123456",
            addresses=[ParticipantAddress(channel="SMS", address="+15551234567")],
            participant_type="AI_AGENT",
        )

        sent_json = mock_client.post.call_args.kwargs["json"]
        assert "channelId" not in sent_json["addresses"][0]
        assert sent_json["addresses"][0] == {"channel": "SMS", "address": "+15551234567"}

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_add_participant_surfaces_http_errors(self, mock_async_client_class):
        """add_participant surfaces HTTPStatusError (e.g. 409) so callers can handle it."""
        mock_response = Mock()
        mock_response.status_code = 409
        http_error = httpx.HTTPStatusError(
            "409 Conflict",
            request=Mock(),
            response=mock_response,
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=http_error)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with pytest.raises(httpx.HTTPStatusError):
            await client.add_participant(
                conversation_id="CH123456",
                addresses=[ParticipantAddress(channel="SMS", address="+15551234567")],
                participant_type="AI_AGENT",
            )

    def test_conversation_client_uses_correct_headers(self):
        """Test that ConversationClient stores authentication credentials."""
        # Credentials are stored as instance variables and passed to httpx.AsyncClient
        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        # Verify credentials are stored
        assert client.api_key == "SK123456"
        assert client.api_secret == "test_token"
        # Note: These credentials are passed to httpx.AsyncClient as auth=(api_key, api_secret)

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_conversation_client_constructs_correct_url(self, mock_async_client_class):
        """Test that ConversationClient constructs correct service-scoped URLs."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "CH123456",
            "account_id": "AC123456",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test9990000000000000000000",
        )

        # Test create_conversation URL
        await client.create_conversation()
        assert (
            mock_client.post.call_args[0][0] == "https://conversations.twilio.com/v2/Conversations"
        )

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_communication_success(self, mock_async_client_class):
        """Test successful communication addition."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "comms_communication_01k1etk2y5f1y9fpe2epfdtvv2",
            "conversationId": "CH123456",
            "accountId": "AC123456",
            "author": {
                "address": "+12025551234",
                "channel": "SMS",
                "participantId": "comms_participant_123",
            },
            "content": {"type": "TEXT", "text": "Hello World!"},
            "channelId": "SM123456",
            "recipients": [
                {
                    "address": "+12025555678",
                    "channel": "SMS",
                    "participantId": "comms_participant_456",
                    "deliveryStatus": "INITIATED",
                }
            ],
            "createdAt": "2019-08-24T14:15:22Z",
            "updatedAt": "2019-08-24T14:15:22Z",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        # Create communication request
        author = CommunicationParticipant(
            address="+12025551234", channel="SMS", participantId="comms_participant_123"
        )
        content = CommunicationContent(type="TEXT", text="Hello World!")
        recipient = CommunicationParticipant(
            address="+12025555678", channel="SMS", participantId="comms_participant_456"
        )
        comm_request = CommunicationRequest(author=author, content=content, recipients=[recipient])

        result = await client.create_communication(
            conversation_id="CH123456", communication_request=comm_request
        )

        # Verify API call
        expected_url = "https://conversations.twilio.com/v2/Conversations/CH123456/Communications"
        mock_client.post.assert_called_once()
        assert mock_client.post.call_args[0][0] == expected_url

        # Verify request payload
        payload = mock_client.post.call_args[1]["json"]
        assert payload["author"]["address"] == "+12025551234"
        assert payload["content"]["text"] == "Hello World!"
        assert len(payload["recipients"]) == 1

        # Verify response
        assert isinstance(result, Communication)
        assert result.id == "comms_communication_01k1etk2y5f1y9fpe2epfdtvv2"
        assert result.author.address == "+12025551234"
        assert result.content.text == "Hello World!"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_communication_api_error(self, mock_async_client_class):
        """Test create_communication handles API errors."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.HTTPError("API Error"))
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        # Create communication request
        author = CommunicationParticipant(
            address="+12025551234", channel="SMS", participantId="comms_participant_123"
        )
        content = CommunicationContent(type="TEXT", text="Hello World!")
        recipient = CommunicationParticipant(
            address="+12025555678", channel="SMS", participantId="comms_participant_456"
        )
        comm_request = CommunicationRequest(author=author, content=content, recipients=[recipient])

        with pytest.raises(httpx.HTTPError, match="API Error"):
            await client.create_communication(
                conversation_id="CH123456", communication_request=comm_request
            )

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_list_communications_success(self, mock_async_client_class):
        """Test successful communications list retrieval."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "communications": [
                {
                    "id": "comms_communication_01",
                    "conversationId": "CH123456",
                    "accountId": "AC123456",
                    "serviceId": "IS123456",
                    "author": {
                        "address": "+12025551234",
                        "channel": "SMS",
                        "participantId": "comms_participant_123",
                    },
                    "content": {"type": "TEXT", "text": "Hello"},
                    "recipients": [
                        {
                            "address": "+12025555678",
                            "channel": "SMS",
                            "participantId": "comms_participant_456",
                        }
                    ],
                    "createdAt": "2019-08-24T14:15:22Z",
                    "updatedAt": "2019-08-24T14:15:22Z",
                },
                {
                    "id": "comms_communication_02",
                    "conversationId": "CH123456",
                    "accountId": "AC123456",
                    "serviceId": "IS123456",
                    "author": {
                        "address": "+12025555678",
                        "channel": "SMS",
                        "participantId": "comms_participant_456",
                    },
                    "content": {"type": "TEXT", "text": "World"},
                    "recipients": [
                        {
                            "address": "+12025551234",
                            "channel": "SMS",
                            "participantId": "comms_participant_123",
                        }
                    ],
                    "createdAt": "2019-08-24T14:16:22Z",
                    "updatedAt": "2019-08-24T14:16:22Z",
                },
            ],
            "meta": {
                "key": "items",
                "pageSize": 20,
                "previousToken": None,
                "nextToken": "eyJwYWdlIjoyLCJxdWVyeSI6ImJvb2tzIn0=",
            },
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.list_communications(conversation_id="CH123456")

        # Verify API call
        expected_url = "https://conversations.twilio.com/v2/Conversations/CH123456/Communications"
        mock_client.get.assert_called_once_with(expected_url, params={})

        # Verify response
        assert len(result) == 2
        assert result[0].id == "comms_communication_01"
        assert result[0].content.text == "Hello"
        assert result[1].id == "comms_communication_02"
        assert result[1].content.text == "World"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_list_communications_with_parameters(self, mock_async_client_class):
        """Test list_communications with query parameters."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "communications": [],
            "meta": {
                "key": "items",
                "pageSize": 50,
                "previousToken": None,
                "nextToken": None,
            },
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.list_communications(
            conversation_id="CH123456",
            channel_id="SM123456",
            page_size=50,
            page_token="token123",
        )

        # Verify API call includes query parameters
        expected_url = "https://conversations.twilio.com/v2/Conversations/CH123456/Communications"
        expected_params = {
            "channelId": "SM123456",
            "pageSize": 50,
            "pageToken": "token123",
        }
        mock_client.get.assert_called_once_with(expected_url, params=expected_params)

        # Verify response
        assert isinstance(result, list)
        assert len(result) == 0

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_list_communications_api_error(self, mock_async_client_class):
        """Test list_communications handles API errors."""
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=httpx.HTTPError("API Error"))
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with pytest.raises(httpx.HTTPError, match="API Error"):
            await client.list_communications(conversation_id="CH123456")

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_action_success(self, mock_async_client_class):
        """Test successful create_action via POST /v2/Conversations/{id}/Actions."""
        mock_response = Mock()
        mock_response.status_code = 202
        mock_response.json.return_value = {
            "id": "conv_action_01abcdef",
            "type": "SEND_MESSAGE",
            "status": "PENDING",
            "conversationId": "CH123456",
            "createdAt": "2025-01-15T10:30:00Z",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        action_request = SendMessageActionRequest(
            payload=SendMessageActionPayload(
                from_=ActionParticipantRef(
                    address="+15551234567", channel="SMS", participant_id="comms_participant_agent"
                ),
                to=[
                    ActionParticipantRef(
                        address="+12025551234",
                        channel="SMS",
                        participant_id="comms_participant_customer",
                    )
                ],
                content=ActionTextContent(text="Hello from agent!"),
                channel_settings=ActionChannelSettings(channel_id="SM999"),
            ),
        )

        result = await client.create_action(conversation_id="CH123456", request=action_request)

        # Verify API call
        expected_url = "https://conversations.twilio.com/v2/Conversations/CH123456/Actions"
        mock_client.post.assert_called_once()
        assert mock_client.post.call_args[0][0] == expected_url

        # Verify request body uses the discriminated {type, payload} shape
        body = mock_client.post.call_args[1]["json"]
        assert "conversationId" not in body  # now in URL, not body
        assert body["type"] == "SEND_MESSAGE"
        payload = body["payload"]
        assert payload["from"]["address"] == "+15551234567"
        assert payload["from"]["channel"] == "SMS"
        assert payload["from"]["participantId"] == "comms_participant_agent"
        assert len(payload["to"]) == 1
        assert payload["to"][0]["channel"] == "SMS"
        assert payload["content"]["text"] == "Hello from agent!"
        assert "type" not in payload["content"]  # Actions content has no discriminator
        assert payload["channelSettings"]["channelId"] == "SM999"

        # Verify response
        assert isinstance(result, ActionResponse)
        assert result.id == "conv_action_01abcdef"
        assert result.type == "SEND_MESSAGE"
        assert result.status == "PENDING"
        assert result.conversation_id == "CH123456"
        assert result.created_at == "2025-01-15T10:30:00Z"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_action_omits_channel_settings_when_none(self, mock_async_client_class):
        """When channel_settings is not set, it should not appear in the payload."""
        mock_response = Mock()
        mock_response.status_code = 202
        mock_response.json.return_value = {
            "id": "conv_action_01abcdef",
            "type": "SEND_MESSAGE",
            "status": "PENDING",
            "conversationId": "CH123456",
            "createdAt": "2025-01-15T10:30:00Z",
        }
        mock_response.raise_for_status = Mock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        action_request = SendMessageActionRequest(
            payload=SendMessageActionPayload(
                from_=ActionParticipantRef(
                    address="+15551234567", channel="SMS", participant_id="comms_participant_agent"
                ),
                to=[
                    ActionParticipantRef(
                        address="+12025551234",
                        channel="SMS",
                        participant_id="comms_participant_customer",
                    )
                ],
                content=ActionTextContent(text="Hello from agent!"),
            ),
        )

        await client.create_action(conversation_id="CH123456", request=action_request)

        body = mock_client.post.call_args[1]["json"]
        assert "channelSettings" not in body["payload"]

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_action_api_error(self, mock_async_client_class):
        """Test create_action handles API errors."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "400 Bad Request",
                request=Mock(),
                response=Mock(status_code=400, text='{"error": "Invalid request"}'),
            )
        )
        mock_async_client_class.return_value.__aenter__.return_value = mock_client

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        action_request = SendMessageActionRequest(
            payload=SendMessageActionPayload(
                from_=ActionParticipantRef(
                    address="+15551234567", channel="SMS", participant_id="comms_participant_agent"
                ),
                to=[
                    ActionParticipantRef(
                        address="+12025551234",
                        channel="SMS",
                        participant_id="comms_participant_customer",
                    )
                ],
                content=ActionTextContent(text="Hello from agent!"),
            ),
        )

        with pytest.raises(httpx.HTTPStatusError, match="400 Bad Request"):
            await client.create_action(conversation_id="CH123456", request=action_request)

    @pytest.mark.no_auto_mock
    def test_get_configuration_success(self):
        """Test successful configuration retrieval."""
        from tac.models.conversation import ConversationConfiguration

        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "conv_configuration_test1230000000000000000000",
            "memoryStoreId": "MGtest123",
            "displayName": "Test Configuration",
            "description": "Test configuration description",
            "conversationGroupingType": "GROUP_BY_PARTICIPANT_ADDRESSES_AND_CHANNEL_TYPE",
        }
        mock_response.raise_for_status = Mock()

        mock_client = Mock()
        mock_client.get = Mock(return_value=mock_response)
        mock_client.__enter__ = Mock(return_value=mock_client)
        mock_client.__exit__ = Mock(return_value=False)

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with patch.object(client, "_get_sync_client", return_value=mock_client):
            result = client.get_configuration(
                configuration_id="conv_configuration_test1230000000000000000000"
            )

        # Verify API call
        expected_url = "https://conversations.twilio.com/v2/ControlPlane/Configurations/conv_configuration_test1230000000000000000000"
        mock_client.get.assert_called_once_with(expected_url)

        # Verify response
        assert isinstance(result, ConversationConfiguration)
        assert result.id == "conv_configuration_test1230000000000000000000"
        assert result.memory_store_id == "MGtest123"
        assert result.display_name == "Test Configuration"

    @pytest.mark.no_auto_mock
    def test_get_configuration_http_error(self):
        """Test get_configuration handles HTTP errors."""
        mock_response = Mock()
        mock_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError(
                "401 Unauthorized",
                request=Mock(),
                response=Mock(status_code=401, text='{"error": "Unauthorized"}'),
            )
        )

        mock_client = Mock()
        mock_client.get = Mock(return_value=mock_response)
        mock_client.__enter__ = Mock(return_value=mock_client)
        mock_client.__exit__ = Mock(return_value=False)

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with patch.object(client, "_get_sync_client", return_value=mock_client):
            with pytest.raises(httpx.HTTPStatusError, match="401 Unauthorized"):
                client.get_configuration(
                    configuration_id="conv_configuration_test1230000000000000000000"
                )

    @pytest.mark.no_auto_mock
    def test_get_configuration_validation_error(self):
        """Test get_configuration handles schema validation errors."""
        mock_response = Mock()
        # Missing required field 'description'
        mock_response.json.return_value = {
            "id": "conv_configuration_test1230000000000000000000",
            "memoryStoreId": "MGtest123",
            "displayName": "Test Configuration",
            # Missing 'description' - required field
            "conversationGroupingType": "GROUP_BY_PARTICIPANT_ADDRESSES_AND_CHANNEL_TYPE",
        }
        mock_response.raise_for_status = Mock()
        mock_response.text = (
            '{"id":"conv_configuration_test1230000000000000000000","memoryStoreId":"MGtest123"}'
        )

        mock_client = Mock()
        mock_client.get = Mock(return_value=mock_response)
        mock_client.__enter__ = Mock(return_value=mock_client)
        mock_client.__exit__ = Mock(return_value=False)

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with patch.object(client, "_get_sync_client", return_value=mock_client):
            with pytest.raises(
                ValueError, match="Invalid configuration response schema"
            ) as excinfo:
                client.get_configuration(
                    configuration_id="conv_configuration_test1230000000000000000000"
                )
        # The message names fields only and drops the chained pydantic error,
        # whose text repeats the response body.
        assert "MGtest123" not in str(excinfo.value)
        assert "description" in str(excinfo.value)
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__suppress_context__

    @pytest.mark.no_auto_mock
    def test_get_configuration_network_error(self):
        """Test get_configuration handles network errors."""
        mock_client = Mock()
        mock_client.get = Mock(side_effect=httpx.NetworkError("Connection failed"))
        mock_client.__enter__ = Mock(return_value=mock_client)
        mock_client.__exit__ = Mock(return_value=False)

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_token",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with patch.object(client, "_get_sync_client", return_value=mock_client):
            with pytest.raises(httpx.NetworkError, match="Connection failed"):
                client.get_configuration(
                    configuration_id="conv_configuration_test1230000000000000000000"
                )

    @pytest.mark.no_auto_mock
    def test_get_configuration_with_group_by_profile(self):
        """Test get_configuration with GROUP_BY_PROFILE grouping type."""
        from tac.models.conversation import ConversationConfiguration

        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "conv_configuration_test4560000000000000000000",
            "memoryStoreId": "MGtest456",
            "displayName": "Profile-Based Configuration",
            "description": "Configuration using profile-based grouping",
            "conversationGroupingType": "GROUP_BY_PROFILE",
        }
        mock_response.raise_for_status = Mock()

        mock_client = Mock()
        mock_client.get = Mock(return_value=mock_response)
        mock_client.__enter__ = Mock(return_value=mock_client)
        mock_client.__exit__ = Mock(return_value=False)

        client = ConversationClient(
            api_key="SK123456",
            api_secret="test_secret",
            configuration_id="conv_configuration_test4560000000000000000000",
        )

        with patch.object(client, "_get_sync_client", return_value=mock_client):
            result = client.get_configuration(
                configuration_id="conv_configuration_test4560000000000000000000"
            )

        # Verify the model parses GROUP_BY_PROFILE correctly
        assert isinstance(result, ConversationConfiguration)
        assert result.id == "conv_configuration_test4560000000000000000000"
        assert result.conversation_grouping_type == "GROUP_BY_PROFILE"
        assert result.memory_store_id == "MGtest456"
        assert result.display_name == "Profile-Based Configuration"
        assert result.description == "Configuration using profile-based grouping"

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_create_conversation_sends_metadata(self, mock_async_client_class):
        mock_response = Mock()
        mock_response.json.return_value = {"id": "CH1", "accountId": "AC1"}
        mock_response.raise_for_status = Mock()
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client
        client = ConversationClient(
            api_key="SK1",
            api_secret="secret",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        await client.create_conversation(metadata={"appointment_id": "apt_42"})

        mock_client.post.assert_called_once_with(
            "https://conversations.twilio.com/v2/Conversations",
            json={
                "configurationId": "conv_configuration_test1230000000000000000000",
                "metadata": {"appointment_id": "apt_42"},
            },
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metadata", [{"secret": "value-x"}, None])
    @patch("httpx.AsyncClient")
    async def test_create_conversation_error_log_omits_body(
        self, mock_async_client_class, metadata
    ):
        request = httpx.Request("POST", "https://conversations.twilio.com/v2/Conversations")
        error_response = httpx.Response(400, text="bad value-x here", request=request)
        mock_response = Mock()
        mock_response.raise_for_status = Mock(
            side_effect=httpx.HTTPStatusError("failed", request=request, response=error_response)
        )
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client
        client = ConversationClient(
            api_key="SK1",
            api_secret="secret",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        with patch.object(client.logger, "error") as log_error:
            with pytest.raises(httpx.HTTPStatusError):
                await client.create_conversation(metadata=metadata)

        logged = log_error.call_args.args[0]
        assert "value-x" not in logged
        assert "POST /v2/Conversations: status 400" in logged

    @pytest.mark.asyncio
    async def test_create_or_reuse_passes_metadata_to_create(self):
        client = ConversationClient(
            api_key="SK1",
            api_secret="secret",
            configuration_id="conv_configuration_test1230000000000000000000",
        )
        client.create_conversation = AsyncMock(
            return_value=ConversationResponse(id="CH1", account_id="AC1")
        )

        await client.create_or_reuse_conversation(participants=[], metadata={"k": "v"})

        client.create_conversation.assert_awaited_once_with(participants=[], metadata={"k": "v"})

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_get_conversation(self, mock_async_client_class):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "CH1",
            "accountId": "AC1",
            "metadata": {"appointment_id": "apt_42"},
        }
        mock_response.raise_for_status = Mock()
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client
        client = ConversationClient(
            api_key="SK1",
            api_secret="secret",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.get_conversation("CH1")

        mock_client.get.assert_called_once_with(
            "https://conversations.twilio.com/v2/Conversations/CH1"
        )
        assert result.metadata == {"appointment_id": "apt_42"}

    @pytest.mark.asyncio
    @patch("httpx.AsyncClient")
    async def test_patch_conversation_metadata_sends_only_metadata(self, mock_async_client_class):
        mock_response = Mock()
        mock_response.json.return_value = {
            "id": "CH1",
            "accountId": "AC1",
            "metadata": {"existing": "kept", "appointment_id": "apt_42"},
        }
        mock_response.raise_for_status = Mock()
        mock_client = AsyncMock()
        mock_client.patch = AsyncMock(return_value=mock_response)
        mock_async_client_class.return_value.__aenter__.return_value = mock_client
        client = ConversationClient(
            api_key="SK1",
            api_secret="secret",
            configuration_id="conv_configuration_test1230000000000000000000",
        )

        result = await client.patch_conversation_metadata("CH1", {"appointment_id": "apt_42"})

        mock_client.patch.assert_called_once_with(
            "https://conversations.twilio.com/v2/Conversations/CH1",
            json={"metadata": {"appointment_id": "apt_42"}},
        )
        assert result.metadata == {"existing": "kept", "appointment_id": "apt_42"}


def _participants_client(body: object, status: int = 200) -> ConversationClient:
    """A ConversationClient whose HTTP calls all return ``body`` with ``status``."""
    client = ConversationClient(api_key="SK1", api_secret="secret", configuration_id="conv_cfg_1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    client._get_client = lambda: httpx.AsyncClient(  # type: ignore[method-assign]
        base_url=client.base_url, transport=httpx.MockTransport(handler)
    )
    return client


def _participant(**overrides: object) -> dict[str, object]:
    participant: dict[str, object] = {
        "id": "PA1",
        "conversationId": "conv_1",
        "accountId": "AC1",
        "name": "Dana",
        "type": "CUSTOMER",
        "addresses": [{"channel": "SMS", "address": "+18005550100"}],
    }
    participant.update(overrides)
    return participant


class TestListParticipants:
    """list_participants raises on failure instead of reporting no participants."""

    @pytest.mark.asyncio
    async def test_returns_participants(self) -> None:
        client = _participants_client({"participants": [_participant()], "meta": {}})

        participants = await client.list_participants("conv_1")

        assert [p.id for p in participants] == ["PA1"]

    @pytest.mark.asyncio
    async def test_empty_conversation_returns_empty_list(self) -> None:
        client = _participants_client({"participants": [], "meta": {}})

        assert await client.list_participants("conv_1") == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [404, 500, 503])
    async def test_http_error_raises(self, status: int) -> None:
        client = _participants_client({"code": 20404}, status=status)

        with pytest.raises(httpx.HTTPStatusError):
            await client.list_participants("conv_1")

    @pytest.mark.asyncio
    async def test_timeout_raises(self) -> None:
        client = ConversationClient(
            api_key="SK1", api_secret="secret", configuration_id="conv_cfg_1"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client._get_client = lambda: httpx.AsyncClient(  # type: ignore[method-assign]
            transport=httpx.MockTransport(handler)
        )

        with pytest.raises(httpx.TimeoutException):
            await client.list_participants("conv_1")

    @pytest.mark.asyncio
    async def test_invalid_participant_raises_value_error(self) -> None:
        client = _participants_client({"participants": [{"name": "Dana"}], "meta": {}})

        with pytest.raises(ValueError, match="Invalid list participants response"):
            await client.list_participants("conv_1")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["absent", None])
    async def test_participant_without_name_is_kept(self, name: object) -> None:
        """The spec marks ``name`` optional and nullable; one nameless participant
        mustn't fail the whole list."""
        nameless = _participant(id="PA2")
        if name == "absent":
            del nameless["name"]
        else:
            nameless["name"] = name
        client = _participants_client({"participants": [_participant(), nameless], "meta": {}})

        participants = await client.list_participants("conv_1")

        assert [p.id for p in participants] == ["PA1", "PA2"]
        assert participants[1].name is None

    @pytest.mark.asyncio
    async def test_video_address_is_kept(self) -> None:
        """VIDEO is in the spec's address channel enum."""
        client = _participants_client(
            {
                "participants": [
                    _participant(addresses=[{"channel": "VIDEO", "address": "room-1"}])
                ],
                "meta": {},
            }
        )

        participants = await client.list_participants("conv_1")

        assert participants[0].addresses[0].channel == "VIDEO"
