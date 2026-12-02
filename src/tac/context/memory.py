from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from tac.context.base import BaseAPIClient, describe_error
from tac.models.memory import (
    CreateAcceptedResponse,
    CreateObservationsRequest,
    CreateProfileRequest,
    CreateProfileResponse,
    CreateSummariesRequest,
    MemoryCommunication,
    MemoryRetrievalMeta,
    MemoryRetrievalRequest,
    MemoryRetrievalResponse,
    ObservationInfo,
    ProfileLookupRequest,
    ProfileLookupResponse,
    ProfileResponse,
    SummaryInfo,
)

_ItemModel = TypeVar("_ItemModel", bound=BaseModel)


class MemoryClient(BaseAPIClient):
    """Client for interacting with Twilio Conversation Memory data plane API.

    See [Conversation Memory](https://www.twilio.com/docs/conversations/memory) for
    the product overview.
    """

    def __init__(
        self,
        store_id: str,
        api_key: str,
        api_secret: str,
        region: str | None = None,
    ) -> None:
        """
        Initialize the Memory client.

        Args:
            store_id: Memory store ID (starts with mem_store_).
            api_key: API Key for Conversation Memory authentication.
            api_secret: API Secret for Conversation Memory authentication.
            region: Optional Twilio region (e.g., 'au1', 'ie1')
        """
        super().__init__(api_key, api_secret, region)
        self.store_id = store_id
        self.base_url = self._build_base_url("memory", self.region)

    async def retrieve_memory(
        self,
        profile_id: str,
        conversation_id: str | None = None,
        query: str | None = None,
        observations_limit: int | None = None,
        summaries_limit: int | None = None,
        communications_limit: int | None = None,
        relevance_threshold: float | None = None,
    ) -> MemoryRetrievalResponse:
        """
        Retrieve conversation memories with semantic search and configurable limits.

        Args:
            profile_id: Profile ID (TTID format)
            conversation_id: Optional conversation ID (TTID format)
            query: Optional semantic search query (up to 1024 characters)
            observations_limit: Max observations to return (0-100)
            summaries_limit: Max summaries to return (0-100)
            communications_limit: Max communications to return (0-100)
            relevance_threshold: Min relevance score (0.0-1.0)

        Returns:
            MemoryRetrievalResponse with observations, summaries, communications, and metadata.
            Individual invalid items are dropped (and logged); the valid ones are kept.

        Raises:
            httpx.HTTPError: If the Recall request fails.
            ValueError: If the request fails validation, or the response is not valid JSON or
                lacks the `observations`, `summaries`, `communications` arrays or a valid `meta`.
        """

        endpoint = f"/v1/Stores/{self.store_id}/Profiles/{profile_id}/Recall"
        url = f"{self.base_url}{endpoint}"

        request_payload = self._build_payload(
            MemoryRetrievalRequest,
            {
                "conversation_id": conversation_id,
                "query": query,
                "observations_limit": observations_limit,
                "summaries_limit": summaries_limit,
                "communications_limit": communications_limit,
                "relevance_threshold": relevance_threshold,
            },
            "Recall",
        )

        try:
            # POST request with JSON body as per API spec
            async with self._get_client() as client:
                response = await client.post(
                    url,
                    json=request_payload,
                )

                response.raise_for_status()

                # Parse the response according to the API spec. Validate each
                # item independently so a single malformed observation, summary,
                # or communication does not collapse the entire response to empty.
                data = response.json()
                return self._parse_recall_response(data)

        except httpx.HTTPError as e:
            self.logger.error(
                f"Failed to retrieve context from Conversation Memory: {describe_error(e)}"
            )
            raise

        except ValueError as e:
            self.logger.error(f"Failed to parse Conversation Memory response: {describe_error(e)}")
            raise

    def _parse_recall_response(self, data: Any) -> MemoryRetrievalResponse:
        """Parse a /Recall response, dropping (and logging) invalid items.

        The response must have the `observations`, `summaries` and `communications`
        arrays (at most 100 items each) and a `meta` object with `queryTime`, as the
        API spec requires. Items are validated one by one, so a single malformed entry
        does not discard the valid results alongside it.

        Raises:
            ValueError: If the response doesn't have that shape.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected Conversation Memory response type: {type(data).__name__}")

        raw_meta = data.get("meta")
        if not isinstance(raw_meta, dict) or raw_meta.get("queryTime") is None:
            raise ValueError("Conversation Memory Recall response is missing meta.queryTime")
        try:
            meta = MemoryRetrievalMeta.model_validate(raw_meta)
        except ValidationError as e:
            raise ValueError(
                f"Invalid Conversation Memory Recall meta: {describe_error(e)}"
            ) from None

        return MemoryRetrievalResponse(
            observations=self._parse_items(data, "observations", ObservationInfo),
            summaries=self._parse_items(data, "summaries", SummaryInfo),
            communications=self._parse_items(data, "communications", MemoryCommunication),
            meta=meta,
        )

    def _parse_items(
        self, data: dict[str, Any], key: str, model: type[_ItemModel]
    ) -> list[_ItemModel]:
        """Validate `data[key]` into a list of `model`, skipping invalid entries.

        Raises:
            ValueError: If `data[key]` is missing, not a list, or longer than 100 items.
        """
        items = data.get(key)
        if not isinstance(items, list):
            raise ValueError(
                f"Conversation Memory Recall response field {key!r} must be an array, "
                f"got {type(items).__name__}"
            )
        if len(items) > 100:
            raise ValueError(
                f"Conversation Memory Recall response field {key!r} has {len(items)} items; "
                "the API returns at most 100"
            )
        parsed: list[_ItemModel] = []
        for item in items:
            try:
                parsed.append(model.model_validate(item))
            except ValidationError as e:
                self.logger.warning(
                    f"Dropping invalid Conversation Memory {model.__name__}: {describe_error(e)}"
                )
        return parsed

    async def get_profile(
        self,
        profile_id: str,
        trait_groups: list[str] | None = None,
    ) -> ProfileResponse:
        """
        Retrieve a profile by ID with optional trait group selection.

        Args:
            profile_id: Profile ID using Twilio Type ID (TTID) format
            trait_groups: Optional list of trait group names to include in the response

        Returns:
            ProfileResponse containing profile ID, creation timestamp, and traits

        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the response cannot be parsed
        """
        if trait_groups is not None and not 1 <= len(",".join(trait_groups)) <= 256:
            raise ValueError("trait_groups must join to 1-256 characters")
        endpoint = f"/v1/Stores/{self.store_id}/Profiles/{profile_id}"
        url = f"{self.base_url}{endpoint}"

        params = {}
        if trait_groups:
            params["traitGroups"] = ",".join(trait_groups)

        try:
            async with self._get_client() as client:
                response = await client.get(url, params=params)
                response.raise_for_status()

                data = response.json()
                profile_response = ProfileResponse.model_validate(data)

                return profile_response
        except httpx.HTTPError as e:
            self.logger.error(
                f"Failed to retrieve profile from Conversation Memory: {describe_error(e)}"
            )
            raise
        except Exception as e:
            message = f"Invalid Conversation Memory profile response: {describe_error(e)}"
            self.logger.error(message)
            raise ValueError(message) from None

    async def lookup_profile(
        self,
        id_type: str,
        value: str,
    ) -> ProfileLookupResponse:
        """
        Find profiles that contain a specific identifier value.

        Submit an identifier object specifying the idType and value.
        The value is normalized using the configured identity resolution settings
        (such as phone number formatting) prior to matching. Multiple matches are
        returned if more than one profile is associated with the identifier.
        Returns canonical profile IDs (the earliest ID if profiles have been merged)
        along with the normalized value actually searched.

        Args:
            id_type: Identifier type as configured in the service's Identity Resolution Settings
                    (e.g., "phone", "email"). Must be 2-30 characters.
            value: Raw value captured for the identifier (e.g., "+13175556789").
                  The service normalizes this value according to the configured rules.

        Returns:
            ProfileLookupResponse containing normalized value and list of matching profile IDs

        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the response cannot be parsed
        """
        endpoint = f"/v1/Stores/{self.store_id}/Profiles/Lookup"
        url = f"{self.base_url}{endpoint}"

        request_data = ProfileLookupRequest(id_type=id_type, value=value)
        request_payload = request_data.model_dump(by_alias=True, exclude_none=True)

        try:
            async with self._get_client() as client:
                response = await client.post(url, json=request_payload)
                response.raise_for_status()

                data = response.json()
                lookup_response = ProfileLookupResponse.model_validate(data)

                return lookup_response
        except httpx.HTTPError as e:
            self.logger.error(
                f"Failed to lookup profile from Conversation Memory: {describe_error(e)}"
            )
            raise
        except Exception as e:
            message = f"Invalid Conversation Memory lookup response: {describe_error(e)}"
            self.logger.error(message)
            raise ValueError(message) from None

    async def create_profile(
        self,
        traits: dict[str, dict[str, Any]],
    ) -> str:
        """
        Create a profile via identity resolution (upsert).

        Conversation Memory runs identity resolution on the submitted traits: if an
        identifier match is found the existing canonical profile ID is
        returned, otherwise a new profile is minted. The body must contain
        at least one trait promoted-to-identifier per the store's identity
        resolution settings, else resolution fails with 400.

        The write is queued (202 Accepted) — the canonical profile ID is
        returned synchronously in the response body, but downstream traits
        may not be fully persisted immediately.

        Args:
            traits: Trait-group → field → value mapping, e.g.
                `{"Contact": {"phone": "+13175551234"}}`. Max 50 groups × 99
                traits each.

        Returns:
            Canonical profile ID (`mem_profile_…`).

        Raises:
            httpx.HTTPError: If the API request fails.
            ValueError: If `traits` exceeds the spec's limits, or the response lacks a valid
                `id` and `message`.
        """
        endpoint = f"/v1/Stores/{self.store_id}/Profiles"
        url = f"{self.base_url}{endpoint}"

        payload = self._build_payload(CreateProfileRequest, {"traits": traits}, "CreateProfile")

        try:
            async with self._get_client() as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as e:
            self.logger.error(f"Failed to create profile: {describe_error(e)}")
            raise

        try:
            return CreateProfileResponse.model_validate(data).id
        except ValidationError as e:
            raise ValueError(f"Invalid CreateProfile response: {describe_error(e)}") from None

    async def create_observation(
        self,
        profile_id: str,
        content: str,
        source: str = "conversation-intelligence",
        conversation_ids: list[str] | None = None,
        occurred_at: str | None = None,
    ) -> dict[str, Any]:
        """
        Create a new observation in Conversation Memory.

        The Observations endpoint is a batch-create API, so the observation is
        wrapped in an ``observations`` array.

        Args:
            profile_id: Profile ID to associate observation with
            content: Observation content (an extracted fact or note about the profile)
            source: Source system identifier (default: "conversation-intelligence")
            conversation_ids: List of conversation IDs this observation relates to
            occurred_at: Timestamp when observation occurred (ISO 8601 format).
                Defaults to the current time when omitted or blank.

        Returns:
            The response body, e.g. `{"message": "Observations creation accepted"}`

        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If the observation fails the spec's validation (content 1-4096
                characters, `source` 1-100 of letters, digits, space and `_./-`, an RFC 3339
                `occurred_at`, at most 10 `conv_conversation_` IDs), or the response lacks a
                `message`.
        """
        endpoint = f"/v1/Stores/{self.store_id}/Profiles/{profile_id}/Observations"
        url = f"{self.base_url}{endpoint}"

        if occurred_at is None or not occurred_at.strip():
            occurred_at = datetime.now(timezone.utc).isoformat()
        payload = self._build_payload(
            CreateObservationsRequest,
            {
                "observations": [
                    {
                        "content": content,
                        "source": source,
                        "occurredAt": occurred_at,
                        "conversationIds": conversation_ids or None,
                    }
                ]
            },
            "CreateObservations",
        )

        try:
            async with self._get_client() as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                result: dict[str, Any] = response.json()
        except httpx.HTTPError as e:
            self.logger.error(f"Failed to create observation: {describe_error(e)}")
            raise

        self._validate_accepted(result, "CreateObservations")
        return result

    @staticmethod
    def _build_payload(model: type[BaseModel], data: dict[str, Any], operation: str) -> Any:
        """Validate a request body against the spec and dump it with API field names.

        Raises:
            ValueError: If the body fails validation (the message holds no field values).
        """
        try:
            return model.model_validate(data).model_dump(by_alias=True, exclude_none=True)
        except ValidationError as e:
            raise ValueError(f"Invalid {operation} request: {describe_error(e)}") from None

    def _validate_accepted(self, data: Any, operation: str) -> None:
        """Check a 202 body has the `message` the spec requires."""
        try:
            CreateAcceptedResponse.model_validate(data)
        except ValidationError as e:
            raise ValueError(f"Invalid {operation} response: {describe_error(e)}") from None

    async def create_conversation_summaries(
        self,
        profile_id: str,
        summaries: list[dict[str, Any]],
    ) -> dict[str, str]:
        """
        Create conversation summaries in Conversation Memory.

        Args:
            profile_id: Profile ID to associate summaries with
            summaries: List of summary objects, each containing:
                - content (str): The summary text
                - conversationId (str): The conversation ID
                - occurredAt (str): ISO 8601 timestamp when conversation occurred
                - source (str, optional): Source system identifier

        Returns:
            Response dict with message field (e.g., {"message": "Summaries creation accepted"})

        Raises:
            httpx.HTTPError: If the API request fails
            ValueError: If `summaries` isn't 1-10 summaries that pass the spec's validation
                (content 1-4096 characters, a `conv_conversation_` ID, an RFC 3339
                `occurredAt`, an optional `source` of up to 100 letters, digits, space and
                `_./-`), or the response lacks a `message`.
        """
        endpoint = f"/v1/Stores/{self.store_id}/Profiles/{profile_id}/ConversationSummaries"
        url = f"{self.base_url}{endpoint}"

        payload = self._build_payload(
            CreateSummariesRequest, {"summaries": summaries}, "CreateConversationSummaries"
        )

        try:
            async with self._get_client() as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                result: dict[str, str] = response.json()
        except httpx.HTTPError as e:
            self.logger.error(
                f"Failed to create {len(summaries)} conversation summaries: {describe_error(e)}"
            )
            raise

        self._validate_accepted(result, "CreateConversationSummaries")
        return result
