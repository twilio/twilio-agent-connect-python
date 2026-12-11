"""Processor for Conversation Intelligence webhook events."""

import json
from typing import Any

from pydantic import ValidationError

from tac.context.base import describe_error
from tac.context.memory import MemoryClient
from tac.core.config import ConversationIntelligenceConfig
from tac.core.logging import _tac_bound_logger
from tac.models.intelligence import (
    OperatorProcessingResult,
    OperatorResult,
    OperatorResultEvent,
)


def _extract_profile_ids(operator_result: "OperatorResult") -> list[str]:
    """
    Extract valid profile IDs from operator result participants.

    Args:
        operator_result: The individual operator result

    Returns:
        List of valid profile IDs
    """
    profile_ids: list[str] = []

    if not operator_result.execution_details or not operator_result.execution_details.participants:
        return profile_ids

    for participant in operator_result.execution_details.participants:
        if participant.profile_id and participant.type == "CUSTOMER":
            profile_ids.append(participant.profile_id)

    return profile_ids


# The `outputFormat` values of the Intelligence v3 API, matched exactly.
_OUTPUT_FORMATS = frozenset({"TEXT", "JSON", "CLASSIFICATION", "EXTRACTION"})


def _to_json(value: Any) -> str:
    """Serialize `value` as compact JSON, like JavaScript's `JSON.stringify`."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _non_empty_string(value: Any) -> str | None:
    """Return `value` trimmed, or None when it is not a string or is blank."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _summaries_from_json(result: dict[str, Any]) -> list[str]:
    """
    Read summaries from a JSON operator result.

    Supported shapes:

    - `{"summaries": [...]}`: one summary per item, where an item is a string or
      `{"summary": "..."}`; blank items give none
    - `{"summary": "..."}`: one summary, or none when it is blank
    - any other non-empty object: stored whole, as its JSON text

    Args:
        result: The JSON result object, following the operator's output schema

    Returns:
        List of summary content strings; empty when there is no content
    """
    summaries = result.get("summaries")
    if isinstance(summaries, list):
        contents: list[str] = []
        for item in summaries:
            content = _non_empty_string(item.get("summary") if isinstance(item, dict) else item)
            if content:
                contents.append(content)
        return contents

    if isinstance(result.get("summary"), str):
        single = _non_empty_string(result["summary"])
        return [single] if single else []

    return [_to_json(result)] if result else []


def _extract_summaries(operator_result: "OperatorResult") -> list[str]:
    """
    Extract the summaries to store from an operator result.

    `result` takes the shape its output format gives it in the Intelligence v3 API:

    - `TEXT`: `{"text": "..."}`, stored as one summary
    - `JSON`: an object following the operator's output schema (see `_summaries_from_json`)
    - `CLASSIFICATION`: `{"label": "..."}`, stored as one summary
    - `EXTRACTION`: `{"entities": [{"text": ..., "label": ...}]}`, stored as the
      entities' JSON text

    Args:
        operator_result: The individual operator result

    Returns:
        List of summary content strings; empty when the result has no content
    """
    result = operator_result.result
    if not isinstance(result, dict):
        return []

    output_format = operator_result.output_format
    content: str | None = None
    if output_format == "TEXT":
        content = _non_empty_string(result.get("text"))
    elif output_format == "JSON":
        return _summaries_from_json(result)
    elif output_format == "CLASSIFICATION":
        content = _non_empty_string(result.get("label"))
    elif output_format == "EXTRACTION":
        entities = result.get("entities")
        if isinstance(entities, list) and entities:
            content = _to_json(entities)

    return [content] if content else []


class OperatorResultProcessor:
    """Processor for Conversation Intelligence webhook events.

    This processor handles incoming CI webhook payloads, validates them,
    and creates conversation summaries in Conversation Memory based on the event type.

    Events are filtered by:
    - Configuration ID matching the provided config
    - Operator SID matching the summary operator SID in config

    Example usage:
        ```python
        from tac.context.memory import MemoryClient
        from tac.core.config import ConversationIntelligenceConfig
        from tac.intelligence import OperatorResultProcessor

        conversation_memory_client = MemoryClient(...)
        config = ConversationIntelligenceConfig(
            configuration_id="GA...",
            summary_operator_sid="LY...",
        )
        processor = OperatorResultProcessor(conversation_memory_client, config)

        result = await processor.process_event(webhook_payload)
        if result.skipped:
            print(f"Skipped: {result.skip_reason}")
        elif result.success:
            print(f"Created {result.created_count} {result.event_type}(s)")
        else:
            print(f"Error: {result.error}")
        ```
    """

    def __init__(
        self,
        conversation_memory_client: MemoryClient,
        config: ConversationIntelligenceConfig,
    ) -> None:
        """
        Initialize the CI event processor.

        Args:
            conversation_memory_client: MemoryClient instance for creating summaries
            config: ConversationIntelligenceConfig for filtering events by configuration
                ID and operator SIDs
        """
        self.conversation_memory_client = conversation_memory_client
        self.config = config
        self.logger = _tac_bound_logger(__name__)

    async def process_event(self, payload: dict[str, Any]) -> OperatorProcessingResult:
        """
        Process a CI webhook payload.

        This method:
        1. Parses the payload into an OperatorResultEvent (Pydantic validates required fields)
        2. Applies filtering logic based on intelligence configuration ID and operator SIDs
        3. Iterates over operator_results array
        4. For each operator result: filters by operator SID, then extracts
           summaries (by output format) and profile IDs
        5. Creates conversation summaries in Conversation Memory

        Args:
            payload: The raw webhook payload dictionary

        Returns:
            OperatorProcessingResult with status and details
        """
        # Import here to avoid circular imports at module level

        # Parse payload into OperatorResultEvent (Pydantic validates required fields)
        try:
            event = OperatorResultEvent(**payload)
        except ValidationError as e:
            message = f"Failed to parse event payload: {describe_error(e)}"
            self.logger.error(message)
            return OperatorProcessingResult(success=False, error=message)

        # Filter by configuration ID
        if event.intelligence_configuration.id != self.config.configuration_id:
            self.logger.debug(
                f"Discarding event - configuration ID mismatch: "
                f"got {event.intelligence_configuration.id}, "
                f"expected {self.config.configuration_id}"
            )
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason=f"Configuration ID mismatch (expected {self.config.configuration_id})",
            )

        # Process each operator result in the array
        total_created = 0
        all_errors: list[str] = []
        event_types: set[str] = set()
        skipped_count = 0
        last_skip_reason: str | None = None

        for operator_result in event.operator_results:
            result = await self._process_operator_result(
                event=event,
                operator_result=operator_result,
            )

            if result.success and not result.skipped:
                total_created += result.created_count
                if result.event_type:
                    event_types.add(result.event_type)
            elif result.success and result.skipped:
                skipped_count += 1
                last_skip_reason = result.skip_reason
            elif not result.success and result.error:
                all_errors.append(result.error)

        # Aggregate results
        if total_created == 0 and all_errors:
            return OperatorProcessingResult(
                success=False,
                error="; ".join(all_errors),
            )

        # If all operators were skipped, return skipped
        if total_created == 0 and skipped_count == len(event.operator_results):
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason=last_skip_reason or "All operators skipped",
            )

        # Determine combined event type
        combined_type: str | None = None
        if len(event_types) == 1:
            combined_type = event_types.pop()
        elif len(event_types) > 1:
            combined_type = "mixed"

        return OperatorProcessingResult(
            success=True,
            event_type=combined_type,
            created_count=total_created,
        )

    async def _process_operator_result(
        self,
        event: OperatorResultEvent,
        operator_result: "OperatorResult",
    ) -> OperatorProcessingResult:
        """
        Process a single operator result from the event.

        Args:
            event: The parent webhook event (for conversation_id)
            operator_result: The individual operator result to process

        Returns:
            OperatorProcessingResult with status and count
        """
        # Filter by operator SID first so unrelated operators are skipped rather
        # than failing the whole event.
        operator_id = operator_result.operator.id if operator_result.operator else None

        if self.config.summary_operator_sid is None:
            # No summary operator configured - nothing to process
            self.logger.debug("Skipping operator - summary operator SID not configured")
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason="Summary operator SID not configured",
            )

        if operator_id != self.config.summary_operator_sid:
            # Configured summary SID doesn't match this operator - skip
            self.logger.debug(
                f"Skipping operator - SID {operator_id} doesn't match "
                f"summary ({self.config.summary_operator_sid})"
            )
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason="Operator SID mismatch",
            )

        output_format = operator_result.output_format
        if output_format not in _OUTPUT_FORMATS:
            self.logger.warning(
                f"Skipping operator result {operator_result.id} with an unsupported "
                f"output format: {output_format}"
            )
            return OperatorProcessingResult(
                success=True,
                event_type="summary",
                skipped=True,
                skip_reason=f"Unsupported output format: {output_format}",
            )

        summary_contents = _extract_summaries(operator_result)
        if not summary_contents:
            self.logger.info(f"Skipping operator result {operator_result.id} with empty content")
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason="Operator result has empty content",
            )

        # Extract profile IDs from this operator result
        profile_ids = _extract_profile_ids(operator_result)
        if not profile_ids:
            self.logger.info(f"No profile IDs found in operator result {operator_result.id}")
            return OperatorProcessingResult(
                success=True,
                skipped=True,
                skip_reason="No profile IDs found in operator result execution details",
            )

        return await self._process_summary_event(
            event=event,
            operator_result=operator_result,
            summary_contents=summary_contents,
            profile_ids=profile_ids,
        )

    async def _process_summary_event(
        self,
        event: OperatorResultEvent,
        operator_result: "OperatorResult",
        summary_contents: list[str],
        profile_ids: list[str],
    ) -> OperatorProcessingResult:
        """
        Process a summary event by creating conversation summaries in Conversation Memory.

        Args:
            event: The parent webhook event (for conversation_id)
            operator_result: The individual operator result
            summary_contents: The summaries to create for each profile
            profile_ids: List of profile IDs to create summaries for

        Returns:
            OperatorProcessingResult with status and count
        """
        created_count = 0
        errors: list[str] = []

        # Create summaries for each profile
        for profile_id in profile_ids:
            # Build summaries payload
            summaries_payload: list[dict[str, Any]] = []
            for summary_content in summary_contents:
                summaries_payload.append(
                    {
                        "content": summary_content,
                        "conversationId": event.conversation_id,
                        "occurredAt": operator_result.date_created,
                        "source": "conversation-intelligence",
                    }
                )

            try:
                await self.conversation_memory_client.create_conversation_summaries(
                    profile_id=profile_id,
                    summaries=summaries_payload,
                )
                created_count += len(summaries_payload)
            except Exception as e:
                error_msg = f"Failed to create summaries for profile {profile_id}: {e}"
                self.logger.error(error_msg)
                errors.append(error_msg)

        if created_count == 0 and errors:
            return OperatorProcessingResult(
                success=False,
                event_type="summary",
                error="; ".join(errors),
            )

        self.logger.info(
            f"Created {created_count} summary(ies) from operator result {operator_result.id}"
        )
        return OperatorProcessingResult(
            success=True,
            event_type="summary",
            created_count=created_count,
        )
