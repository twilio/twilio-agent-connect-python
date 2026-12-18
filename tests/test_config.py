"""Tests for TAC configuration models."""

from typing import Any

import pytest
from pydantic import ValidationError

from tac import TACConfig
from tac.core.config import TwilioMemoryConfig


class TestTACConfig:
    """Test TACConfig model."""

    def test_config_with_required_fields(self):
        """Test config with all required fields."""
        config = TACConfig(
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            account_sid="ACtest123",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
        )
        assert config.auth_token == "test_token_123"
        assert config.api_key == "SK123"
        assert config.api_secret == "test_api_token"
        assert config.log_level == "INFO"  # Default value
        assert config.memory_config is not None  # Always initialized with defaults
        assert config.memory_config.observations_limit == 20  # Default value
        assert config.memory_config.summaries_limit == 5  # Default value
        assert config.memory_config.communications_limit == 0  # Default value
        assert config.memory_config.relevance_threshold == 0.0  # Default value
        assert config.memory_config.trait_groups is None  # Default value

    def test_config_with_custom_log_level(self):
        """Test config with custom log level."""
        config = TACConfig(
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            account_sid="ACtest123",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            log_level="DEBUG",
        )
        assert config.auth_token == "test_token_123"
        assert config.api_key == "SK123"
        assert config.api_secret == "test_api_token"
        assert config.log_level == "DEBUG"

    def test_config_with_memory_enabled(self):
        """Test config with Twilio Memory enabled."""
        memory_config = TwilioMemoryConfig(trait_groups=["Contact", "Preferences"])
        config = TACConfig(
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            account_sid="ACtest123",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            memory_config=memory_config,
        )
        assert config.memory_config is not None
        assert config.memory_config.trait_groups == ["Contact", "Preferences"]

    def test_config_dict_conversion(self):
        """Test converting config to dictionary."""
        config = TACConfig(
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            account_sid="ACtest123",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            memory_config=TwilioMemoryConfig(trait_groups=["Contact", "Preferences"]),
        )
        config_dict = config.model_dump()

        assert isinstance(config_dict, dict)
        assert "auth_token" in config_dict
        assert config_dict["auth_token"] == "test_token_123"
        assert "api_key" in config_dict
        assert config_dict["api_key"] == "SK123"
        assert "api_secret" in config_dict
        assert config_dict["api_secret"] == "test_api_token"
        assert "log_level" in config_dict
        assert config_dict["log_level"] == "INFO"
        assert "memory_config" in config_dict
        assert config_dict["memory_config"]["trait_groups"] == ["Contact", "Preferences"]

    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        config_data = {
            "account_sid": "ACtest123",
            "auth_token": "test_token_123",
            "api_key": "SK123",
            "api_secret": "test_api_token",
            "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
            "phone_number": "+15551234567",
            "memory_config": {
                "trait_groups": ["Contact", "Preferences"],
            },
        }
        config = TACConfig(**config_data)
        assert config.auth_token == "test_token_123"
        assert config.api_key == "SK123"
        assert config.api_secret == "test_api_token"
        assert config.memory_config is not None
        assert config.memory_config.trait_groups == ["Contact", "Preferences"]

    def test_config_json_schema(self):
        """Test that config has valid JSON schema."""
        schema = TACConfig.model_json_schema()

        assert "properties" in schema
        assert "auth_token" in schema["properties"]
        assert "phone_number" in schema["properties"]
        assert "log_level" in schema["properties"]

        # Check required fields (conversation_configuration_id is optional
        # to support ConversationRelay-only mode).
        assert "required" in schema
        required_fields = schema["required"]
        assert "api_key" in required_fields
        assert "api_secret" in required_fields
        assert "conversation_configuration_id" not in required_fields
        # phone_number is optional at the schema/field level — it's back-filled
        # from phone_numbers (or vice versa) and the "at least one of the two"
        # requirement is enforced by a model validator, not schema-level
        # required-ness. See test_at_least_one_phone_required.
        assert "phone_number" not in required_fields
        assert "auth_token" in required_fields
        assert "account_sid" in required_fields

    def test_config_equality(self):
        """Test config equality comparison."""
        base_config = {
            "account_sid": "ACtest123",
            "auth_token": "test_token_123",
            "api_key": "SK123",
            "api_secret": "test_api_token",
            "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
            "phone_number": "+15551234567",
        }
        config1 = TACConfig(**base_config)
        config2 = TACConfig(**base_config)

        different_config = base_config.copy()
        different_config["auth_token"] = "different_token"
        config3 = TACConfig(**different_config)

        assert config1 == config2
        assert config1 != config3

    def test_missing_required_fields(self):
        """Test that missing required fields raise validation error."""
        with pytest.raises(ValidationError) as exc_info:
            TACConfig()

        error = exc_info.value
        assert "auth_token" in str(error)
        assert "account_sid" in str(error)
        assert "api_key" in str(error)
        assert "api_secret" in str(error)
        # phone_number/phone_numbers are optional at the config level; the
        # Voice and SMS channels enforce them at construction.
        assert "phone_number" not in str(error)

    def test_minimal_relay_only_config(self):
        """Test that relay-only mode only requires conversation_configuration_id to be omitted."""
        config = TACConfig(
            account_sid="ACtest123",
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_secret",
            phone_number="+15551234567",
        )
        assert config.phone_number == "+15551234567"
        assert config.conversation_configuration_id is None

    def test_config_with_region(self):
        config = TACConfig(
            account_sid="ACtest123",
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            region="au1",
        )
        assert config.region == "au1"

    def test_config_without_region(self):
        config = TACConfig(
            account_sid="ACtest123",
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
        )
        assert config.region is None

    def test_config_region_strips_whitespace(self):
        config = TACConfig(
            account_sid="ACtest123",
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            region="  au1  ",
        )
        assert config.region == "au1"

    def test_config_region_empty_string_becomes_none(self):
        config = TACConfig(
            account_sid="ACtest123",
            auth_token="test_token_123",
            api_key="SK123",
            api_secret="test_api_token",
            conversation_configuration_id="conv_configuration_test1230000000000000000000",
            phone_number="+15551234567",
            region="",
        )
        assert config.region is None

    def test_config_region_rejects_invalid_values(self):
        invalid_regions = [
            "has spaces",
            "has/slash",
            "has:colon",
            "UPPERCASE",
            "-leading-dash",
            "trailing-dash-",
        ]
        for region in invalid_regions:
            with pytest.raises(ValidationError, match="Invalid Twilio region format"):
                TACConfig(
                    account_sid="ACtest123",
                    auth_token="test_token_123",
                    api_key="SK123",
                    api_secret="test_api_token",
                    conversation_configuration_id="conv_configuration_test1230000000000000000000",
                    phone_number="+15551234567",
                    region=region,
                )


BASE = {
    "account_sid": "ACtest",
    "auth_token": "tok",
    "api_key": "SK123",
    "api_secret": "sec",
}


def test_phone_singular_backfills_plural():
    cfg = TACConfig(**BASE, phone_number="+1555")
    assert cfg.phone_number == "+1555"
    assert cfg.phone_numbers == ["+1555"]


def test_phone_plural_backfills_default_from_first():
    cfg = TACConfig(**BASE, phone_numbers=["+1555", "+1444"])
    assert cfg.phone_number == "+1555"
    assert cfg.phone_numbers == ["+1555", "+1444"]


def test_phone_default_added_to_plural_when_missing_and_deduped():
    cfg = TACConfig(**BASE, phone_number="+1999", phone_numbers=["+1555", "+1555", "+1444"])
    # default kept first, list de-duplicated, order otherwise preserved
    assert cfg.phone_number == "+1999"
    assert cfg.phone_numbers == ["+1999", "+1555", "+1444"]


def test_phone_default_moved_to_front_when_present_but_not_first():
    cfg = TACConfig(**BASE, phone_number="+1555", phone_numbers=["+1444", "+1555"])
    assert cfg.phone_number == "+1555"
    assert cfg.phone_numbers == ["+1555", "+1444"]


def test_phone_entries_stripped():
    cfg = TACConfig(**BASE, phone_numbers=[" +1555 ", "+1444"])
    assert cfg.phone_numbers == ["+1555", "+1444"]


def test_phone_number_optional():
    """phone_number/phone_numbers are optional at the config level."""
    cfg = TACConfig(**BASE, rcs_sender_id="rcs:agent")
    assert cfg.phone_number is None
    assert cfg.phone_numbers == []


def test_rcs_and_whatsapp_optional_and_symmetric():
    cfg = TACConfig(
        **BASE, phone_number="+1555", rcs_sender_ids=["rcs:a"], whatsapp_number="whatsapp:+1555"
    )
    assert cfg.rcs_sender_id == "rcs:a"
    assert cfg.rcs_sender_ids == ["rcs:a"]
    assert cfg.whatsapp_number == "whatsapp:+1555"
    assert cfg.whatsapp_numbers == ["whatsapp:+1555"]
    # unset optional senders stay empty, no error
    assert cfg.rcs_sender_id is None or isinstance(cfg.rcs_sender_id, str)


def test_rcs_and_whatsapp_empty_when_unset():
    cfg = TACConfig(**BASE, phone_number="+1555")
    assert cfg.rcs_sender_id is None
    assert cfg.rcs_sender_ids == []
    assert cfg.whatsapp_number is None
    assert cfg.whatsapp_numbers == []


_REQUIRED = {
    "auth_token": "token-a",
    "api_key": "SK123",
    "api_secret": "test_api_token",
    "account_sid": "AC" + "a" * 32,
    "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
    "phone_number": "+15555550100",
}

_VOICE_PATH_DEFAULTS = {
    "voice_websocket_path": "/ws",
    "voice_action_path": "/conversation-relay-callback",
    "voice_call_event_path": "/twilio/call-events",
}


class TestTACConfigVoicePaths:
    @pytest.mark.parametrize("field", list(_VOICE_PATH_DEFAULTS))
    @pytest.mark.parametrize("value", ["", "   ", None])
    def test_uses_the_default_for_an_empty_voice_path(self, field: str, value: object) -> None:
        config = TACConfig(**_REQUIRED, **{field: value})
        assert getattr(config, field) == _VOICE_PATH_DEFAULTS[field]

    @pytest.mark.parametrize("field", list(_VOICE_PATH_DEFAULTS))
    def test_trims_a_voice_path(self, field: str) -> None:
        config = TACConfig(**_REQUIRED, **{field: " /custom "})
        assert getattr(config, field) == "/custom"

    @pytest.mark.parametrize("field", list(_VOICE_PATH_DEFAULTS))
    def test_rejects_a_voice_path_without_a_leading_slash(self, field: str) -> None:
        with pytest.raises(ValidationError, match='Path must start with "/"'):
            TACConfig(**_REQUIRED, **{field: "custom"})


class TestTACConfigFormatChecks:
    """Format checks shared with the TypeScript SDK's TACConfigSchema."""

    CONV_ID = "conv_configuration_" + "0" * 26
    FLOW_SID = "FW" + "a" * 32

    def test_accepts_valid_values(self) -> None:
        cfg = TACConfig(
            **BASE,
            conversation_configuration_id=self.CONV_ID,
            studio_handoff_flow_sid=self.FLOW_SID,
            rcs_sender_ids=["rcs:brand_acme_agent", "rcs:+1234567890"],
            whatsapp_numbers=["whatsapp:+1234567890"],
        )
        assert cfg.conversation_configuration_id == self.CONV_ID
        assert cfg.studio_handoff_flow_sid == self.FLOW_SID

    @pytest.mark.parametrize(
        "value",
        [
            "conv_configuration_test123",
            "conv_configuration_" + "A" * 26,
            "conv_configuration_" + "0" * 27,
            "default_config",
        ],
    )
    def test_rejects_a_malformed_conversation_configuration_id(self, value: str) -> None:
        with pytest.raises(ValidationError, match="Invalid Conversation Configuration ID format"):
            TACConfig(**BASE, conversation_configuration_id=value)

    @pytest.mark.parametrize(
        "value",
        ["FW" + "x" * 32, "FW" + "A" * 32, "FW" + "a" * 31, "WF" + "a" * 32, "FW../../x"],
    )
    def test_rejects_a_malformed_studio_flow_sid(self, value: str) -> None:
        with pytest.raises(ValidationError, match="Invalid Studio Flow SID format"):
            TACConfig(**BASE, studio_handoff_flow_sid=value)

    @pytest.mark.parametrize("field", ["conversation_configuration_id", "studio_handoff_flow_sid"])
    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_id_becomes_none(self, field: str, blank: str) -> None:
        cfg = TACConfig(**BASE, **{field: blank})
        assert getattr(cfg, field) is None

    def test_ids_are_stripped(self) -> None:
        cfg = TACConfig(
            **BASE,
            conversation_configuration_id=f"  {self.CONV_ID} ",
            studio_handoff_flow_sid=f" {self.FLOW_SID}  ",
        )
        assert cfg.conversation_configuration_id == self.CONV_ID
        assert cfg.studio_handoff_flow_sid == self.FLOW_SID

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"rcs_sender_id": "brand_acme_agent"},
            {"rcs_sender_id": "rcs:"},
            {"rcs_sender_ids": ["rcs:ok", "+1234567890"]},
        ],
    )
    def test_rejects_a_malformed_rcs_sender_id(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="RCS sender ID must be in format"):
            TACConfig(**BASE, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"whatsapp_number": "+1234567890"},
            {"whatsapp_number": "whatsapp:+1xxxxxxxxxx"},
            {"whatsapp_number": "whatsapp:1234567890"},
            {"whatsapp_numbers": ["whatsapp:+1234567890", "whatsapp:alt_agent"]},
        ],
    )
    def test_rejects_a_malformed_whatsapp_number(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="WhatsApp number must be in format"):
            TACConfig(**BASE, **kwargs)

    def test_sender_entries_are_checked_after_stripping_and_dropping_blanks(self) -> None:
        cfg = TACConfig(
            **BASE,
            rcs_sender_id="  rcs:main ",
            rcs_sender_ids=["", " rcs:alt"],
            whatsapp_numbers=["  ", "whatsapp:+1555 "],
        )
        assert cfg.rcs_sender_ids == ["rcs:main", "rcs:alt"]
        assert cfg.whatsapp_numbers == ["whatsapp:+1555"]
