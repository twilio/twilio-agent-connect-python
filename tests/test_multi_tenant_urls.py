"""Tests for ``TACConfig.account_sid_in_callback_urls``: tagging the URLs TAC mints."""

import pytest
from pydantic import ValidationError

from tac.channels.voice.conversation_relay.config import ConversationRelayProviderConfig
from tac.channels.voice.conversation_relay.twiml import TwiMLBuilderConversationRelay
from tac.channels.voice.media_streams.openai_realtime import OpenAIRealtimeProviderConfig
from tac.channels.voice.media_streams.twiml import TwiMLBuilderMediaStreams
from tac.core.config import CALL_EVENT_KINDS, TACConfig
from tac.models.voice import VoiceTwiMLOptionsConversationRelay

ACCOUNT_SID = "AC" + "a" * 32


def make_config(**overrides: object) -> TACConfig:
    values: dict[str, object] = {
        "account_sid": ACCOUNT_SID,
        "auth_token": "token",
        "api_key": "SKkey",
        "api_secret": "secret",
        "phone_number": "+15555550100",
        "voice_public_domain": "agents.example.com",
    }
    values.update(overrides)
    return TACConfig(**values)  # type: ignore[arg-type]


def relay_twiml(
    config: TACConfig, per_call: VoiceTwiMLOptionsConversationRelay | None = None
) -> str:
    builder = TwiMLBuilderConversationRelay(config, ConversationRelayProviderConfig())
    return builder.build("test", per_call=per_call)


class TestAccountSidInCallbackUrls:
    def test_defaults_to_off_so_single_tenant_urls_are_unchanged(self) -> None:
        config = make_config()
        assert config.account_sid_in_callback_urls is False
        assert config.call_event_url("status") == (
            "https://agents.example.com/twilio/call-events/status"
        )
        twiml = relay_twiml(config)
        assert 'url="wss://agents.example.com/ws"' in twiml
        assert 'action="https://agents.example.com/conversation-relay-callback"' in twiml

    @pytest.mark.parametrize("kind", CALL_EVENT_KINDS)
    def test_adds_account_sid_to_call_event_urls(self, kind: str) -> None:
        config = make_config(account_sid_in_callback_urls=True)
        assert config.call_event_url(kind) == (  # type: ignore[arg-type]
            f"https://agents.example.com/twilio/call-events/{kind}?accountSid={ACCOUNT_SID}"
        )

    def test_adds_account_sid_to_relay_websocket_and_action_urls(self) -> None:
        twiml = relay_twiml(make_config(account_sid_in_callback_urls=True))
        assert f'url="wss://agents.example.com/ws?accountSid={ACCOUNT_SID}"' in twiml
        assert (
            f'action="https://agents.example.com/conversation-relay-callback'
            f'?accountSid={ACCOUNT_SID}"'
        ) in twiml

    def test_tags_urls_built_on_instance_public_domain(self) -> None:
        config = make_config(
            account_sid_in_callback_urls=True, instance_public_domain="replica-1.example.com"
        )
        assert config.call_event_url("amd") == (
            f"https://replica-1.example.com/twilio/call-events/amd?accountSid={ACCOUNT_SID}"
        )
        assert f'url="wss://replica-1.example.com/ws?accountSid={ACCOUNT_SID}"' in relay_twiml(
            config
        )

    def test_leaves_app_supplied_urls_alone(self) -> None:
        twiml = relay_twiml(
            make_config(account_sid_in_callback_urls=True),
            VoiceTwiMLOptionsConversationRelay(
                websocket_url="wss://custom.example.com/socket",
                action_url="https://custom.example.com/action",
            ),
        )
        assert 'url="wss://custom.example.com/socket"' in twiml
        assert 'action="https://custom.example.com/action"' in twiml

    def test_does_not_tag_the_studio_handoff_action_url(self) -> None:
        twiml = relay_twiml(
            make_config(account_sid_in_callback_urls=True, studio_handoff_flow_sid="FW" + "0" * 32)
        )
        assert "accountSid=" not in twiml.split("<ConversationRelay")[0]

    def test_does_not_tag_the_media_streams_url_which_rejects_query_strings(self) -> None:
        builder = TwiMLBuilderMediaStreams(
            make_config(account_sid_in_callback_urls=True),
            OpenAIRealtimeProviderConfig(
                openai_api_key="sk-test", default_session_config={"model": "m"}
            ),
        )
        twiml = builder.build("test")
        assert 'url="wss://agents.example.com/ws"' in twiml
        assert "accountSid=" not in twiml

    def test_keeps_blank_query_params_when_tagging(self) -> None:
        config = make_config(account_sid_in_callback_urls=True)
        assert config.tag_callback_url("wss://agents.example.com/ws?flag=&mode=voice") == (
            f"wss://agents.example.com/ws?flag=&mode=voice&accountSid={ACCOUNT_SID}"
        )

    def test_returns_none_for_call_event_urls_without_a_public_domain(self) -> None:
        config = make_config(account_sid_in_callback_urls=True, voice_public_domain=None)
        assert config.call_event_url("status") is None

    def test_rejects_a_non_boolean_value(self) -> None:
        with pytest.raises(ValidationError):
            make_config(account_sid_in_callback_urls="maybe")
