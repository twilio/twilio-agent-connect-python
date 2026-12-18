"""Tests for the TAC channel registry and activity tracking used by multi-tenant serving."""

import logging
from collections.abc import Iterator
from typing import Any

import pytest

from tac import TAC
from tac.channels.sms import SMSChannel
from tac.channels.voice import VoiceChannel
from tac.channels.voice.media_streams.openai_realtime import OpenAIRealtimeProviderConfig

ACCOUNT_SID = "AC" + "a" * 32


def make_tac(**overrides: object) -> TAC:
    config: dict[str, object] = {
        "account_sid": ACCOUNT_SID,
        "auth_token": "token",
        "api_key": "SKkey",
        "api_secret": "secret",
        "phone_number": "+15555550100",
        "voice_public_domain": "agents.example.com",
        "conversation_configuration_id": "conv_configuration_test0000000000000000000000",
    }
    config.update(overrides)
    return TAC(config=config)


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeClock]:
    fake = FakeClock()
    monkeypatch.setattr("tac.core.tac._monotonic", fake)
    yield fake


class TestChannelRegistry:
    def test_starts_empty(self) -> None:
        tac = make_tac()
        assert tac.channels == ()
        assert tac.get_channel("SMS") is None

    def test_registers_and_looks_up_by_name(self) -> None:
        tac = make_tac()
        sms = SMSChannel(tac)
        voice = VoiceChannel(tac)
        tac.register_channel(sms)
        tac.register_channel(voice)
        assert tac.get_channel("SMS") is sms
        assert tac.get_channel("voice") is voice
        assert tac.channels == (sms, voice)

    def test_registers_a_media_streams_voice_channel_as_voice(self) -> None:
        tac = make_tac()
        config = OpenAIRealtimeProviderConfig(
            openai_api_key="sk-test", default_session_config={"model": "m"}
        )
        voice = VoiceChannel(tac, config=config)
        tac.register_channel(voice)
        assert tac.get_channel("VOICE") is voice
        relay = VoiceChannel(tac)
        tac.register_channel(relay)
        assert tac.get_channel("VOICE") is relay
        assert tac.channels == (relay,)

    def test_registering_the_same_channel_twice_is_a_no_op(self) -> None:
        tac = make_tac()
        sms = SMSChannel(tac)
        tac.register_channel(sms)
        tac.register_channel(sms)
        assert tac.channels == (sms,)

    def test_replaces_a_second_channel_of_the_same_kind(self) -> None:
        tac = make_tac()
        first = SMSChannel(tac)
        second = SMSChannel(tac)
        voice = VoiceChannel(tac)
        tac.register_channel(first)
        tac.register_channel(voice)
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        logging.getLogger("tac").addHandler(handler)
        try:
            tac.register_channel(second)
        finally:
            logging.getLogger("tac").removeHandler(handler)
        assert tac.get_channel("SMS") is second
        assert tac.channels == (second, voice)
        replacing: Any = next(
            r for r in records if r.getMessage() == "Replacing existing channel registration"
        )
        assert replacing.levelno == logging.INFO
        assert replacing.channel == "sms"

    def test_rejects_a_channel_built_for_another_tac(self) -> None:
        tac = make_tac()
        other = make_tac()
        with pytest.raises(ValueError, match="another TAC"):
            tac.register_channel(SMSChannel(other))


class TestActivityTracking:
    def test_starts_idle(self, clock: FakeClock) -> None:
        assert make_tac().is_idle()

    def test_is_busy_while_any_activity_is_open(self, clock: FakeClock) -> None:
        tac = make_tac()
        release_a = tac.track_activity()
        release_b = tac.track_activity()
        release_a()
        assert not tac.is_idle()
        release_b()
        assert tac.is_idle()

    def test_ignores_a_release_called_twice(self, clock: FakeClock) -> None:
        tac = make_tac()
        release_a = tac.track_activity()
        release_b = tac.track_activity()
        release_a()
        release_a()
        assert not tac.is_idle()
        release_b()
        assert tac.is_idle()

    def test_records_when_it_last_went_idle(self, clock: FakeClock) -> None:
        tac = make_tac()
        assert tac.last_active_at == 1_000.0
        release = tac.track_activity()
        clock.now = 5_000.0
        assert tac.last_active_at == 5_000.0  # busy counts as active now
        clock.now = 7_000.0
        release()
        clock.now = 9_000.0
        assert tac.last_active_at == 7_000.0


class TestLogContext:
    def test_adds_fields_to_records_inside_the_block_only(self) -> None:
        import logging

        from tac.core.logging import get_logger, log_context

        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # type: ignore[method-assign]
        logger = get_logger("test_log_context")
        logger.logger.addHandler(handler)
        logger.logger.setLevel(logging.INFO)
        try:
            with log_context(account_sid=ACCOUNT_SID):
                logger.info("inside")
            logger.info("outside")
        finally:
            logger.logger.removeHandler(handler)
        inside, outside = records
        assert inside.account_sid == ACCOUNT_SID  # type: ignore[attr-defined]
        assert not hasattr(outside, "account_sid")

    @pytest.mark.asyncio
    async def test_is_inherited_by_tasks_created_inside_the_block(self) -> None:
        import asyncio

        from tac.core.logging import _log_context, log_context

        with log_context(account_sid=ACCOUNT_SID):
            task = asyncio.create_task(asyncio.sleep(0, result=None))
            seen = asyncio.create_task(_read_context())
        await task
        assert (await seen) == {"account_sid": ACCOUNT_SID}
        assert _log_context.get() == {}


async def _read_context() -> dict[str, object]:
    from tac.core.logging import _log_context

    return _log_context.get()
