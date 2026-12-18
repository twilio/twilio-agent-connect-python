"""How TAC configures the process-wide `tac` logger and tags tenant records."""

import json
import logging
from collections.abc import Iterator
from typing import Any, NamedTuple
from urllib.parse import urlparse

import pytest

from tac import TAC, TACConfig, TACConfigurationResult
from tac.channels.sms import SMSChannel
from tac.core.instance_cache import create_tac_instance_cache
from tac.core.logging import JSONFormatter, get_logger, log_context
from tac.server import TACFastAPIServer, TACServerConfig

SID_A = "AC" + "a" * 32


def config(**overrides: Any) -> TACConfig:
    values: dict[str, Any] = {
        "account_sid": SID_A,
        "auth_token": "token",
        "api_key": "SKkey",
        "api_secret": "secret",
        "conversation_configuration_id": "conv_configuration_test1230000000000000000000",
        "phone_number": "+15555550100",
        "voice_public_domain": "agents.example.com",
    }
    values.update(overrides)
    return TACConfig(**values)


class Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def tac_logger() -> Iterator[logging.Logger]:
    """The `tac` logger with no handlers, restored afterwards."""
    logger = logging.getLogger("tac")
    saved = (logger.handlers[:], logger.level, logger.propagate)
    logger.handlers.clear()
    yield logger
    logger.handlers[:], logger.level, logger.propagate = saved


class TestConfiguresTheTacLoggerOnce:
    def test_first_tac_installs_a_handler_and_sets_the_level(
        self, tac_logger: logging.Logger
    ) -> None:
        TAC(config(log_level="DEBUG"))
        assert len(tac_logger.handlers) == 1
        assert tac_logger.level == logging.DEBUG

    def test_later_tacs_keep_the_level_and_handler(self, tac_logger: logging.Logger) -> None:
        TAC(config(log_level="DEBUG"))
        handler = tac_logger.handlers[0]
        TAC(config(log_level="ERROR"))
        assert tac_logger.handlers == [handler]
        assert tac_logger.level == logging.DEBUG

    @pytest.mark.asyncio
    async def test_cache_configures_the_tac_logger_before_the_first_build(
        self, tac_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TWILIO_LOG_LEVEL", "DEBUG")
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: None,
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        assert len(tac_logger.handlers) == 1
        assert tac_logger.level == logging.DEBUG
        await cache.shutdown()

    def test_multi_tenant_server_configures_the_tac_logger_at_construction(
        self, tac_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TWILIO_LOG_LEVEL", raising=False)
        TACFastAPIServer(get_tac=lambda sid, verify: None, config=TACServerConfig())
        assert len(tac_logger.handlers) == 1
        assert tac_logger.level == logging.INFO

    @pytest.mark.asyncio
    async def test_a_tenant_log_level_does_not_change_the_level(
        self, tac_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TWILIO_LOG_LEVEL", "WARNING")
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: TACConfigurationResult(
                config=config(account_sid=sid, log_level="DEBUG"), context=None
            ),
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        try:
            assert await cache.get_tac(SID_A) is not None
        finally:
            await cache.shutdown()
        assert tac_logger.level == logging.WARNING

    def test_records_before_the_first_build_are_masked(
        self, tac_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
    ) -> None:
        create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: None,
            configure_tac_instance=lambda tac, sid, ctx: None,
        )
        get_logger("test_early").warning("Unknown caller +15555550100", email="person@example.com")
        out = capsys.readouterr().out
        assert "Unknown caller ***" in out
        assert "+15555550100" not in out
        assert "person@example.com" not in out

    def test_keeps_a_handler_the_app_installed(self, tac_logger: logging.Logger) -> None:
        app_handler = Records()
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.WARNING)
        TAC(config(log_level="DEBUG"))
        assert tac_logger.handlers == [app_handler]
        assert tac_logger.level == logging.WARNING


class TestTagsRecordsWithTheContextATacWasBuiltIn:
    @pytest.fixture
    def records(self, tac_logger: logging.Logger) -> Records:
        handler = Records()
        tac_logger.addHandler(handler)
        tac_logger.setLevel(logging.DEBUG)
        return handler

    def _account_sids(self, records: Records) -> set[object]:
        return {getattr(r, "account_sid", None) for r in records.records}

    def test_tac_clients_and_channels_log_with_the_bound_context(self, records: Records) -> None:
        with log_context(account_sid=SID_A):
            tac = TAC(config())
            channel = SMSChannel(tac)
        records.records.clear()

        tac.logger.info("from tac")
        assert tac.conversation_orchestrator_client is not None
        tac.conversation_orchestrator_client.logger.info("from client")
        channel.logger.info("from channel")

        assert len(records.records) == 3
        assert self._account_sids(records) == {SID_A}

    def test_tac_built_outside_a_context_adds_no_fields(self, records: Records) -> None:
        tac = TAC(config())
        records.records.clear()
        tac.logger.info("untagged")
        assert self._account_sids(records) == {None}

    @pytest.mark.asyncio
    async def test_cache_built_tac_tags_records_outside_requests(self, records: Records) -> None:
        channels: list[SMSChannel] = []
        cache = create_tac_instance_cache(
            get_tac_configuration_for_account_sid=lambda sid: TACConfigurationResult(
                config=config(account_sid=sid), context=None
            ),
            configure_tac_instance=lambda tac, sid, ctx: channels.append(SMSChannel(tac)),
        )
        try:
            tac = await cache.get_tac(SID_A)
            assert tac is not None
            records.records.clear()

            tac.logger.info("from tac")
            channels[0].logger.info("from channel")
        finally:
            await cache.shutdown()

        assert len(records.records) == 2
        assert self._account_sids(records) == {SID_A}


class TestMasksRecordsForAppHandlers:
    def test_app_handler_gets_masked_message_fields_and_exception(
        self, tac_logger: logging.Logger
    ) -> None:
        app_handler = Records()
        app_handler.setFormatter(logging.Formatter("%(message)s %(caller)s"))
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)
        logger = get_logger("test_masking")

        try:
            raise ValueError("lookup failed for person@example.com")
        except ValueError:
            logger.error("Inbound from +15555550100", caller="+15555550100", exc_info=True)

        output = app_handler.format(app_handler.records[0])
        assert "+15555550100" not in output
        assert "person@example.com" not in output
        assert output.startswith("Inbound from *** ***")

    def test_masks_strings_nested_in_structured_fields(self, tac_logger: logging.Logger) -> None:
        app_handler = Records()
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)
        details = {"caller": "+15555550100", "to": ["person@example.com"], "count": 2}

        get_logger("test_masking").info("event", details=details)

        record: Any = app_handler.records[0]
        assert record.details == {"caller": "***", "to": ["***"], "count": 2}
        assert details["caller"] == "+15555550100"

    def test_app_handler_never_sees_the_raw_exception(self, tac_logger: logging.Logger) -> None:
        app_handler = Records()
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)

        try:
            raise ValueError("lookup failed for person@example.com")
        except ValueError:
            get_logger("test_masking").error("Lookup failed", exc_info=True)

        record = app_handler.records[0]
        assert record.exc_info is None
        assert record.exc_text is not None
        assert "ValueError: lookup failed for ***" in record.exc_text
        assert "ValueError: lookup failed for ***" in logging.Formatter().format(record)

    def test_json_formatter_keeps_the_masked_exception(self, tac_logger: logging.Logger) -> None:
        app_handler = Records()
        app_handler.setFormatter(JSONFormatter())
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)

        try:
            raise ValueError("lookup failed for person@example.com")
        except ValueError:
            get_logger("test_masking").error("Lookup failed", exc_info=True)

        output = json.loads(app_handler.format(app_handler.records[0]))
        assert "ValueError: lookup failed for ***" in output["exception"]

    def test_logs_named_tuples_and_masks_their_values(self, tac_logger: logging.Logger) -> None:
        class Address(NamedTuple):
            phone: str
            label: str

        app_handler = Records()
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)
        logger = get_logger("test_masking")

        logger.info("event", endpoint=urlparse("https://agents.example.com/path"))
        logger.info("event", address=Address("+15555550100", "home"))

        records: Any = app_handler.records
        assert records[0].endpoint == ("https", "agents.example.com", "/path", "", "", "")
        assert records[1].address == ("***", "home")

    def test_logs_a_self_referencing_field(self, tac_logger: logging.Logger) -> None:
        app_handler = Records()
        tac_logger.addHandler(app_handler)
        tac_logger.setLevel(logging.DEBUG)
        details: dict[str, Any] = {"caller": "+15555550100"}
        details["self"] = details

        get_logger("test_masking").info("event", details=details)

        record: Any = app_handler.records[0]
        assert record.details == {"caller": "***", "self": "[Circular]"}
