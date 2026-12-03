"""Tests for log level parsing in TACConfig, TACConfig.from_env() and setup_logging()."""

import logging
import warnings
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from tac import TACConfig
from tac.core import logging as tac_logging
from tac.core.logging import InvalidLogLevelWarning, normalize_log_level, setup_logging

VALID = [
    ("DEBUG", "DEBUG"),
    ("debug", "DEBUG"),
    ("Info", "INFO"),
    ("  warning\n", "WARNING"),
    ("warn", "WARNING"),
    ("WARN", "WARNING"),
    (" Error ", "ERROR"),
    ("critical", "CRITICAL"),
    ("fatal", "CRITICAL"),
]
INVALID = ["NOTSET", "notset", "degub", "basic_format", "BASIC_FORMAT", "10", "trace", "silent"]


@pytest.fixture(autouse=True)
def _reset_env_warning_cache() -> Iterator[None]:
    tac_logging._warned_env_log_levels.clear()
    yield
    tac_logging._warned_env_log_levels.clear()


@pytest.fixture
def _tac_logger_state() -> Iterator[None]:
    """Restore the `tac` logger after setup_logging() reconfigures it."""
    logger = logging.getLogger("tac")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def _config(**kwargs: str) -> TACConfig:
    return TACConfig(
        account_sid="AC123",
        auth_token="token",
        api_key="SK123",
        api_secret="secret",
        **kwargs,
    )


def _set_env(monkeypatch: pytest.MonkeyPatch, log_level: str | None) -> None:
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC123")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
    monkeypatch.setenv("TWILIO_API_KEY", "SK123")
    monkeypatch.setenv("TWILIO_API_SECRET", "secret")
    monkeypatch.delenv("TWILIO_CONVERSATION_CONFIGURATION_ID", raising=False)
    if log_level is None:
        monkeypatch.delenv("TWILIO_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("TWILIO_LOG_LEVEL", log_level)


class TestNormalizeLogLevel:
    @pytest.mark.parametrize(("value", "expected"), VALID)
    def test_valid(self, value: str, expected: str) -> None:
        assert normalize_log_level(value) == expected

    @pytest.mark.parametrize("value", [*INVALID, "", "   "])
    def test_invalid(self, value: str) -> None:
        with pytest.raises(ValueError, match="Invalid log level") as exc:
            normalize_log_level(value)
        assert "DEBUG, INFO, WARNING, ERROR, CRITICAL" in str(exc.value)


class TestConfigLogLevel:
    def test_default_is_info(self) -> None:
        assert _config().log_level == "INFO"

    @pytest.mark.parametrize(("value", "expected"), VALID)
    def test_valid_is_normalized(self, value: str, expected: str) -> None:
        assert _config(log_level=value).log_level == expected

    @pytest.mark.parametrize("value", [*INVALID, ""])
    def test_invalid_fails_validation(self, value: str) -> None:
        with pytest.raises(ValidationError) as exc:
            _config(log_level=value)
        message = str(exc.value)
        assert "log_level" in message
        assert f"Invalid log level {value!r}" in message
        assert "DEBUG, INFO, WARNING, ERROR, CRITICAL" in message


class TestFromEnvLogLevel:
    @pytest.mark.parametrize(("value", "expected"), VALID)
    def test_valid(self, monkeypatch: pytest.MonkeyPatch, value: str, expected: str) -> None:
        _set_env(monkeypatch, value)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert TACConfig.from_env().log_level == expected

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_unset_or_empty_is_info_without_warning(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> None:
        _set_env(monkeypatch, value)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert TACConfig.from_env().log_level == "INFO"

    @pytest.mark.parametrize("value", INVALID)
    def test_invalid_falls_back_to_info_with_warning(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        _set_env(monkeypatch, value)
        with pytest.warns(InvalidLogLevelWarning) as record:
            config = TACConfig.from_env()
        assert config.log_level == "INFO"
        assert len(record) == 1
        message = str(record[0].message)
        assert f"TWILIO_LOG_LEVEL={value!r}" in message
        assert "using INFO" in message
        assert "DEBUG, INFO, WARNING, ERROR, CRITICAL" in message
        # stacklevel points at the caller of from_env(), not at TAC internals
        assert record[0].filename == __file__

    def test_warns_once_per_distinct_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            for value in ["degub", "degub", "verbose", "degub", "verbose"]:
                _set_env(monkeypatch, value)
                TACConfig.from_env()
        messages = [str(w.message) for w in record if w.category is InvalidLogLevelWarning]
        assert len(messages) == 2
        assert "'degub'" in messages[0]
        assert "'verbose'" in messages[1]

    def test_warning_is_a_user_warning(self) -> None:
        assert issubclass(InvalidLogLevelWarning, UserWarning)


@pytest.mark.usefixtures("_tac_logger_state")
class TestSetupLogging:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("debug", logging.DEBUG), (" warn ", logging.WARNING), ("FATAL", logging.CRITICAL)],
    )
    def test_valid(self, value: str, expected: int) -> None:
        assert setup_logging(log_level=value).level == expected

    @pytest.mark.parametrize("value", ["NOTSET", "basic_format", "degub"])
    def test_invalid_raises_and_leaves_logger_untouched(self, value: str) -> None:
        logger = setup_logging(log_level="ERROR")
        handlers = list(logger.handlers)
        with pytest.raises(ValueError, match="Invalid log level"):
            setup_logging(log_level=value)
        assert logger.level == logging.ERROR
        assert logger.handlers == handlers
