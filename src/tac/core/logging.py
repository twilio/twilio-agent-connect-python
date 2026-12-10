"""Structured logging configuration for the Twilio Agent Connect."""

import json
import logging
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any

# Fields added to every ContextLogger record in the current context, e.g. the
# tenant's account_sid while a multi-tenant server handles its request. Tasks
# created inside the context inherit it.
_EMPTY_FIELDS: Mapping[str, Any] = MappingProxyType({})
_log_context: ContextVar[Mapping[str, Any]] = ContextVar("tac_log_context", default=_EMPTY_FIELDS)


# The tag map of the TAC being constructed, so the clients and processor it
# builds share it (see `TAC._log_fields`).
_constructing_tac_fields: ContextVar[dict[str, Any] | None] = ContextVar(
    "tac_constructing_tac_fields", default=None
)


@contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Add `fields` to every TAC log record emitted inside the block.

    A TAC built inside the block, and its clients, channels and providers, keep
    the fields on their own log records afterwards too.
    """
    token = _log_context.set({**_log_context.get(), **fields})
    try:
        yield
    finally:
        _log_context.reset(token)


@contextmanager
def _constructing_tac(fields: dict[str, Any]) -> Iterator[None]:
    token = _constructing_tac_fields.set(fields)
    try:
        yield
    finally:
        _constructing_tac_fields.reset(token)


def _new_tac_log_fields() -> dict[str, Any]:
    """A TAC's tag map, starting from the log context it is built in.

    A multi-tenant cache builds each tenant's TAC inside
    `log_context(account_sid=...)`, so the TAC keeps that tag outside requests.
    """
    return dict(_log_context.get())


def _tac_bound_logger(name: str, fields: Mapping[str, Any] | None = None) -> "ContextLogger":
    """A logger whose records carry a TAC's tag map, read when each record is logged.

    `fields` defaults to the map of the TAC being constructed, else the current
    log context. Reading at log time lets a multi-tenant server tag a TAC on its
    first request and have the components built earlier follow.
    """
    if fields is None:
        fields = _constructing_tac_fields.get()
        if fields is None:
            fields = _new_tac_log_fields()
    logger = get_logger(name)
    logger._shared = fields
    return logger


# Standard logging attributes that should not be included in structured output
_RESERVED_LOG_ATTRS = {
    "name",
    "msg",
    "args",
    "created",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "thread",
    "threadName",
    "exc_info",
    "exc_text",
    "stack_info",
    "taskName",
}


_PHONE_RE = re.compile(
    r"(?<!\w)"
    r"(?:\+\d[\d\-\s()]{6,}\d"
    r"|(?:\(\d{3}\)\s*|\d{3}[\-.\s]?)\d{3}[\-.\s]?\d{4}"
    r"|\d{10})"
    r"(?!\w)"
)
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_REDACTED = "***"


def _scrub_pii(value: str) -> str:
    """Replace phone-number and email patterns with ``***``."""
    value = _PHONE_RE.sub(_REDACTED, value)
    value = _EMAIL_RE.sub(_REDACTED, value)
    return value


def _scrub_field(value: Any, seen: frozenset[int] = frozenset()) -> Any:
    """`_scrub_pii` every string in `value`, copying containers.

    Subclasses come back as their base container (a named tuple as a tuple), since
    their constructors can't be relied on to take an iterable.
    """
    if isinstance(value, str):
        return _scrub_pii(value)
    if not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return value
    if id(value) in seen:
        return "[Circular]"
    seen = seen | {id(value)}
    if isinstance(value, Mapping):
        return {k: _scrub_field(v, seen) for k, v in value.items()}
    base = next(t for t in (list, tuple, set, frozenset) if isinstance(value, t))
    return base(_scrub_field(v, seen) for v in value)


class _ScrubPiiFilter(logging.Filter):
    """Mask phone numbers and emails in a record before any handler sees it.

    Attached to each TAC logger rather than to TAC's handler, so records stay
    masked when the app replaces the handler on the `tac` logger.
    """

    _exception_formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _scrub_pii(record.getMessage())
        record.args = None
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS:
                record.__dict__[key] = _scrub_field(value)
        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self._exception_formatter.formatException(record.exc_info)
            record.exc_text = _scrub_pii(record.exc_text)
            # Handlers that format exc_info themselves would print it unmasked.
            record.exc_info = None
        return True


_SCRUB_PII_FILTER = _ScrubPiiFilter()


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging using only stdlib."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize JSON formatter."""
        super().__init__(*args, **kwargs)

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON.

        Args:
            record: Log record to format

        Returns:
            JSON-formatted log string
        """
        log_data: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "message": _scrub_pii(record.getMessage()),
        }

        # Add exception info if present
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            log_data["exception"] = _scrub_pii(record.exc_text)

        # Add extra fields from LogRecord
        # Skip standard fields and internal fields
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
                log_data[key] = _scrub_pii(str(value)) if isinstance(value, str) else value

        return json.dumps(log_data, default=str)


class ConsoleFormatter(logging.Formatter):
    """Human-readable console formatter with context support."""

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record for console output with context.

        Args:
            record: Log record to format

        Returns:
            Formatted log string
        """
        # Build context string from extra attributes
        context_parts = []
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
                context_parts.append(f"{key}={value}")

        context_str = f" [{', '.join(context_parts)}]" if context_parts else ""

        # Format base message
        formatted = super().format(record)

        return _scrub_pii(f"{formatted}{context_str}")


class ContextLogger:
    """Logger wrapper that binds context to all log calls."""

    def __init__(self, logger: logging.Logger, **context: Any):
        """
        Initialize context logger.

        Args:
            logger: Base logger instance
            **context: Context fields to bind to all log calls
        """
        self.logger = logger
        self.context = context
        self._shared: Mapping[str, Any] = _EMPTY_FIELDS

    def _log(self, level: int, msg: str, exc_info: bool = False, **extra: Any) -> None:
        """
        Internal log method that merges context with extra fields.

        Args:
            level: Log level
            msg: Log message
            exc_info: Include exception info
            **extra: Additional fields to log
        """
        merged_extra = {**_log_context.get(), **self._shared, **self.context, **extra}
        self.logger.log(level, msg, extra=merged_extra, exc_info=exc_info)

    def debug(self, msg: str, **extra: Any) -> None:
        """
        Log debug message with context.

        Args:
            msg: Log message
            **extra: Additional fields
        """
        self._log(logging.DEBUG, msg, **extra)

    def info(self, msg: str, **extra: Any) -> None:
        """
        Log info message with context.

        Args:
            msg: Log message
            **extra: Additional fields
        """
        self._log(logging.INFO, msg, **extra)

    def warning(self, msg: str, **extra: Any) -> None:
        """
        Log warning message with context.

        Args:
            msg: Log message
            **extra: Additional fields
        """
        self._log(logging.WARNING, msg, **extra)

    def error(self, msg: str, exc_info: bool = False, **extra: Any) -> None:
        """
        Log error message with context.

        Args:
            msg: Log message
            exc_info: Include exception traceback
            **extra: Additional fields
        """
        self._log(logging.ERROR, msg, exc_info=exc_info, **extra)

    def critical(self, msg: str, exc_info: bool = False, **extra: Any) -> None:
        """
        Log critical message with context.

        Args:
            msg: Log message
            exc_info: Include exception traceback
            **extra: Additional fields
        """
        self._log(logging.CRITICAL, msg, exc_info=exc_info, **extra)

    def bind(self, **context: Any) -> "ContextLogger":
        """
        Create new logger with additional context.

        Args:
            **context: Additional context fields to bind

        Returns:
            New ContextLogger with merged context
        """
        bound = ContextLogger(self.logger, **{**self.context, **context})
        bound._shared = self._shared
        return bound

    def isEnabledFor(self, level: int) -> bool:  # noqa: N802 - matches logging.Logger API
        """
        Check if logger is enabled for the given level.

        Note: Method name uses camelCase to match the standard library's logging.Logger API
        for drop-in compatibility with code expecting a Logger interface.

        Args:
            level: Logging level to check

        Returns:
            True if logger is enabled for the level
        """
        return self.logger.isEnabledFor(level)


def setup_logging(log_level: str = "INFO", log_format: str = "json") -> logging.Logger:
    """
    Configure structured logging for TAC framework.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_format: Log format - 'json' for structured logs, 'console' for human-readable

    Returns:
        Configured logger instance
    """
    # Get the root logger for TAC
    logger = logging.getLogger("tac")

    # Clear any existing handlers to avoid duplicates
    logger.handlers.clear()

    # Set log level
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Create handler and formatter based on format preference
    handler = logging.StreamHandler(sys.stdout)

    formatter: logging.Formatter
    if log_format == "json":
        formatter = JSONFormatter(datefmt="%Y-%m-%dT%H:%M:%S")
    else:
        formatter = ConsoleFormatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # Prevent propagation to root logger to avoid duplicate messages
    logger.propagate = False

    return logger


def _configure_tac_logger_once(log_level: str | None = None) -> None:
    """Configure the process-wide `tac` logger, unless it already has a handler.

    Only the first configuration sets the level and handler, so a second TAC
    (one per tenant in a multi-tenant server) doesn't reset them or remove
    handlers the app installed.

    Args:
        log_level: Level to set; `TWILIO_LOG_LEVEL` (default `INFO`) when omitted.
    """
    if logging.getLogger("tac").handlers:
        return
    setup_logging(
        log_level=log_level or os.environ.get("TWILIO_LOG_LEVEL", "INFO"), log_format="console"
    )


@contextmanager
def _without_log_context() -> Iterator[None]:
    """Log records inside the block without the request or build context."""
    token = _log_context.set(_EMPTY_FIELDS)
    try:
        yield
    finally:
        _log_context.reset(token)


def get_logger(name: str, **context: Any) -> ContextLogger:
    """
    Get a context-aware logger instance for a specific module.

    Args:
        name: Logger name (typically __name__ from the calling module)
        **context: Initial context to bind (e.g., conversation_id, channel)

    Returns:
        ContextLogger instance with bound context
    """
    # Create child logger under the tac namespace
    base_logger = logging.getLogger(f"tac.{name}")
    if _SCRUB_PII_FILTER not in base_logger.filters:
        base_logger.addFilter(_SCRUB_PII_FILTER)
    return ContextLogger(base_logger, **context)
