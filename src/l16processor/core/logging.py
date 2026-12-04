"""Structured logging configuration for L16 Processor.

Usage:
    from l16processor.core.logging import get_logger

    logger = get_logger(__name__)
    logger.info("Processing started", lri_file="photo.lri", sensors=16)
    logger.error("Failed to parse", error=str(e), offset=1234)
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Try to use structlog for better structured logging, fall back to stdlib
try:
    import structlog  # noqa: F401 - Used conditionally in _setup_structlog
    HAVE_STRUCTLOG = True
except ImportError:
    HAVE_STRUCTLOG = False


class StructuredFormatter(logging.Formatter):
    """JSON-like structured formatter for stdlib logging."""

    def format(self, record: logging.LogRecord) -> str:
        # Base fields
        timestamp = datetime.now(timezone.utc).isoformat()
        log_entry = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add extra fields (passed via logger.info("msg", extra={...}))
        for key, value in record.__dict__.items():
            if key not in (
                "name", "msg", "args", "created", "filename", "funcName",
                "levelname", "levelno", "lineno", "module", "msecs",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "exc_info", "exc_text", "thread", "threadName",
                "taskName", "message",
            ):
                log_entry[key] = value

        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Format as key=value pairs for readability
        parts = [f"{k}={_format_value(v)}" for k, v in log_entry.items()]
        return " ".join(parts)


def _format_value(value: Any) -> str:
    """Format a value for log output."""
    if isinstance(value, str):
        if " " in value or "=" in value:
            return f'"{value}"'
        return value
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def setup_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
    json_format: bool = False,
) -> None:
    """Configure logging for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to write logs to
        json_format: Use JSON format instead of human-readable
    """
    if HAVE_STRUCTLOG:
        _setup_structlog(level, log_file, json_format)
    else:
        _setup_stdlib_logging(level, log_file, json_format)


def _setup_stdlib_logging(
    level: str,
    log_file: Path | str | None,  # noqa: ARG001 - Reserved for future file logging
    json_format: bool,  # noqa: ARG001 - Reserved for future JSON output support
) -> None:
    """Configure stdlib logging."""
    handlers: list[logging.Handler] = []

    # Console handler
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(StructuredFormatter())
    handlers.append(console_handler)

    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(StructuredFormatter())
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        handlers=handlers,
        force=True,
    )


def _setup_structlog(
    level: str,
    log_file: Path | str | None,  # noqa: ARG001 - Reserved for future file logging
    json_format: bool,
) -> None:
    """Configure structlog for better structured logging."""
    import structlog

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


class StructuredLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that supports structured logging with kwargs.

    Allows: logger.info("message", key1=value1, key2=value2)
    which gets converted to: logger.info("message", extra={"key1": value1, ...})
    """

    def process(
        self, msg: str, kwargs: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Process the logging message and keyword arguments."""
        # Extract extra from kwargs if present, otherwise use empty dict
        extra = kwargs.pop("extra", {})
        # All remaining kwargs become extra fields
        extra.update(kwargs)
        kwargs = {"extra": extra} if extra else {}
        return msg, kwargs

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log debug message with structured fields."""
        self.log(logging.DEBUG, msg, *args, **kwargs)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log info message with structured fields."""
        self.log(logging.INFO, msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log warning message with structured fields."""
        self.log(logging.WARNING, msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log error message with structured fields."""
        self.log(logging.ERROR, msg, *args, **kwargs)

    def critical(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log critical message with structured fields."""
        self.log(logging.CRITICAL, msg, *args, **kwargs)

    def exception(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log exception with structured fields."""
        kwargs["exc_info"] = kwargs.get("exc_info", True)
        self.log(logging.ERROR, msg, *args, **kwargs)

    def log(self, level: int, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log message at specified level with structured fields."""
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            self.logger._log(level, msg, args, **kwargs)


def get_logger(name: str) -> StructuredLoggerAdapter | Any:
    """Get a logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Logger instance (structlog if available, else stdlib with adapter)
    """
    if HAVE_STRUCTLOG:
        import structlog
        return structlog.get_logger(name)
    # Wrap stdlib logger to support structured kwargs
    return StructuredLoggerAdapter(logging.getLogger(name), {})


# Convenience loggers for common modules
def get_lri_logger() -> logging.Logger | Any:
    """Get logger for LRI parsing operations."""
    return get_logger("l16processor.lri")


def get_depth_logger() -> logging.Logger | Any:
    """Get logger for depth estimation operations."""
    return get_logger("l16processor.depth")


def get_fusion_logger() -> logging.Logger | Any:
    """Get logger for fusion operations."""
    return get_logger("l16processor.fusion")


def get_gpu_logger() -> logging.Logger | Any:
    """Get logger for GPU operations."""
    return get_logger("l16processor.gpu")
