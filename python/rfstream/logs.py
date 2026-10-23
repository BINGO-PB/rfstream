"""Structured logging for rfstream.

Two formats share one switch:

* ``text`` — ``2026-10-23 15:04:00 INFO rfstream.client configured ...``;
* ``json`` — one object per line, ready for ``journald`` or a log pipeline::

    {"ts": "2026-10-23T15:04:00.123Z", "level": "INFO", "logger": "rfstream.client",
     "message": "configured", "center_frequency": 1420405751.0}

Extra keyword arguments to a log call become top-level JSON fields, so a value
is never lost inside a formatted string::

    logger.info("observation started", extra={"observation_id": "hi_001"})

:func:`configure_logging` is idempotent: calling it twice replaces the handlers
it installed itself and leaves anything the application set up alone (unless
``force`` is given).  Nothing in the library calls it on import — a library that
reconfigures global logging is a nuisance — so scripts, notebooks and the daemon
each call it once at start-up.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, TextIO

JSON_FORMAT: Final[str] = "json"
"""Name of the structured format."""

TEXT_FORMAT: Final[str] = "text"
"""Name of the human readable format."""

TEXT_TEMPLATE: Final[str] = "%(asctime)s %(levelname)-8s %(name)s %(message)s"
"""``logging.Formatter`` template used by the text format."""

_ATTRIBUTE: Final[str] = "_rfstream_handler"
"""Marker that identifies the handlers installed by this module."""

_RESERVED: Final[frozenset[str]] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName"}
"""LogRecord attributes that are not treated as structured fields."""


class JsonFormatter(logging.Formatter):
    """Format records as one JSON object per line.

    Attributes:
        static: Fields added to every record, such as ``service`` or ``host``.
    """

    def __init__(self, static: dict[str, Any] | None = None) -> None:
        """Initialise the formatter.

        Args:
            static: Fields merged into every output object.
        """
        super().__init__()
        self.static: dict[str, Any] = dict(static or {})

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as JSON.

        Args:
            record: Log record to render.

        Returns:
            A single-line JSON document, ASCII-escaped so it cannot break a log
            line.
        """
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(self.static)
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = value if _is_jsonable(value) else repr(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True, default=repr)


def _is_jsonable(value: Any) -> bool:
    """Return whether ``value`` survives ``json.dumps`` unchanged."""
    return isinstance(value, (str, int, float, bool, type(None), list, dict))


def _clear_own_handlers(logger: logging.Logger) -> None:
    """Remove the handlers installed by a previous call to this module."""
    for handler in list(logger.handlers):
        if getattr(handler, _ATTRIBUTE, False):
            logger.removeHandler(handler)
            handler.close()


def _build_handler(
    fmt: str,
    stream: TextIO | None,
    path: Path | None,
    *,
    static: dict[str, Any] | None,
) -> logging.Handler:
    """Create the handler described by ``fmt`` and the destination."""
    handler: logging.Handler
    if path is None:
        handler = logging.StreamHandler(stream or sys.stderr)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    if fmt == JSON_FORMAT:
        handler.setFormatter(JsonFormatter(static))
    else:
        handler.setFormatter(logging.Formatter(TEXT_TEMPLATE))
    setattr(handler, _ATTRIBUTE, True)
    return handler


def configure_logging(
    level: str = "INFO",
    *,
    fmt: str = TEXT_FORMAT,
    stream: TextIO | None = None,
    log_dir: str | Path | None = None,
    filename: str = "rfstream.log",
    static: dict[str, Any] | None = None,
    force: bool = False,
) -> logging.Logger:
    """Install the rfstream handlers on the root logger.

    Args:
        level: Level name, ``"INFO"`` by default.
        fmt: ``"text"`` or ``"json"``.
        stream: Stream destination; ``stderr`` by default.  Ignored when
            ``log_dir`` is given.
        log_dir: When set, log to ``<log_dir>/<filename>`` *as well as* to the
            stream, so an interactive session keeps its console output.
        filename: Name of the file inside ``log_dir``.
        static: Fields added to every JSON record (``service``, ``host``, ...).
        force: Replace handlers installed by the application too.  Without it,
            only handlers created by this function are replaced.

    Returns:
        The configured root logger.

    Raises:
        ValueError: If ``fmt`` or ``level`` is unknown.

    Example:
        >>> configure_logging("DEBUG", fmt="json")  # doctest: +ELLIPSIS
        <RootLogger root (DEBUG)>
    """
    if fmt not in (TEXT_FORMAT, JSON_FORMAT):
        raise ValueError(f"unknown log format {fmt!r}; use 'text' or 'json'")
    numeric = logging.getLevelName(str(level).upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level {level!r}")

    root = logging.getLogger()
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
    else:
        _clear_own_handlers(root)
    # An explicit ``stream`` is honoured even when the application already
    # configured the root logger; without one, do not duplicate console output.
    if stream is not None or not root.handlers:
        root.addHandler(_build_handler(fmt, stream, None, static=static))
    if log_dir is not None:
        root.addHandler(
            _build_handler(fmt, None, Path(log_dir).expanduser() / filename, static=static)
        )
    root.setLevel(numeric)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return the logger for ``name``.

    Thin wrapper used at module level: ``logger = get_logger(__name__)``.

    Args:
        name: Logger name, normally ``__name__``.

    Returns:
        The logger.
    """
    return logging.getLogger(name)
