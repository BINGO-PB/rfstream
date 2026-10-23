"""Tests for :mod:`rfstream.logs`: text and JSON output, idempotency, file sink."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from rfstream.logs import JsonFormatter, configure_logging, get_logger


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """Put the root logger back after each test: configuring it is global."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(level)


def test_the_json_format_is_one_object_per_line() -> None:
    stream = io.StringIO()
    configure_logging("DEBUG", fmt="json", stream=stream)
    get_logger("rfstream.test").info("configured", extra={"center_frequency": 1.42e9})

    payload = json.loads(stream.getvalue().strip())
    assert payload["level"] == "INFO"
    assert payload["logger"] == "rfstream.test"
    assert payload["message"] == "configured"
    assert payload["center_frequency"] == 1.42e9
    assert payload["ts"].endswith("Z")


def test_the_text_format_is_human_readable() -> None:
    stream = io.StringIO()
    configure_logging("INFO", fmt="text", stream=stream)
    get_logger("rfstream.test").info("streaming started")

    line = stream.getvalue().strip()
    assert "INFO" in line
    assert "rfstream.test" in line
    assert "streaming started" in line


def test_the_level_filters_records() -> None:
    stream = io.StringIO()
    configure_logging("WARNING", stream=stream)
    logger = get_logger("rfstream.test")
    logger.info("quiet")
    logger.warning("loud")

    assert "quiet" not in stream.getvalue()
    assert "loud" in stream.getvalue()


def test_an_unknown_format_or_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown log format"):
        configure_logging(fmt="xml")
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging(level="LOUD")


def test_configuring_twice_replaces_the_previous_handler() -> None:
    first, second = io.StringIO(), io.StringIO()
    configure_logging("INFO", stream=first)
    configure_logging("INFO", stream=second)
    get_logger("rfstream.test").info("once")

    assert first.getvalue() == ""
    assert second.getvalue().count("once") == 1


def test_an_existing_application_handler_is_left_alone() -> None:
    own = io.StringIO()
    root = logging.getLogger()
    handler = logging.StreamHandler(own)
    root.addHandler(handler)
    try:
        before = len(root.handlers)
        configure_logging("INFO")  # no explicit stream: nothing new is added
        logger = get_logger("rfstream.test")
        logger.info("kept")
        assert "kept" in own.getvalue()
        assert len(root.handlers) == before
    finally:
        root.removeHandler(handler)


def test_a_log_directory_adds_a_file_sink(tmp_path: Path) -> None:
    stream = io.StringIO()
    configure_logging("INFO", fmt="json", stream=stream, log_dir=tmp_path, filename="run.log")
    get_logger("rfstream.test").info("to disk")

    written = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert json.loads(written.strip())["message"] == "to disk"
    assert "to disk" in stream.getvalue()


def test_static_fields_are_merged_into_every_record() -> None:
    formatter = JsonFormatter({"service": "rfstreamd"})
    record = logging.LogRecord("rfstream.test", logging.INFO, __file__, 1, "hello", (), None)

    payload = json.loads(formatter.format(record))
    assert payload["service"] == "rfstreamd"
    assert payload["message"] == "hello"


def test_a_non_json_value_is_repr_ed_not_dropped() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord("rfstream.test", logging.INFO, __file__, 1, "x", (), None)
    record.path = Path("/tmp/x.cu8")

    payload = json.loads(formatter.format(record))
    assert payload["path"] == "PosixPath('/tmp/x.cu8')"


def test_an_exception_is_serialised() -> None:
    formatter = JsonFormatter()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            "rfstream.test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    payload = json.loads(formatter.format(record))
    assert "RuntimeError: boom" in payload["exception"]
