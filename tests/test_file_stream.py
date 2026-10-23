"""Tests for the legacy file replay source and the URI device factory.

``FileStream`` and ``RFDevice`` predate ``RFClient`` but are still exported and
used by ``examples/read_fake.py``-style scripts, so the replay contract (block
index, EOF, partial samples, sidecar discovery) is pinned here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rfstream import FileStream, RFDevice
from rfstream.fake import FakeStream
from rfstream.observation import ObservationMetadata, utc_now
from rfstream.udp import UDPStream

SAMPLE_RATE = 240_000.0
CENTER_FREQUENCY = 1_420_405_751.0


def make_device(uri: str) -> RFDevice:
    """Construct the deprecated factory, asserting that it warns."""
    with pytest.warns(DeprecationWarning, match="superseded by RFClient"):
        return RFDevice(uri)


def write_capture(directory: Path, *, nsamples: int = 1_000, fmt: str = "CU8") -> Path:
    """Write a CU8 payload plus its JSON sidecar and return the payload path."""
    payload = directory / "capture.cu8"
    payload.write_bytes(np.arange(nsamples * 2, dtype=np.uint8).tobytes())
    metadata = ObservationMetadata(
        source="fake",
        sample_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
        start=utc_now(),
        stop=utc_now(),
        sample_format=fmt,
        sample_count=nsamples,
        data_file=payload.name,
        data_bytes=payload.stat().st_size,
        extra={"observation_id": "capture"},
    )
    (directory / "capture.json").write_text(json.dumps(metadata.as_dict()), encoding="utf-8")
    return payload


def test_the_stream_reports_the_recorded_geometry(tmp_path: Path) -> None:
    payload = write_capture(tmp_path)
    stream = FileStream(payload)

    assert stream.sample_rate == SAMPLE_RATE
    assert stream.center_frequency == CENTER_FREQUENCY


def test_replay_advances_the_sample_index(tmp_path: Path) -> None:
    stream = FileStream(write_capture(tmp_path, nsamples=1_000))
    with stream:
        first = stream.read(400)
        second = stream.read(400)

    assert first.samples.shape == (400, 2)
    assert first.sample_index == 0
    assert second.sample_index == 400
    assert stream.sample_index == 800
    assert first.metadata["source"] == "file"
    assert first.metadata["observation_id"] == "capture"


def test_the_last_block_is_short_and_then_eof(tmp_path: Path) -> None:
    stream = FileStream(write_capture(tmp_path, nsamples=1_000))
    with stream:
        stream.read(900)
        tail = stream.read(900)
        assert tail.samples.shape == (100, 2)
        with pytest.raises(EOFError):
            stream.read(16)


def test_a_trailing_half_sample_is_dropped(tmp_path: Path) -> None:
    payload = write_capture(tmp_path, nsamples=10)
    payload.write_bytes(payload.read_bytes() + b"\x01")  # one stray byte
    stream = FileStream(payload)

    with stream:
        block = stream.read(100)

    assert block.samples.shape == (10, 2)


def test_the_sidecar_or_the_bare_stem_can_be_given(tmp_path: Path) -> None:
    payload = write_capture(tmp_path)
    for given in (payload.with_suffix(".json"), payload.with_suffix("")):
        assert FileStream(given).path == payload


def test_reading_before_start_is_an_error(tmp_path: Path) -> None:
    stream = FileStream(write_capture(tmp_path))
    with pytest.raises(RuntimeError, match="not active"):
        stream.read(16)


def test_stop_is_idempotent(tmp_path: Path) -> None:
    stream = FileStream(write_capture(tmp_path))
    stream.start()
    stream.stop()
    stream.stop()
    assert stream._handle is None


def test_a_non_cu8_recording_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CU8 only"):
        FileStream(write_capture(tmp_path, fmt="CS16"))


def test_a_missing_payload_is_reported(tmp_path: Path) -> None:
    payload = write_capture(tmp_path)
    payload.unlink()
    with pytest.raises(FileNotFoundError):
        FileStream(payload)


def test_the_device_factory_builds_a_fake_stream() -> None:
    device = make_device("fake://")
    device.set_sample_rate(1.2e6)
    device.set_center_freq(CENTER_FREQUENCY)
    stream = device.setup_stream()

    assert isinstance(stream, FakeStream)
    assert stream.sample_rate == 1.2e6
    assert stream.center_frequency == CENTER_FREQUENCY


def test_the_device_factory_builds_a_udp_stream() -> None:
    stream = make_device("udp://127.0.0.1:50123").setup_stream()
    assert isinstance(stream, UDPStream)
    assert (stream.host, stream.port) == ("127.0.0.1", 50123)


def test_the_device_factory_uses_the_udp_defaults() -> None:
    stream = make_device("udp://").setup_stream()
    assert (stream.host, stream.port) == ("0.0.0.0", 50_000)


def test_the_device_factory_builds_a_file_stream(tmp_path: Path) -> None:
    payload = write_capture(tmp_path)
    stream = make_device(f"file://{payload}").setup_stream()
    assert isinstance(stream, FileStream)
    assert stream.path == payload


def test_the_device_factory_rejects_an_unknown_scheme() -> None:
    with pytest.raises(ValueError, match="unsupported RFDevice URI"):
        make_device("soapy://driver=rtlsdr").setup_stream()


def test_the_device_factory_rejects_a_non_cu8_format() -> None:
    with pytest.raises(ValueError, match="CU8 only"):
        make_device("fake://").setup_stream("CS16")
