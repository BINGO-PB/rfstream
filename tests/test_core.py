"""Tests for the core acquisition contracts."""

from __future__ import annotations

import numpy as np
import pytest

from rfstream.core import CU8, StreamBlock
from rfstream.fake import FakeStream


def make_block(nsamples: int = 8, **overrides: object) -> StreamBlock:
    """Build a valid block, allowing field overrides."""
    fields: dict[str, object] = {
        "samples": np.zeros((nsamples, 2), dtype=np.uint8),
        "sample_index": 0,
        "sample_rate": 2.4e6,
        "center_frequency": 1.42e9,
    }
    fields.update(overrides)
    return StreamBlock(**fields)  # type: ignore[arg-type]


def test_block_geometry_and_time() -> None:
    block = make_block(nsamples=2400, sample_index=2400)
    assert block.nsamples == 2400
    assert block.nbytes == 4800
    assert block.duration == pytest.approx(1e-3)
    assert block.time_offset == pytest.approx(1e-3)
    assert block.last_sample_index == 4799
    assert block.sample_format == CU8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("samples", np.zeros(4, dtype=np.uint8)),
        ("samples", np.zeros((4, 3), dtype=np.uint8)),
        ("samples", np.zeros((4, 2), dtype=np.float32)),
        ("sample_index", -1),
        ("sample_rate", 0.0),
        ("lost_packets", -2),
    ],
)
def test_block_validation_rejects_invalid_fields(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"{field} must"):
        make_block(**{field: value})


def test_fake_stream_iter_blocks_stops_on_stop() -> None:
    stream = FakeStream(seed=3)
    stream.start()
    blocks = [stream.read(1024) for _ in range(3)]
    stream.stop()
    assert [block.sample_index for block in blocks] == [0, 1024, 2048]
    assert all(block.samples.dtype == np.uint8 for block in blocks)
    with pytest.raises(RuntimeError):
        stream.read(16)


def test_stream_context_manager_stops_stream() -> None:
    stream = FakeStream(seed=5)
    with stream:
        block = stream.read(256)
    assert block.nsamples == 256
    assert stream.running is False
