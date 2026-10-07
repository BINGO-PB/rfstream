"""Tests for the RFStream v1 wire protocol."""

from __future__ import annotations

import pytest

from rfstream.protocol import (
    FORMAT_CU8,
    HEADER_SIZE,
    MAGIC,
    VERSION,
    PacketHeader,
)


def test_header_round_trip() -> None:
    header = PacketHeader(
        sequence=123,
        sample_index=456,
        center_frequency=1_420_000_000,
        sample_rate=2_400_000,
        nsamples=700,
    )
    raw = header.pack()
    assert len(raw) == HEADER_SIZE == 40
    assert raw[:4] == MAGIC
    assert PacketHeader.unpack(raw) == header


def test_header_fields_are_big_endian() -> None:
    header = PacketHeader(
        sequence=1,
        sample_index=2,
        center_frequency=3,
        sample_rate=4,
        nsamples=5,
    )
    raw = header.pack()
    assert raw[8:16] == (1).to_bytes(8, "big")
    assert raw[16:24] == (2).to_bytes(8, "big")


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"\x00" * 8, "short RFStream header"),
        (b"XXXX" + b"\x00" * 36, "invalid RFStream magic"),
    ],
)
def test_header_rejects_invalid_buffers(payload: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PacketHeader.unpack(payload)


def test_header_rejects_unsupported_version() -> None:
    raw = bytearray(PacketHeader(0, 0, 1_420_000_000, 2_400_000, 1).pack())
    raw[4:6] = (VERSION + 1).to_bytes(2, "big")
    with pytest.raises(ValueError, match="unsupported RFStream protocol version"):
        PacketHeader.unpack(bytes(raw))


def test_header_rejects_unsupported_format() -> None:
    raw = bytearray(PacketHeader(0, 0, 1_420_000_000, 2_400_000, 1).pack())
    raw[38] = FORMAT_CU8 + 1  # magic(4) version(2) flags(2) seq(8) idx(8) fc(8) fs(4) ns(2)
    with pytest.raises(ValueError, match="unsupported sample format"):
        PacketHeader.unpack(bytes(raw))
