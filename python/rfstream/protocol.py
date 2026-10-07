"""Wire protocol v1: the fixed 40-byte UDP header.

All integer fields are network byte order (big endian).  The payload is native
RTL-SDR CU8: ``I0, Q0, I1, Q1, ...``.  Any change to this layout requires a
version bump, and the version is validated on both ends.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Final

from .types import Hertz, PacketSequence, ProtocolVersion, SampleCount, SampleRate

MAGIC: Final[bytes] = b"RFST"
"""Four byte magic prefixing every datagram."""

VERSION: Final[ProtocolVersion] = 1
"""Version of the wire protocol implemented here."""

FORMAT_CU8: Final[int] = 1
"""Format identifier for native RTL-SDR CU8 samples."""

HEADER: Final[struct.Struct] = struct.Struct("!4sHHQQQIHBB")
"""Binary layout of the header: magic, version, flags, sequence, sample index,
centre frequency, sample rate, sample count, format, reserved."""

HEADER_SIZE: Final[int] = HEADER.size
"""Size of the header in bytes."""

DEFAULT_PAYLOAD_BYTES: Final[int] = 1400
"""Default payload size, chosen to fit inside a single Ethernet frame."""

DEFAULT_SAMPLES_PER_PACKET: Final[SampleCount] = DEFAULT_PAYLOAD_BYTES // 2
"""Default number of complex samples per datagram."""


@dataclass(frozen=True, slots=True)
class PacketHeader:
    """Header of a single UDP datagram.

    Attributes:
        sequence: Monotonic packet counter starting at zero.
        sample_index: Index of the first complex sample in the payload.
        center_frequency: Tuner centre frequency in hertz.
        sample_rate: Complex sample rate in samples per second.
        nsamples: Number of complex samples carried by the payload.
        sample_format: Format identifier, ``FORMAT_CU8`` for CU8.
        flags: Reserved bits; must be zero in version 1.
    """

    sequence: PacketSequence
    sample_index: SampleCount
    center_frequency: Hertz
    sample_rate: SampleRate
    nsamples: SampleCount
    sample_format: int = FORMAT_CU8
    flags: int = 0

    def pack(self) -> bytes:
        """Serialise the header.

        Returns:
            The 40-byte big-endian representation.
        """
        return HEADER.pack(
            MAGIC,
            VERSION,
            self.flags,
            self.sequence,
            self.sample_index,
            int(self.center_frequency),
            int(self.sample_rate),
            self.nsamples,
            self.sample_format,
            0,
        )

    @classmethod
    def unpack(cls, data: bytes) -> PacketHeader:
        """Parse and validate a header.

        Args:
            data: Buffer starting with a header.

        Returns:
            The parsed header.

        Raises:
            ValueError: If the buffer is short, the magic is wrong, or the
                version or sample format is unsupported.
        """
        if len(data) < HEADER_SIZE:
            raise ValueError(f"short RFStream header: got {len(data)} bytes, need {HEADER_SIZE}")
        magic, version, flags, sequence, index, frequency, rate, nsamples, fmt, _ = (
            HEADER.unpack_from(data)
        )
        if magic != MAGIC:
            raise ValueError(f"invalid RFStream magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"unsupported RFStream protocol version {version}")
        if fmt != FORMAT_CU8:
            raise ValueError(f"unsupported sample format {fmt}")
        return cls(
            sequence=sequence,
            sample_index=index,
            center_frequency=float(frequency),
            sample_rate=float(rate),
            nsamples=nsamples,
            sample_format=fmt,
            flags=flags,
        )
