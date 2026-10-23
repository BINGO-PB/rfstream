"""UDP source: reassemble CU8 datagrams carrying the RFStream v1 header."""

from __future__ import annotations

import socket
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ...core import CU8, RFStream, StreamBlock
from ...protocol import HEADER_SIZE, PacketHeader
from ...types import Hertz, SampleCount, SampleRate, Seconds

DEFAULT_DATA_PORT: Final[int] = 50_000
"""Default UDP port carrying the data plane."""

DEFAULT_RCVBUF: Final[int] = 4 * 1024 * 1024
"""Default receive buffer size at the OS level."""

MAX_DATAGRAM_BYTES: Final[int] = 65_536
"""Largest datagram accepted, bounding the receive buffer."""


class UDPStream(RFStream):
    """Receive stream reassembling packets into contiguous blocks.

    Args:
        host: Local interface to bind.
        port: Local UDP port to bind.
        timeout: Optional socket timeout in seconds.
        rcvbuf: Requested OS receive buffer size in bytes.

    Notes:
        Lost packets are reported, never hidden: no retransmission and no
        interpolation is attempted at this layer.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_DATA_PORT,
        timeout: Seconds | None = None,
        rcvbuf: int = DEFAULT_RCVBUF,
    ) -> None:
        """Initialise the receive stream; sockets are opened in ``start()``."""
        self.host = host
        self.port = int(port)
        self.timeout = None if timeout is None else float(timeout)
        self.rcvbuf = int(rcvbuf)
        self.sock: socket.socket | None = None
        self.expected_sequence: int | None = None
        self.sample_rate: SampleRate = 0.0
        self.center_frequency: Hertz = 0.0

    def start(self) -> None:
        """Bind the UDP socket and reset packet-loss tracking."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf)
        sock.settimeout(self.timeout)
        sock.bind((self.host, self.port))
        self.sock = sock
        self.expected_sequence = None

    def stop(self) -> None:
        """Close the UDP socket; idempotent."""
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def _next_packet(self) -> tuple[PacketHeader, NDArray[np.uint8], int, object]:
        """Receive and validate one datagram.

        Returns:
            Tuple of header, samples, packets detected lost and peer address.

        Raises:
            RuntimeError: If the stream was not started.
            ValueError: If the payload size does not match the header.
        """
        if self.sock is None:
            raise RuntimeError("stream is not active")
        data, peer = self.sock.recvfrom(MAX_DATAGRAM_BYTES)
        header = PacketHeader.unpack(data)
        payload = data[HEADER_SIZE:]
        expected_bytes = header.nsamples * 2
        if len(payload) != expected_bytes:
            raise ValueError(
                f"payload size mismatch: got {len(payload)} bytes, expected {expected_bytes}"
            )
        lost = 0
        if self.expected_sequence is not None and header.sequence > self.expected_sequence:
            lost = header.sequence - self.expected_sequence
        self.expected_sequence = header.sequence + 1
        samples: NDArray[np.uint8] = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 2).copy()
        return header, samples, lost, peer

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read at least ``nsamples`` complex samples.

        Args:
            nsamples: Nominal number of complex samples to return.

        Returns:
            A block assembled from whole datagrams, so it can contain slightly
            more samples than requested.

        Raises:
            RuntimeError: If the stream was not started.
            ValueError: If ``nsamples`` is not positive.
        """
        target = int(nsamples)
        if target <= 0:
            raise ValueError(f"nsamples must be positive, got {nsamples}")

        chunks: list[NDArray[np.uint8]] = []
        first: PacketHeader | None = None
        lost_total = 0
        peer: object = None
        count = 0
        while count < target or first is None:
            header, samples, lost, peer = self._next_packet()
            if first is None:
                first = header
            chunks.append(samples)
            count += int(samples.shape[0])
            lost_total += lost

        samples = np.concatenate(chunks, axis=0)
        self.sample_rate = first.sample_rate
        self.center_frequency = first.center_frequency
        return StreamBlock(
            samples=samples,
            sample_index=first.sample_index,
            sample_rate=first.sample_rate,
            center_frequency=first.center_frequency,
            sequence=first.sequence,
            lost_packets=lost_total,
            metadata={"source": "udp", "format": CU8, "peer": peer},
        )
