"""Legacy URI based device factory.

``RFDevice`` predates :class:`~rfstream.client.RFClient` and is kept for file,
UDP and fake experiments.  New code should prefer ``RFClient``, which adds a
control plane, a state machine and streaming recording.
"""

from __future__ import annotations

import warnings
from typing import Final
from urllib.parse import urlparse

from .core import CU8, RFStream
from .infrastructure.backends.fake import FakeStream
from .infrastructure.backends.file import FileStream
from .infrastructure.backends.udp import UDPStream
from .types import Hertz, SampleRate

DEFAULT_SAMPLE_RATE: Final[SampleRate] = 2.4e6
"""Default sample rate used when the URI does not carry one."""

DEFAULT_CENTER_FREQUENCY: Final[Hertz] = 1_420_000_000.0
"""Default centre frequency used when the URI does not carry one."""


class RFDevice:
    """Construct a stream from a URI.

    Args:
        uri: One of ``fake://``, ``file:///path/to/capture.cu8`` or
            ``udp://0.0.0.0:50000``.

    Example:
        >>> device = RFDevice("fake://")
        >>> device.set_sample_rate(2.4e6)
        >>> stream = device.setup_stream("CU8")
    """

    def __init__(self, uri: str) -> None:
        """Initialise the device descriptor.

        Raises:
            None: The constructor only records the URI.

        Warns:
            DeprecationWarning: always, because :class:`~rfstream.client.RFClient`
                owns backend selection now.
        """
        warnings.warn(
            "RFDevice is superseded by RFClient, which owns backend selection "
            "('fake://', 'uhd://', or a daemon host); it will be removed in a "
            "future release",
            DeprecationWarning,
            stacklevel=2,
        )
        self.uri = uri
        self.parsed = urlparse(uri)
        self.sample_rate: SampleRate = DEFAULT_SAMPLE_RATE
        self.center_frequency: Hertz = DEFAULT_CENTER_FREQUENCY
        self._stream: RFStream | None = None

    def set_sample_rate(self, rate: SampleRate) -> None:
        """Set the complex sample rate in samples per second."""
        self.sample_rate = float(rate)

    def set_center_freq(self, frequency: Hertz) -> None:
        """Set the centre frequency in hertz."""
        self.center_frequency = float(frequency)

    def setup_stream(self, sample_format: str = CU8) -> RFStream:
        """Create the stream described by the URI.

        Args:
            sample_format: Only ``CU8`` is supported.

        Returns:
            The created stream.

        Raises:
            ValueError: If the format or the URI scheme is unsupported.
        """
        if sample_format.upper() != CU8:
            raise ValueError("v1 supports CU8 only")

        scheme = self.parsed.scheme.lower()
        if scheme == "fake":
            self._stream = FakeStream(
                sample_rate=self.sample_rate,
                center_frequency=self.center_frequency,
            )
        elif scheme == "file":
            self._stream = FileStream(self.parsed.path)
        elif scheme == "udp":
            host = self.parsed.hostname or "0.0.0.0"
            port = self.parsed.port or 50_000
            self._stream = UDPStream(host, port)
        else:
            raise ValueError(f"unsupported RFDevice URI: {self.uri}")
        return self._stream
