"""Default values shared by the client and the backends.

They live in the domain, not in :mod:`rfstream.client`, so an adapter can use
them without importing the use case that drives it.
"""

from __future__ import annotations

from typing import Final

from ..types import GainSetting, Hertz, SampleRate, Seconds

DEFAULT_CONTROL_PORT: Final[int] = 50_001
"""Default TCP port of the daemon control plane."""

DEFAULT_DATA_PORT: Final[int] = 50_000
"""Default UDP port carrying the CU8 data plane."""

DEFAULT_SAMPLE_RATE: Final[SampleRate] = 2.4e6
"""Default complex sample rate in samples per second."""

DEFAULT_CENTER_FREQUENCY: Final[Hertz] = 1_420_000_000.0
"""Default tuner centre frequency in hertz (HI band, 1420 MHz)."""

DEFAULT_FAKE_SIGNAL_FREQUENCY: Final[Hertz] = 1_420_405_750.0
"""Default fake line frequency in hertz (redshifted HI)."""

DEFAULT_TIMEOUT: Final[Seconds] = 2.0
"""Default control-plane timeout in seconds."""

DEFAULT_GAIN: Final[GainSetting] = "auto"
"""Default gain request."""
