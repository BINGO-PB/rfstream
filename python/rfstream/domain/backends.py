"""The backend contract: what every acquisition implementation must provide.

``RFClient`` describes a lifecycle — disconnected, configured, streaming — and
then asks a backend to carry it out.  A backend is anything that can apply
settings, start and stop a stream, hand over sample blocks and describe itself.
The fake source, the daemon over UDP and a USRP driven by ``pyuhd`` all satisfy
this protocol, which is why ``RFClient`` code does not branch on the device.

Implementations live in :mod:`rfstream.infrastructure.backends`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ..core import StreamBlock
from ..types import GainSetting, Hertz, SampleCount, SampleRate


@runtime_checkable
class Backend(Protocol):
    """A device the client can stream from.

    Attributes:
        source: Short identifier of the transport (``fake``, ``udp``, ``uhd``).
    """

    source: str

    def configure(
        self,
        *,
        center_frequency: Hertz | None,
        sample_rate: SampleRate | None,
        gain: GainSetting | None,
        extra: Mapping[str, Any],
    ) -> None:
        """Apply a configuration request.

        Args:
            center_frequency: Tuner centre frequency in hertz.
            sample_rate: Complex sample rate in samples per second.
            gain: Gain in dB or ``"auto"``.
            extra: Backend specific settings, forwarded verbatim.
        """
        ...

    def start(self) -> None:
        """Start streaming."""
        ...

    def stop(self) -> None:
        """Stop streaming; idempotent."""
        ...

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read one block of samples."""
        ...

    def fields(self) -> Mapping[str, Any]:
        """Return the device status as a mapping."""
        ...

    def close(self) -> None:
        """Release the device or the sockets."""
        ...
