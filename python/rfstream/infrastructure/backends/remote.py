"""Backend talking to ``rfstreamd`` (or ``rfstream-fakeserver``) over the network.

This is the RTL-SDR path: the appliance owns the dongle, the control plane is a
line-oriented JSON protocol over TCP and the samples arrive as CU8 datagrams.
Nothing above this module knows the difference between it and the local
backends.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ...control import RFControlClient, RFControlError
from ...core import StreamBlock
from ...domain.defaults import (
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_TIMEOUT,
)
from ...domain.errors import RFClientError, RFClientStateError
from ...types import GainSetting, Hertz, SampleCount, SampleRate, Seconds
from .udp import UDPStream


@dataclass(slots=True)
class RemoteBackend:
    """Backend for a daemon on another host."""

    host: str
    control_port: int = DEFAULT_CONTROL_PORT
    data_port: int = DEFAULT_DATA_PORT
    timeout: Seconds = DEFAULT_TIMEOUT
    bind_host: str = "0.0.0.0"
    stream_timeout: Seconds | None = None
    source: str = "udp"
    control: RFControlClient = field(init=False)
    stream: UDPStream | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Create the control client."""
        self.control = RFControlClient(self.host, self.control_port, self.timeout)

    def configure(
        self,
        *,
        center_frequency: Hertz | None,
        sample_rate: SampleRate | None,
        gain: GainSetting | None,
        extra: Mapping[str, Any],
    ) -> None:
        """Push a ``set`` request to the daemon."""
        params: dict[str, Any] = dict(extra)
        if center_frequency is not None:
            params["center_frequency"] = int(center_frequency)
        if sample_rate is not None:
            params["sample_rate"] = int(sample_rate)
        if gain is not None:
            params["gain"] = gain
        if not params:
            raise RFClientError("configure() needs at least one setting")
        self.control.request("set", **params)

    def start(self) -> None:
        """Bind the data socket before asking the daemon to stream."""
        if self.stream is None:
            self.stream = UDPStream(self.bind_host, self.data_port, timeout=self.stream_timeout)
        self.stream.start()
        try:
            self.control.start()
        except RFControlError:
            self.stream.stop()
            self.stream = None
            raise

    def stop(self) -> None:
        """Stop the daemon, then release the data socket."""
        try:
            if self.stream is not None:
                self.control.stop()
        finally:
            if self.stream is not None:
                self.stream.stop()
                self.stream = None

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read from the UDP data plane."""
        if self.stream is None:
            raise RFClientStateError("the remote backend is not streaming")
        return self.stream.read(nsamples)

    def fields(self) -> Mapping[str, Any]:
        """Query the daemon control plane."""
        return self.control.status()

    def close(self) -> None:
        """Best-effort stop followed by socket release."""
        try:
            self.stop()
        except (RFClientError, OSError):
            if self.stream is not None:  # pragma: no cover - defensive cleanup
                self.stream.stop()
                self.stream = None


__all__ = ["RemoteBackend"]
