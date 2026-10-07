"""Control plane client: newline-delimited JSON over TCP.

One request per connection, request then response then close.  This keeps the
daemon stateless with respect to control clients and lets the protocol be
inspected with ``netcat``.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping
from typing import Any, Final

from .types import GainSetting, Hertz, SampleRate, Seconds

DEFAULT_CONTROL_PORT: Final[int] = 50_001
"""Default TCP port of the control plane."""

DEFAULT_TIMEOUT: Final[Seconds] = 2.0
"""Default socket timeout in seconds."""


class RFControlError(RuntimeError):
    """Raised when the control plane returns an error or is unreachable."""


class RFControlClient:
    """Minimal synchronous client for the daemon control plane.

    Args:
        host: Daemon host name or address.
        port: TCP port of the control plane.
        timeout: Connect and read timeout in seconds.

    Example:
        >>> control = RFControlClient("127.0.0.1")
        >>> control.set_center_freq(1_420_405_751)
        >>> control.start()
    """

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_CONTROL_PORT,
        timeout: Seconds = DEFAULT_TIMEOUT,
    ) -> None:
        """Initialise the control client."""
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)

    def request(self, cmd: str, **params: Any) -> Mapping[str, Any]:
        """Send one command and return the decoded response.

        Args:
            cmd: Command name (``status``, ``start``, ``stop`` or ``set``).
            **params: Additional command parameters.

        Returns:
            The decoded response mapping, always containing ``ok: true``.

        Raises:
            RFControlError: If the connection fails or the daemon reports an
                error.
        """
        payload = json.dumps({"cmd": cmd, **params}, separators=(",", ":")).encode()
        try:
            with socket.create_connection((self.host, self.port), self.timeout) as sock:
                sock.sendall(payload + b"\n")
                line = sock.makefile("rb").readline()
        except OSError as exc:
            raise RFControlError(f"control request {cmd!r} failed: {exc}") from exc
        if not line:
            raise RFControlError(f"empty control response for {cmd!r}")
        response = json.loads(line)
        if not response.get("ok", False):
            raise RFControlError(str(response.get("error", "control error")))
        return response

    def status(self) -> Mapping[str, Any]:
        """Return the daemon status."""
        return self.request("status")

    def start(self) -> Mapping[str, Any]:
        """Ask the daemon to start streaming."""
        return self.request("start")

    def stop(self) -> Mapping[str, Any]:
        """Ask the daemon to stop streaming."""
        return self.request("stop")

    def set_center_freq(self, value: Hertz) -> Mapping[str, Any]:
        """Set the tuner centre frequency in hertz."""
        return self.request("set", center_frequency=int(value))

    def set_sample_rate(self, value: SampleRate) -> Mapping[str, Any]:
        """Set the complex sample rate in samples per second."""
        return self.request("set", sample_rate=int(value))

    def set_gain(self, value: GainSetting) -> Mapping[str, Any]:
        """Set the tuner gain in dB, or ``"auto"``."""
        return self.request("set", gain=value)
