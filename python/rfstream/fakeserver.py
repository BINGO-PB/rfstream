"""Loopback fake daemon: control plane plus paced UDP data plane.

It mirrors ``rfstreamd`` closely enough to develop and test the whole stack
without hardware: newline-delimited JSON control on TCP, RFStream v1 CU8
datagrams on UDP, ``start``/``stop``/``set`` semantics identical to the daemon.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import threading
import time
from collections.abc import Mapping
from typing import Any, Final

from ._version import __version__
from .control import DEFAULT_CONTROL_PORT
from .core import CU8
from .infrastructure.backends.fake import (
    DEFAULT_CENTER_FREQUENCY,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SIGNAL_FREQUENCY,
    DEFAULT_SIGNAL_FWHM,
    FakeStream,
)
from .protocol import DEFAULT_SAMPLES_PER_PACKET, VERSION, PacketHeader
from .types import GainSetting, Hertz, SampleCount, SampleRate, Seconds

DEFAULT_DATA_PORT: Final[int] = 50_000
"""Default UDP port carrying the data plane."""

DEFAULT_GAIN: Final[GainSetting] = "auto"
"""Default gain reported by the fake daemon."""

ACCEPT_TIMEOUT: Final[Seconds] = 0.2
"""Accept/loop timeout, bounding how fast the server reacts to shutdown."""

PACKET_PACING_SLACK: Final[Seconds] = 0.1
"""Maximum allowed pacing lag before the schedule is reset."""


def reserve_udp_port(host: str = "127.0.0.1") -> int:
    """Return a currently free UDP port.

    Args:
        host: Interface used for the probe.

    Returns:
        A port number that was free at probe time.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


class FakeServer:
    """In-process stand-in for ``rfstreamd``.

    Args:
        control_host: Interface for the control plane.
        control_port: TCP port; ``0`` selects a free port.
        data_host: Destination host of the data plane.
        data_port: Destination UDP port of the data plane.
        sample_rate: Initial complex sample rate.
        center_frequency: Initial centre frequency.
        gain: Initial gain, in dB or ``"auto"``.
        payload_samples: Complex samples per datagram.
        seed: Optional seed for the fake signal generator.

    Example:
        >>> server = FakeServer(control_port=0, data_port=reserve_udp_port())
        >>> server.start()
        >>> server.status()["streaming"]
        False
        >>> server.stop()
    """

    def __init__(
        self,
        *,
        control_host: str = "127.0.0.1",
        control_port: int = DEFAULT_CONTROL_PORT,
        data_host: str = "127.0.0.1",
        data_port: int = DEFAULT_DATA_PORT,
        sample_rate: SampleRate = DEFAULT_SAMPLE_RATE,
        center_frequency: Hertz = DEFAULT_CENTER_FREQUENCY,
        gain: GainSetting = DEFAULT_GAIN,
        payload_samples: SampleCount = DEFAULT_SAMPLES_PER_PACKET,
        seed: int | None = None,
        signal_frequency: Hertz = DEFAULT_SIGNAL_FREQUENCY,
        signal_fwhm: Hertz = DEFAULT_SIGNAL_FWHM,
    ) -> None:
        """Initialise the simulated daemon."""
        self.control_host = control_host
        self.control_port = int(control_port)
        self.data_host = data_host
        self.data_port = int(data_port)
        self.sample_rate = float(sample_rate)
        self.center_frequency = float(center_frequency)
        self.gain: GainSetting | str = gain
        self.payload_samples = int(payload_samples)
        self.seed = seed
        self.signal_frequency = float(signal_frequency)
        self.signal_fwhm = float(signal_fwhm)

        self._lock = threading.RLock()
        self._shutdown = threading.Event()
        self._control_socket: socket.socket | None = None
        self._control_thread: threading.Thread | None = None
        self._data_thread: threading.Thread | None = None
        self._streaming = False
        self._sequence = 0
        self._sample_index = 0

    @property
    def streaming(self) -> bool:
        """Whether the data plane is currently emitting packets."""
        return self._streaming

    @property
    def samples_sent(self) -> SampleCount:
        """Complex samples handed to the network so far."""
        return self._sample_index

    @property
    def packets_sent(self) -> int:
        """Datagrams handed to the network so far."""
        return self._sequence

    @property
    def running(self) -> bool:
        """Whether the background threads are alive."""
        return self._control_thread is not None and self._control_thread.is_alive()

    def status(self) -> Mapping[str, Any]:
        """Return the daemon status mapping."""
        with self._lock:
            return {
                "ok": True,
                "streaming": self._streaming,
                "sample_rate": int(self.sample_rate),
                "center_frequency": int(self.center_frequency),
                "gain": self.gain,
                "data_host": self.data_host,
                "data_port": self.data_port,
                "format": CU8,
                "protocol": VERSION,
                "samples_sent": self._sample_index,
                "packets_sent": self._sequence,
                "version": __version__,
            }

    def start(self) -> None:
        """Bind the control socket and start both planes in the background.

        Raises:
            RuntimeError: If the server is already running.
        """
        if self.running:
            raise RuntimeError("fake server is already running")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.control_host, self.control_port))
        sock.listen(4)
        sock.settimeout(ACCEPT_TIMEOUT)
        self._control_socket = sock
        self.control_port = int(sock.getsockname()[1])
        self._shutdown.clear()
        self._control_thread = threading.Thread(
            target=self._control_loop, name="rfstream-fake-control", daemon=True
        )
        self._data_thread = threading.Thread(
            target=self._data_loop, name="rfstream-fake-data", daemon=True
        )
        self._control_thread.start()
        self._data_thread.start()

    def stop(self, timeout: Seconds = 2.0) -> None:
        """Stop both planes and release sockets.

        Args:
            timeout: Maximum time to wait for each background thread.
        """
        self._shutdown.set()
        if self._control_socket is not None:
            self._control_socket.close()
            self._control_socket = None
        for thread in (self._control_thread, self._data_thread):
            if thread is not None:
                thread.join(timeout=timeout)
        self._control_thread = None
        self._data_thread = None
        self._streaming = False

    def serve_forever(self) -> None:
        """Run until interrupted; used by the command line entry point."""
        self.start()
        try:
            while not self._shutdown.wait(ACCEPT_TIMEOUT):
                pass
        except KeyboardInterrupt:  # pragma: no cover - interactive only
            pass
        finally:
            self.stop()

    def _handle(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        """Apply one control request and return the response."""
        cmd = request.get("cmd")
        with self._lock:
            if cmd == "start":
                self._streaming = True
                self._sequence = 0
                self._sample_index = 0
            elif cmd == "stop":
                self._streaming = False
            elif cmd == "set":
                self._apply_settings(request)
            elif cmd != "status":
                return {"ok": False, "error": f"unknown command: {cmd}"}
        return self.status()

    def _apply_settings(self, request: Mapping[str, Any]) -> None:
        """Apply ``set`` parameters to the served configuration."""
        if "sample_rate" in request:
            self.sample_rate = float(request["sample_rate"])
        if "center_frequency" in request:
            self.center_frequency = float(request["center_frequency"])
        if "gain" in request:
            self.gain = request["gain"]

    def _control_loop(self) -> None:
        """Serve one request per connection until shutdown."""
        while not self._shutdown.is_set():
            sock = self._control_socket
            if sock is None:
                return
            try:
                connection, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with connection:
                try:
                    line = connection.makefile("rb").readline()
                    response = self._handle(json.loads(line))
                except Exception as exc:
                    response = {"ok": False, "error": str(exc)}
                connection.sendall(json.dumps(response, separators=(",", ":")).encode() + b"\n")

    def _data_loop(self) -> None:
        """Emit paced CU8 datagrams while streaming is enabled."""
        datagram = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        stream: FakeStream | None = None
        configuration: tuple[float, float, int | None] | None = None
        next_send = time.monotonic()
        try:
            while not self._shutdown.is_set():
                with self._lock:
                    streaming = self._streaming
                    configuration_now = (
                        self.sample_rate,
                        self.center_frequency,
                        self.seed,
                    )
                if not streaming:
                    stream = None
                    configuration = None
                    self._shutdown.wait(0.01)
                    continue
                if stream is None or configuration != configuration_now:
                    stream = FakeStream(
                        sample_rate=configuration_now[0],
                        center_frequency=configuration_now[1],
                        signal_frequency=self.signal_frequency,
                        signal_fwhm=self.signal_fwhm,
                        seed=configuration_now[2],
                    )
                    stream.start()
                    configuration = configuration_now
                block = stream.read(self.payload_samples)
                header = PacketHeader(
                    sequence=self._sequence,
                    sample_index=self._sample_index,
                    center_frequency=block.center_frequency,
                    sample_rate=block.sample_rate,
                    nsamples=block.nsamples,
                )
                datagram.sendto(
                    header.pack() + block.samples.tobytes(),
                    (self.data_host, self.data_port),
                )
                with self._lock:
                    self._sequence += 1
                    self._sample_index += block.nsamples
                next_send += block.duration
                delay = next_send - time.monotonic()
                if delay > 0:
                    self._shutdown.wait(delay)
                elif delay < -PACKET_PACING_SLACK:
                    next_send = time.monotonic()
        finally:
            datagram.close()


def main(argv: list[str] | None = None) -> int:
    """Command line entry point for ``rfstream-fakeserver``.

    Args:
        argv: Optional argument list, defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Simulated rfstreamd daemon")
    parser.add_argument("--control-host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    parser.add_argument("--data-host", default="127.0.0.1")
    parser.add_argument("--data-port", type=int, default=DEFAULT_DATA_PORT)
    parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--center-frequency", type=float, default=DEFAULT_CENTER_FREQUENCY)
    parser.add_argument("--gain", default=DEFAULT_GAIN)
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args(argv)
    server = FakeServer(
        control_host=arguments.control_host,
        control_port=arguments.control_port,
        data_host=arguments.data_host,
        data_port=arguments.data_port,
        sample_rate=arguments.sample_rate,
        center_frequency=arguments.center_frequency,
        gain=arguments.gain,
        seed=arguments.seed,
    )
    print(
        f"rfstream-fakeserver {__version__}: control {arguments.control_host}:"
        f"{arguments.control_port}, data udp://{arguments.data_host}:{arguments.data_port}"
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
