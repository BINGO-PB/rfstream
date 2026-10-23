"""USRP acquisition through ``pyuhd`` — the second SDR backend.

The RTL-SDR path is *remote by construction*: a Raspberry Pi runs ``rfstreamd``,
reads the dongle and ships CU8 datagrams over the network.  A USRP is already a
network device — the FPGA does the decimation and the samples arrive over
Ethernet — so there is no appliance in between and no daemon to talk to.  What
stays identical is everything above the transport: the same ``RFClient``
lifecycle (``configure`` → ``start`` → ``observe``), the same ``StreamBlock``,
the same CU8 recording and the same analysis.  Only the target changes:

    RFClient("192.168.10.2")        # rfstreamd on the Pi, RTL-SDR
    RFClient("uhd://192.168.10.50") # USRP on the LAN, no daemon

``pyuhd`` is imported lazily: the module must be importable on a machine without
UHD (the notebooks run here), and only touching a USRP requires it.

Sample format
-------------
UHD delivers ``complex64`` in units of full scale (``±1``).  A ``StreamBlock``
carries interleaved CU8 — the wire format of the v1 protocol, so recordings from
both backends are byte-compatible and can be replayed with ``FileStream``.  The
conversion saturates at ``±127``; it is a deliberate 8-bit floor on dynamic
range, matching the RTL-SDR, not an accident.

Example:
    >>> from rfstream import RFClient               # doctest: +SKIP
    >>> radio = RFClient("uhd://192.168.10.50")     # doctest: +SKIP
    >>> radio.configure(sample_rate=2.4e6, center_frequency=1.4204e9, gain=20)
    >>> radio.start()                               # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from ...core import CU8, RFStream, StreamBlock
from ...domain.defaults import DEFAULT_CENTER_FREQUENCY, DEFAULT_SAMPLE_RATE
from ...domain.errors import RFClientError, RFClientStateError
from ...logs import get_logger
from ...types import GainSetting, Hertz, SampleCount, SampleRate, Seconds

logger = get_logger(__name__)

CU8_FULL_SCALE: Final[float] = 127.0
"""Amplitude that maps to ±127 in the CU8 payload."""

DEFAULT_RX_TIMEOUT: Final[Seconds] = 1.0
"""Seconds to wait for one buffer before reporting a timeout."""

DEFAULT_ANTENNA: Final[str] = "RX2"
"""Reasonable default on the B2xx/N2xx daughterboards."""


class UHDError(RuntimeError):
    """Raised when UHD is unavailable or the device cannot be configured."""


def _load_uhd() -> Any:
    """Import ``pyuhd`` lazily with an actionable message.

    Returns:
        The ``uhd`` module.

    Raises:
        UHDError: If ``pyuhd`` is not installed.
    """
    try:
        import uhd
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on the host
        raise UHDError(
            "the USRP backend needs pyuhd: install the UHD driver and `pip install uhd` "
            "(or the distro package python3-uhd)"
        ) from exc
    return uhd


def find_usrps(args: str = "", *, uhd: Any | None = None) -> list[dict[str, Any]]:
    """Return the USRPs UHD can reach.

    Args:
        args: UHD device arguments, e.g. ``"type=b200"`` or
            ``"addr=192.168.10.50"``.
        uhd: The ``uhd`` module; imported when omitted (injectable for tests).

    Returns:
        One dictionary per device, as reported by ``uhd.find_devices``.  An empty
        list means "nothing found", which is a normal answer, not an error.

    Example:
        >>> find_usrps("type=b200")                 # doctest: +SKIP
        [{'addr': '192.168.10.50', 'type': 'b200', ...}]
    """
    module = uhd or _load_uhd()
    finder = getattr(module, "find_devices", None)
    if finder is None:  # pragma: no cover - very old pyuhd
        raise UHDError("this pyuhd has no find_devices(); upgrade UHD")
    try:
        found = finder(args)
    except TypeError:  # older pyuhd only accepts a device_addr_t
        address = getattr(module, "device_addr_t", None)
        if address is None:  # pragma: no cover - defensive
            raise UHDError("pyuhd cannot parse device arguments") from None
        found = finder(address(args))
    return [dict(info) for info in found]


def complex_to_cu8(
    values: NDArray[np.complexfloating], *, full_scale: float = CU8_FULL_SCALE
) -> NDArray[np.uint8]:
    """Interleave complex samples into the CU8 layout ``[I0, Q0, I1, Q1, ...]``.

    Args:
        values: Complex samples in units of full scale (``±1`` for a USRP).
        full_scale: Integer amplitude that corresponds to ``±1``.

    Returns:
        An ``(n, 2)`` ``uint8`` array, saturated so an overdriven input clips
        instead of wrapping around.
    """
    iq = np.asarray(values, dtype=np.complex64)
    pairs = np.empty((iq.size, 2), dtype=np.uint8)
    real = np.rint(np.clip(iq.real, -1.0, 1.0) * full_scale)
    imag = np.rint(np.clip(iq.imag, -1.0, 1.0) * full_scale)
    pairs[:, 0] = (real + 128.0).astype(np.uint8)
    pairs[:, 1] = (imag + 128.0).astype(np.uint8)
    return pairs


class UHDStream(RFStream):
    """Receive CU8 blocks from a USRP through ``pyuhd``.

    Args:
        address: Network address of the USRP; part of the UHD device arguments
            unless ``args`` carries it already.
        args: Full UHD device argument string, e.g. ``"type=b200,addr=..."``.
            Takes precedence over ``address``.
        antenna: RX antenna port (``"RX2"`` by default).
        subdev: Daughterboard slot, e.g. ``"A:0"``; ``None`` uses the default.
        clock_rate: Master clock rate in hertz; ``None`` keeps the device value.
        sample_rate: Requested complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        gain: RX gain in dB, ``"auto"``, or ``None`` to leave the device alone.
        timeout: Seconds to wait for a buffer before raising ``TimeoutError``.
        device: An already-open USRP object.  Supplying one skips device creation
            and makes the class testable without hardware.

    Raises:
        UHDError: If ``pyuhd`` is missing while creating the device.
    """

    def __init__(
        self,
        address: str | None = None,
        *,
        args: str = "",
        antenna: str = DEFAULT_ANTENNA,
        subdev: str | None = None,
        clock_rate: float | None = None,
        sample_rate: SampleRate = 2.4e6,
        center_frequency: Hertz = 1.42e9,
        gain: GainSetting | None = None,
        timeout: Seconds = DEFAULT_RX_TIMEOUT,
        device: Any | None = None,
    ) -> None:
        """Store the acquisition parameters; the device is opened in ``start()``."""
        self.address = address
        self.args = args or (f"addr={address}" if address else "")
        self.antenna = antenna
        self.subdev = subdev
        self.clock_rate = clock_rate
        self.requested_sample_rate = float(sample_rate)
        self.requested_center_frequency = float(center_frequency)
        self.requested_gain = gain
        self.timeout = float(timeout)
        self.sample_rate: SampleRate = float(sample_rate)
        self.center_frequency: Hertz = float(center_frequency)
        self.gain: float | None = None
        self.sample_index: SampleCount = 0
        self.overflows = 0
        self._uhd: Any | None = None
        self._device: Any = device
        self._rx_stream: Any = None
        self._metadata: Any = None

    @property
    def device(self) -> Any:
        """The open USRP object.

        Raises:
            RuntimeError: If the stream has not been started.
        """
        if self._device is None:
            raise RuntimeError("UHDStream is not started")
        return self._device

    def start(self) -> None:
        """Open the device, apply the settings and issue the stream command.

        Raises:
            UHDError: If the device cannot be opened or configured.
        """
        if self._device is None:
            module = _load_uhd()
            try:
                self._device = module.usrp.MultiUSRP(self.args)
            except Exception as error:
                raise UHDError(
                    f"cannot open the USRP ({self.args or 'default'}): {error}"
                ) from error
            self._uhd = module
        self._apply_settings()
        self._open_rx_stream()
        self.sample_index = 0
        self.overflows = 0
        logger.info(
            "usrp streaming",
            extra={
                "address": self.address or self.args,
                "sample_rate": self.sample_rate,
                "center_frequency": self.center_frequency,
                "gain": self.gain,
            },
        )

    def _apply_settings(self) -> None:
        """Push rate, frequency, gain and antenna to the device."""
        if self.clock_rate is not None:
            self.device.set_master_clock_rate(self.clock_rate)
        self.device.set_rx_rate(self.requested_sample_rate, 0)
        self.sample_rate = float(self.device.get_rx_rate(0))
        tune = self.requested_center_frequency
        if self._uhd is not None:
            tune = self._uhd.tune_request(self.requested_center_frequency)
        self.device.set_rx_freq(tune, 0)
        self.center_frequency = float(self.device.get_rx_freq(0))
        if self.requested_gain is not None and self.requested_gain != "auto":
            self.device.set_rx_gain(float(self.requested_gain), 0)
        self.gain = float(self.device.get_rx_gain(0))
        antenna = self.device.get_rx_antenna(0)
        if antenna != self.antenna:
            self.device.set_rx_antenna(self.antenna, 0)

    def _open_rx_stream(self) -> None:
        """Create the RX streamer and the reusable metadata object."""
        module = self._uhd or _load_uhd()
        self._uhd = module
        stream_args = module.stream_args(cpu_format="fc32", otw_format="sc16", channels=[0])
        if self.subdev:
            stream_args.args = f"subdev={self.subdev}"
        self._rx_stream = self.device.get_rx_stream(stream_args)
        self._metadata = module.rx_metadata_t()
        self._rx_stream.issue_stream_cmd(
            module.stream_cmd_t(module.stream_mode_t.STREAM_MODE_START_CONTINUOUS)
        )
        logger.debug(
            "usrp stream configured",
            extra={
                "otw_format": getattr(stream_args, "otw_format", "?"),
                "mtu": getattr(self._rx_stream, "get_max_num_samps", lambda: 0)(),
            },
        )

    def stop(self) -> None:
        """Stop the stream and release the device; idempotent."""
        if self._rx_stream is not None:
            module = self._uhd or _load_uhd()
            try:
                self._rx_stream.issue_stream_cmd(
                    module.stream_cmd_t(module.stream_mode_t.STREAM_MODE_STOP_CONTINUOUS)
                )
            except Exception:
                logger.debug("could not stop the usrp stream cleanly")
            self._rx_stream = None
        if self._device is not None:
            self._device = None
        self._metadata = None

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Receive one block.

        Args:
            nsamples: Number of complex samples requested.

        Returns:
            A CU8 block; the block may be shorter than requested when the device
            hands over what it has.

        Raises:
            RuntimeError: If the stream was not started.
            TimeoutError: If no sample arrived within ``timeout``.
        """
        if self._rx_stream is None:
            raise RuntimeError("UHDStream is not started")
        buffer = np.zeros(int(nsamples), dtype=np.complex64)
        received, metadata = self._rx_stream.recv(buffer, self._metadata, self.timeout)
        overflow = self._note_errors(metadata)
        if received == 0:
            raise TimeoutError(
                f"the USRP delivered no samples in {self.timeout:g}s"
                + (" (overflow reported)" if overflow else "")
            )
        samples = complex_to_cu8(buffer[:received])
        block = StreamBlock(
            samples=samples,
            sample_index=self.sample_index,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            metadata={
                "source": "uhd",
                "format": CU8,
                "device": self.address or self.args,
                "overflow": overflow,
                "lost_samples": int(getattr(metadata, "out_of_sequence", 0) or 0),
            },
        )
        self.sample_index += int(received)
        return block

    def _note_errors(self, metadata: Any) -> bool:
        """Count overflows and report the first timeout; return ``overflow``."""
        if self._uhd is None:
            return False
        codes = getattr(self._uhd, "rx_metadata_t", None)
        code = getattr(metadata, "error_code", None)
        if codes is None or code is None:
            return False
        if code == getattr(codes, "ERROR_CODE_OVERFLOW", object()):
            self.overflows += 1
            logger.warning("usrp overflow", extra={"overflows": self.overflows})
            return True
        if code == getattr(codes, "ERROR_CODE_TIMEOUT", object()):
            logger.debug("usrp receive timeout", extra={"timeouts": True})
        return False

    def describe(self) -> Mapping[str, Any]:
        """Return the device description UHD reports (``mboard``, ``rx_id``...)."""
        tree: list[str] = []
        if self._device is not None:
            try:
                tree = list(self._device.get_usrp_rx_info())
            except Exception:
                tree = []
        return {
            "source": "uhd",
            "args": self.args,
            "antenna": self.antenna,
            "subdev": self.subdev,
            "sample_rate": self.sample_rate,
            "center_frequency": self.center_frequency,
            "gain": self.gain,
            "rx_info": tree,
        }


@dataclass(slots=True)
class UHDBackend:
    """Backend driving a USRP directly through ``pyuhd``.

    There is no daemon in this path: the USRP is on the LAN already, so the
    client talks to it over Ethernet.  That is the whole difference from
    :class:`~rfstream.infrastructure.backends.remote.RemoteBackend` --
    configuration, streaming and the block format the rest of the stack sees are
    identical.
    """

    address: str | None = None
    args: str = ""
    antenna: str = DEFAULT_ANTENNA
    subdev: str | None = None
    clock_rate: float | None = None
    sample_rate: SampleRate = DEFAULT_SAMPLE_RATE
    center_frequency: Hertz = DEFAULT_CENTER_FREQUENCY
    gain: GainSetting | None = None
    timeout: Seconds = DEFAULT_RX_TIMEOUT
    source: str = "uhd"
    stream: UHDStream | None = field(default=None, init=False)
    streaming: bool = field(default=False, init=False)

    def configure(
        self,
        *,
        center_frequency: Hertz | None,
        sample_rate: SampleRate | None,
        gain: GainSetting | None,
        extra: Mapping[str, Any],
    ) -> None:
        """Store the settings; they are applied to the device on ``start()``."""
        if center_frequency is not None:
            self.center_frequency = float(center_frequency)
        if sample_rate is not None:
            self.sample_rate = float(sample_rate)
        if gain is not None:
            self.gain = gain
        unknown = set(extra) - {"antenna", "subdev", "clock_rate", "args"}
        if unknown:
            raise RFClientError(
                f"the uhd backend does not support these settings: {sorted(unknown)}"
            )
        if "antenna" in extra:
            self.antenna = str(extra["antenna"])
        if "subdev" in extra:
            self.subdev = None if extra["subdev"] is None else str(extra["subdev"])
        if "clock_rate" in extra and extra["clock_rate"] is not None:
            self.clock_rate = float(extra["clock_rate"])
        if "args" in extra:
            self.args = str(extra["args"])
            self.address = None

    def start(self) -> None:
        """Open the USRP and start continuous reception."""
        if self.stream is not None:
            self.stream.stop()
        self.stream = UHDStream(
            self.address,
            args=self.args,
            antenna=self.antenna,
            subdev=self.subdev,
            clock_rate=self.clock_rate,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            gain=self.gain,
            timeout=self.timeout,
        )
        self.stream.start()
        self.streaming = True
        # The device quantises the requested rate and frequency; report what it
        # actually locked to, not what was asked for.
        self.sample_rate = self.stream.sample_rate
        self.center_frequency = self.stream.center_frequency

    def stop(self) -> None:
        """Stop the stream and release the device; idempotent."""
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
        self.streaming = False

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read one CU8 block from the USRP."""
        if self.stream is None:
            raise RFClientStateError("the uhd backend is not streaming")
        return self.stream.read(nsamples)

    def fields(self) -> Mapping[str, Any]:
        """Report the device status in the same shape the daemon would."""
        return {
            "streaming": self.streaming,
            "sample_rate": self.sample_rate,
            "center_frequency": self.center_frequency,
            "gain": self.gain,
            "data_host": "local",
            "data_port": 0,
            "format": CU8,
            "protocol": 1,
            "device": self.address or self.args or "uhd",
            "device_args": self.args,
            "antenna": self.antenna,
        }

    def close(self) -> None:
        """Stop the stream."""
        self.stop()
