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

from ...core import CI16, RFStream, StreamBlock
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

MAX_DIGITAL_GAIN: Final[float] = 65_536.0
"""Ceiling of the optional digital gain applied before the CI16 conversion."""

CI16_HEADROOM: Final[float] = 0.9
"""Fraction of full scale the strongest sample may occupy after scaling."""

CI16_FULL_SCALE: Final[float] = 2047.0
"""Full scale used for the USRP conversion: 12 effective bits in an int16.

Eight bits left a quiet input with one or two codes and a flat spectrum; twelve
keeps 24 dB more of it — the ADC on an N200 delivers 14, so there is nothing to
gain by going further.
"""

CI16_DEAD_BAND: Final[tuple[float, float]] = (0.1, 0.95)
"""Peak range that leaves the digital gain alone; outside it is re-derived."""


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


def _first(obj: Any, *names: str) -> Any | None:
    """Return the first attribute of ``obj`` that exists among ``names``."""
    for name in names:
        found = getattr(obj, name, None)
        if found is not None:
            return found
    return None


def tune_request(module: Any, frequency: float) -> Any:
    """Build a tune request in either the pybind11 or the Boost.Python API.

    UHD 4.x moved the Python API to pybind11 (``uhd.types.TuneRequest``), while
    UHD 3.x exposed module-level factories (``uhd.tune_request``).  Both are
    accepted so the backend runs against either binding.

    Args:
        module: The ``uhd`` module.
        frequency: Centre frequency in Hz.

    Returns:
        Whatever ``set_rx_freq`` accepts for this binding.
    """
    types = getattr(module, "types", None)
    modern = _first(types, "TuneRequest") if types is not None else None
    if modern is not None:
        return modern(float(frequency))
    legacy = _first(module, "tune_request")
    if legacy is not None:  # pragma: no cover - UHD 3.x
        return legacy(float(frequency))
    return float(frequency)


def stream_args(
    module: Any, *, cpu_format: str, otw_format: str, channels: list[int]
) -> Any:
    """Build the stream arguments for either binding flavour.

    Args:
        module: The ``uhd`` module.
        cpu_format: Host-side sample format, e.g. ``fc32``.
        otw_format: Wire format, e.g. ``sc16``.
        channels: Channel list.

    Returns:
        The stream arguments object.

    Raises:
        UHDError: If the module exposes no known constructor.
    """
    usrp = getattr(module, "usrp", None)
    modern = _first(usrp, "StreamArgs") if usrp is not None else None
    if modern is not None:
        args = modern(cpu_format, otw_format)
        args.channels = list(channels)
        return args
    legacy = _first(module, "stream_args")
    if legacy is not None:  # pragma: no cover - UHD 3.x
        return legacy(cpu_format=cpu_format, otw_format=otw_format, channels=list(channels))
    raise UHDError(
        "this pyuhd exposes neither uhd.usrp.StreamArgs nor stream_args(); "
        "install a binding that matches the UHD library"
    )


def rx_metadata(module: Any) -> Any | None:
    """Create the reusable RX metadata object for either binding."""
    types = getattr(module, "types", None)
    modern = _first(types, "RXMetadata") if types is not None else None
    if modern is not None:
        return modern()
    legacy = _first(module, "rx_metadata_t")
    if legacy is not None:  # pragma: no cover - UHD 3.x
        return legacy()
    return None  # pragma: no cover - defensive


def stream_cmd(module: Any, *, start: bool) -> Any:
    """Build a start/stop stream command for either binding flavour.

    Args:
        module: The ``uhd`` module.
        start: ``True`` for continuous RX, ``False`` to stop it.

    Returns:
        The stream command object.

    Raises:
        UHDError: If the module exposes no known stream command.
    """
    types = getattr(module, "types", None)
    command = _first(types, "StreamCMD") if types is not None else None
    mode = _first(types, "StreamMode") if types is not None else None
    if command is not None and mode is not None:
        return command(mode.start_cont if start else mode.stop_cont)
    legacy = _first(module, "stream_cmd_t")
    legacy_mode = _first(module, "stream_mode_t")
    if legacy is not None and legacy_mode is not None:  # pragma: no cover - UHD 3.x
        name = "STREAM_MODE_START_CONTINUOUS" if start else "STREAM_MODE_STOP_CONTINUOUS"
        return legacy(getattr(legacy_mode, name))
    raise UHDError(
        "this pyuhd exposes neither uhd.types.StreamCMD nor stream_cmd_t(); "
        "install a binding that matches the UHD library"
    )


def error_code_names(module: Any) -> tuple[Any, Any]:
    """Return the ``(overflow, timeout)`` error codes the binding defines."""
    types = getattr(module, "types", None)
    codes = _first(types, "RXMetadataErrorCode") if types is not None else None
    if codes is not None:
        return _first(codes, "overflow"), _first(codes, "timeout")
    legacy = _first(module, "rx_metadata_t")
    return _first(legacy, "ERROR_CODE_OVERFLOW"), _first(legacy, "ERROR_CODE_TIMEOUT")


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


def complex_to_ci16(
    values: NDArray[np.complexfloating], *, full_scale: float = CI16_FULL_SCALE
) -> NDArray[np.int16]:
    """Interleave complex samples into the CI16 layout ``[I0, Q0, I1, Q1, ...]``.

    Args:
        values: Complex samples in units of full scale (``±1`` for a USRP).
        full_scale: Integer amplitude that corresponds to ``±1``.

    Returns:
        An ``(n, 2)`` ``int16`` array, saturated so an overdriven input clips
        instead of wrapping around.
    """
    iq = np.asarray(values, dtype=np.complex64)
    pairs = np.empty((iq.size, 2), dtype=np.int16)
    pairs[:, 0] = np.rint(np.clip(iq.real, -1.0, 1.0) * full_scale).astype(np.int16)
    pairs[:, 1] = np.rint(np.clip(iq.imag, -1.0, 1.0) * full_scale).astype(np.int16)
    return pairs


class UHDStream(RFStream):
    """Receive CI16 blocks from a USRP through ``pyuhd``.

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
        self._digital_gain: float | None = None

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
        self._digital_gain = None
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
        module = self._uhd or _load_uhd()
        self._uhd = module
        self.device.set_rx_freq(tune_request(module, self.requested_center_frequency), 0)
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
        args = stream_args(module, cpu_format="fc32", otw_format="sc16", channels=[0])
        if self.subdev:
            args.args = f"subdev={self.subdev}"
        self._rx_stream = self.device.get_rx_stream(args)
        self._metadata = rx_metadata(module)
        self._rx_stream.issue_stream_cmd(stream_cmd(module, start=True))
        logger.debug(
            "usrp stream configured",
            extra={
                "otw_format": getattr(args, "otw_format", "?"),
                "mtu": getattr(self._rx_stream, "get_max_num_samps", lambda: 0)(),
            },
        )

    def stop(self) -> None:
        """Stop the stream and release the device; idempotent."""
        if self._rx_stream is not None:
            module = self._uhd or _load_uhd()
            try:
                self._rx_stream.issue_stream_cmd(stream_cmd(module, start=False))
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
            A CI16 block; the block may be shorter than requested when the device
            hands over what it has.

        Raises:
            RuntimeError: If the stream was not started.
            TimeoutError: If no sample arrived within ``timeout``.
        """
        if self._rx_stream is None:
            raise RuntimeError("UHDStream is not started")
        buffer = np.zeros(int(nsamples), dtype=np.complex64)
        received, metadata = self._receive(buffer)
        overflow = self._note_errors(metadata)
        if received == 0:
            raise TimeoutError(
                f"the USRP delivered no samples in {self.timeout:g}s"
                + (" (overflow reported)" if overflow else "")
            )
        samples = complex_to_ci16(self._scaled(buffer[:received]))
        block = StreamBlock(
            samples=samples,
            sample_index=self.sample_index,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            metadata={
                "source": "uhd",
                "format": CI16,
                "device": self.address or self.args,
                "overflow": overflow,
                "digital_gain": self._digital_gain,
                "lost_samples": int(getattr(metadata, "out_of_sequence", 0) or 0),
            },
        )
        self.sample_index += int(received)
        return block

    def _receive(self, buffer: NDArray[np.complex64]) -> tuple[int, Any]:
        """Receive into ``buffer`` and return ``(samples, metadata)``.

        The Boost.Python bindings return ``(count, metadata)``, while the
        pybind11 ones return only the count and fill the metadata object passed
        in.  Both shapes are accepted here.

        Args:
            buffer: Destination array for the complex samples.

        Returns:
            The number of samples received and the metadata object.
        """
        result = self._rx_stream.recv(buffer, self._metadata, self.timeout)
        if isinstance(result, tuple):
            count, metadata = result
            return int(count), metadata
        return int(result), self._metadata

    def _scaled(self, values: NDArray[np.complex64]) -> NDArray[np.complex64]:
        """Scale ``values`` before the CI16 conversion and return the result.

        A real USRP hands over ``fc32`` samples, and a weak input (a quiet band,
        a short antenna) leaves only a couple of LSB once quantised: the
        quantisation noise that follows is white, so after an integration the
        waterfall collapses into a flat line.  Scaling to almost full scale
        before quantising recovers those bits.

        The factor is decided once per session from the first block and kept,
        so the waterfall scale does not jump; it is reported in the block
        metadata.  If a later block would clip, the factor is reduced instead of
        truncating the signal.

        Args:
            values: Complex samples in units of full scale.

        Returns:
            The same samples multiplied by the digital gain.
        """
        if self._digital_gain is None:
            peak = float(np.abs(values).max()) if values.size else 0.0
            self._digital_gain = (
                max(1.0, min(MAX_DIGITAL_GAIN, CI16_HEADROOM / peak)) if peak > 0 else 1.0
            )
            logger.info(
                "usrp digital gain",
                extra={"digital_gain": self._digital_gain, "peak": peak},
            )
        scaled = values * self._digital_gain
        peak = float(np.abs(scaled).max()) if scaled.size else 0.0
        low, high = CI16_DEAD_BAND
        if peak and not low <= peak <= high:
            # Fora da faixa morta o ganho é rederivado. Isso importa porque o
            # primeiro bloco traz o transiente de sintonia: congelar o ganho nele
            # deixava o regime estacionário (dezenas de dB abaixo) sem nenhum bit.
            self._digital_gain = max(
                1.0, min(MAX_DIGITAL_GAIN, self._digital_gain * CI16_HEADROOM / peak)
            )
            logger.debug(
                "usrp digital gain adjusted",
                extra={"digital_gain": self._digital_gain, "peak": peak},
            )
            scaled = values * self._digital_gain
        return scaled

    def _note_errors(self, metadata: Any) -> bool:
        """Count overflows and report the first timeout; return ``overflow``."""
        if self._uhd is None:
            return False
        overflow_code, timeout_code = error_code_names(self._uhd)
        code = getattr(metadata, "error_code", None)
        if code is None or overflow_code is None:
            return False
        if overflow_code is not None and code == overflow_code:
            self.overflows += 1
            logger.warning("usrp overflow", extra={"overflows": self.overflows})
            return True
        if timeout_code is not None and code == timeout_code:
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
        """Read one CI16 block from the USRP."""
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
            "format": CI16,
            "protocol": 1,
            "device": self.address or self.args or "uhd",
            "device_args": self.args,
            "antenna": self.antenna,
        }

    def close(self) -> None:
        """Stop the stream."""
        self.stop()
