"""High-level RF client: configure, acquire and record with a single object.

The client is deliberately backend agnostic.  ``RFClient.fake()`` and
``RFClient("host")`` expose exactly the same API, so notebooks, tests and the
final hardware campaign share one code path.

State machine::

    DISCONNECTED --connect()--> CONNECTED --configure()--> CONFIGURED
                                     ^                          |
                                     |                       start()
                                     |                          v
                                     +-------stop()--------- STREAMING

``configure()`` connects implicitly when needed, which keeps the common notebook
flow short without hiding the transition.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

from .catalog import ObservationCatalog, validate_name
from .control import RFControlClient, RFControlError
from .core import BUILTIN_PROCESSOR, CU8, Processor, StreamBlock
from .fake import FakeStream
from .logs import get_logger
from .observation import (
    DATA_SUFFIX,
    DEFAULT_BLOCK_SAMPLES,
    Observation,
    ObservationMetadata,
    ObservationProgress,
    Recorder,
    utc_now,
)
from .recovery import RestartPolicy, SessionJournal
from .types import (
    GainSetting,
    Hertz,
    ProtocolVersion,
    SampleCount,
    SampleRate,
    Seconds,
)
from .udp import UDPStream

logger = get_logger(__name__)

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


class ClientState(str, Enum):
    """Lifecycle state of an :class:`RFClient`."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    CONFIGURED = "configured"
    STREAMING = "streaming"

    def __str__(self) -> str:
        """Return the state value, for readable logs."""
        return self.value


class RFClientError(RuntimeError):
    """Base class for client-level failures."""


class RFClientStateError(RFClientError):
    """Raised when an operation is not valid in the current state."""


@dataclass(frozen=True, slots=True)
class RFStatus:
    """Structured status of the client and its backend.

    Attributes:
        state: Current lifecycle state.
        source: Backend kind (``fake`` or ``udp``).
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        gain: Gain in dB, ``"auto"`` or ``None`` when unknown.
        streaming: Whether the device is currently streaming.
        sample_format: On-the-wire sample format.
        protocol_version: Wire protocol version, when reported.
        data_host: Host sending the data plane (``local`` for the fake).
        data_port: UDP port receiving the data plane (0 for the fake).
        samples_received: Complex samples received by this client instance.
        lost_packets: Packets detected missing by this client instance.
        remote: Raw status mapping reported by the backend.
    """

    state: ClientState
    source: str
    sample_rate: SampleRate
    center_frequency: Hertz
    gain: GainSetting | None
    streaming: bool
    sample_format: str
    protocol_version: ProtocolVersion | None = None
    data_host: str = "local"
    data_port: int = 0
    samples_received: SampleCount = 0
    lost_packets: int = 0
    remote: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class _Backend(Protocol):
    """Internal contract implemented by the fake and remote backends."""

    source: str

    def configure(
        self,
        *,
        center_frequency: Hertz | None,
        sample_rate: SampleRate | None,
        gain: GainSetting | None,
        extra: Mapping[str, Any],
    ) -> None:
        """Apply a configuration request."""
        ...

    def start(self) -> None:
        """Start streaming."""
        ...

    def stop(self) -> None:
        """Stop streaming."""
        ...

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read a block of samples."""
        ...

    def fields(self) -> Mapping[str, Any]:
        """Return the backend status as a mapping."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...


@dataclass(slots=True)
class _FakeBackend:
    """In-process backend reproducing the daemon behaviour without sockets."""

    options: Mapping[str, Any] = field(default_factory=dict)
    source: str = "fake"
    sample_rate: SampleRate = DEFAULT_SAMPLE_RATE
    center_frequency: Hertz = DEFAULT_CENTER_FREQUENCY
    gain: GainSetting | None = DEFAULT_GAIN
    streaming: bool = False
    stream: FakeStream | None = None

    def configure(
        self,
        *,
        center_frequency: Hertz | None,
        sample_rate: SampleRate | None,
        gain: GainSetting | None,
        extra: Mapping[str, Any],
    ) -> None:
        """Store the requested settings; the fake applies them on start."""
        if center_frequency is not None:
            self.center_frequency = center_frequency
        if sample_rate is not None:
            self.sample_rate = sample_rate
        if gain is not None:
            self.gain = gain
        if extra:
            raise RFClientError(
                f"the fake backend does not support these settings: {sorted(extra)}"
            )

    def start(self) -> None:
        """Create and start a fresh fake stream."""
        if self.stream is not None:
            self.stream.stop()
        options = dict(self.options)
        options.setdefault("signal_frequency", DEFAULT_FAKE_SIGNAL_FREQUENCY)
        self.stream = FakeStream(
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            **options,
        )
        self.stream.start()
        self.streaming = True

    def stop(self) -> None:
        """Stop and drop the fake stream; idempotent."""
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
        self.streaming = False

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read from the fake stream."""
        if self.stream is None:
            raise RFClientStateError("the fake backend is not streaming")
        return self.stream.read(nsamples)

    def fields(self) -> Mapping[str, Any]:
        """Report the fake device status."""
        return {
            "streaming": self.streaming,
            "sample_rate": self.sample_rate,
            "center_frequency": self.center_frequency,
            "gain": self.gain,
            "data_host": "local",
            "data_port": 0,
            "format": CU8,
            "protocol": 1,
        }

    def close(self) -> None:
        """Stop the fake stream."""
        self.stop()


@dataclass(slots=True)
class _RemoteBackend:
    """Backend talking to ``rfstreamd`` (or ``rfstream-fakeserver``)."""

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


class RFClient:
    """Single entry point to configure, acquire and record RF data.

    Args:
        target: ``"fake://"`` for the in-process simulator, otherwise a daemon
            host such as ``"raspberry.local"``, ``"tcp://host:50001"`` or
            ``"udp://host:50000"``.
        control_port: TCP port of the control plane for host targets.
        data_port: UDP port receiving the data plane for host targets.
        timeout: Control-plane timeout in seconds.
        bind_host: Local interface used to receive the UDP data plane.
        stream_timeout: Optional UDP read timeout in seconds.
        **fake_options: Extra keyword arguments forwarded to
            :class:`~rfstream.fake.FakeStream`; only valid for ``fake://``.

    Raises:
        ValueError: If the target URI is unsupported or fake options are passed
            for a host target.

    Example:
        >>> radio = RFClient.fake(seed=0)
        >>> radio.configure(center_frequency=1420.4e6, sample_rate=2.4e6, gain=40)
        >>> radio.start()
        >>> block = radio.read(65536)
        >>> radio.stop()
    """

    def __init__(
        self,
        target: str = "fake://",
        *,
        control_port: int = DEFAULT_CONTROL_PORT,
        data_port: int = DEFAULT_DATA_PORT,
        timeout: Seconds = DEFAULT_TIMEOUT,
        bind_host: str = "0.0.0.0",
        stream_timeout: Seconds | None = None,
        **fake_options: Any,
    ) -> None:
        """Initialise the client and construct its backend."""
        self.target = str(target)
        self._lock = threading.RLock()
        self._state = ClientState.DISCONNECTED
        self._samples_received: SampleCount = 0
        self._lost_packets = 0
        self._observation_counter = 0
        self._backend = self._build_backend(
            control_port=control_port,
            data_port=data_port,
            timeout=timeout,
            bind_host=bind_host,
            stream_timeout=stream_timeout,
            fake_options=fake_options,
        )

    @classmethod
    def fake(cls, **fake_options: Any) -> RFClient:
        """Return a client backed by the in-process fake source.

        Args:
            **fake_options: Keyword arguments forwarded to
                :class:`~rfstream.fake.FakeStream`.

        Returns:
            A client that behaves exactly like a networked one.
        """
        return cls("fake://", **fake_options)

    def _build_backend(
        self,
        *,
        control_port: int,
        data_port: int,
        timeout: Seconds,
        bind_host: str,
        stream_timeout: Seconds | None,
        fake_options: Mapping[str, Any],
    ) -> _Backend:
        """Parse ``target`` and construct the matching backend."""
        parsed = urlparse(self.target if "://" in self.target else f"tcp://{self.target}")
        scheme = parsed.scheme.lower()
        if scheme == "fake":
            return _FakeBackend(options=dict(fake_options))
        if fake_options:
            raise ValueError(
                f"fake options {sorted(fake_options)} are only valid for 'fake://' targets"
            )
        if scheme not in {"tcp", "control", "udp"}:
            raise ValueError(f"unsupported RFClient target: {self.target!r}")
        host = parsed.hostname
        if not host:
            raise ValueError(f"RFClient target is missing a host: {self.target!r}")
        port = parsed.port
        if scheme == "udp" and port is not None:
            return _RemoteBackend(
                host=host,
                control_port=control_port,
                data_port=port,
                timeout=timeout,
                bind_host=bind_host,
                stream_timeout=stream_timeout,
            )
        return _RemoteBackend(
            host=host,
            control_port=port if port is not None else control_port,
            data_port=data_port,
            timeout=timeout,
            bind_host=bind_host,
            stream_timeout=stream_timeout,
        )

    @property
    def state(self) -> ClientState:
        """Current lifecycle state."""
        return self._state

    @property
    def source(self) -> str:
        """Backend kind (``fake`` or ``udp``)."""
        return self._backend.source

    def connect(self) -> RFStatus:
        """Probe the backend and move to ``CONNECTED``.

        Returns:
            The status reported by the backend.

        Raises:
            RFControlError: If a networked daemon cannot be reached.
        """
        with self._lock:
            if self._state is ClientState.DISCONNECTED:
                fields = self._backend.fields()
                self._state = ClientState.CONNECTED
            else:
                fields = self._backend.fields()
            return self._status_from(fields)

    def disconnect(self) -> None:
        """Stop streaming (best effort) and return to ``DISCONNECTED``."""
        with self._lock:
            self._backend.close()
            self._state = ClientState.DISCONNECTED
            self._samples_received = 0
            self._lost_packets = 0

    def configure(
        self,
        *,
        center_frequency: Hertz | None = None,
        sample_rate: SampleRate | None = None,
        gain: GainSetting | None = None,
        **extra: Any,
    ) -> RFStatus:
        """Apply device settings and move to ``CONFIGURED``.

        Args:
            center_frequency: Tuner centre frequency in hertz.
            sample_rate: Complex sample rate in samples per second.
            gain: Gain in dB or ``"auto"``.
            **extra: Backend specific settings forwarded verbatim.

        Returns:
            Status after applying the settings.

        Raises:
            RFClientStateError: If the client is streaming.
            ValueError: If a setting is out of range.
        """
        if center_frequency is not None and center_frequency <= 0:
            raise ValueError(f"center_frequency must be positive, got {center_frequency}")
        if sample_rate is not None and sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if gain is not None and gain != "auto" and gain < 0:
            raise ValueError(f"gain must be non-negative or 'auto', got {gain}")

        with self._lock:
            if self._state is ClientState.STREAMING:
                raise RFClientStateError("stop() before configure()")
            if self._state is ClientState.DISCONNECTED:
                self.connect()
            self._backend.configure(
                center_frequency=center_frequency,
                sample_rate=sample_rate,
                gain=gain,
                extra=extra,
            )
            self._state = ClientState.CONFIGURED
            status = self._status_from(self._backend.fields())
        logger.info(
            "client configured",
            extra={
                "target": self.target,
                "center_frequency": status.center_frequency,
                "sample_rate": status.sample_rate,
                "gain": status.gain,
            },
        )
        return status

    def start(self) -> RFStatus:
        """Begin streaming and move to ``STREAMING``.

        Returns:
            Status after starting.

        Raises:
            RFClientStateError: If the client is not configured.
        """
        with self._lock:
            if self._state is not ClientState.CONFIGURED:
                raise RFClientStateError(
                    f"start() requires the CONFIGURED state, current state is {self._state}"
                )
            self._backend.start()
            self._state = ClientState.STREAMING
            self._samples_received = 0
            self._lost_packets = 0
            status = self._status_from(self._backend.fields())
        logger.info("streaming started", extra={"target": self.target, "source": status.source})
        return status

    def stop(self) -> RFStatus:
        """Stop streaming and return to ``CONFIGURED``.

        Returns:
            Status after stopping.

        Raises:
            RFClientStateError: If the client is not streaming.
        """
        with self._lock:
            if self._state is not ClientState.STREAMING:
                raise RFClientStateError(
                    f"stop() requires the STREAMING state, current state is {self._state}"
                )
            try:
                self._backend.stop()
            finally:
                self._state = ClientState.CONFIGURED
            status = self._status_from(self._backend.fields())
        logger.info(
            "streaming stopped",
            extra={
                "target": self.target,
                "samples_received": self._samples_received,
                "lost_packets": self._lost_packets,
            },
        )
        return status

    def read(self, nsamples: SampleCount = DEFAULT_BLOCK_SAMPLES) -> StreamBlock:
        """Read one block from the active stream.

        Args:
            nsamples: Nominal number of complex samples to read.

        Returns:
            The next block; packet-based backends can return slightly more
            samples than requested.

        Raises:
            RFClientStateError: If the client is not streaming.
        """
        if nsamples <= 0:
            raise ValueError(f"nsamples must be positive, got {nsamples}")
        with self._lock:
            if self._state is not ClientState.STREAMING:
                raise RFClientStateError(
                    f"read() requires the STREAMING state, current state is {self._state}"
                )
            block = self._backend.read(nsamples)
            self._samples_received += block.nsamples
            self._lost_packets += block.lost_packets
            return block

    def status(self) -> RFStatus:
        """Return the current structured status.

        Returns:
            Client and backend status; never raises when disconnected.
        """
        with self._lock:
            if self._state is ClientState.DISCONNECTED:
                return RFStatus(
                    state=self._state,
                    source=self._backend.source,
                    sample_rate=DEFAULT_SAMPLE_RATE,
                    center_frequency=DEFAULT_CENTER_FREQUENCY,
                    gain=None,
                    streaming=False,
                    sample_format=CU8,
                    remote={},
                )
            return self._status_from(self._backend.fields())

    def _status_from(self, fields: Mapping[str, Any]) -> RFStatus:
        """Merge backend fields with client-side counters."""
        return RFStatus(
            state=self._state,
            source=self._backend.source,
            sample_rate=float(fields.get("sample_rate", DEFAULT_SAMPLE_RATE)),
            center_frequency=float(fields.get("center_frequency", DEFAULT_CENTER_FREQUENCY)),
            gain=fields.get("gain"),
            streaming=bool(fields.get("streaming", self._state is ClientState.STREAMING)),
            sample_format=str(fields.get("format", CU8)),
            protocol_version=fields.get("protocol"),
            data_host=str(fields.get("data_host", "local")),
            data_port=int(fields.get("data_port", 0)),
            samples_received=self._samples_received,
            lost_packets=self._lost_packets,
            remote=fields,
        )

    def observe(
        self,
        *,
        duration: Seconds | None = None,
        max_samples: SampleCount | None = None,
        output: str | Path | None = None,
        name: str | None = None,
        directory: str | Path | None = None,
        catalog: ObservationCatalog | None = None,
        processor: Processor | str | None = None,
        block_samples: SampleCount = DEFAULT_BLOCK_SAMPLES,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        journal: SessionJournal | None = None,
        restart: RestartPolicy | None = None,
        progress: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Record a streaming observation, named and/or processed.

        Exactly one of ``duration`` or ``max_samples`` must be given.  With
        ``output`` the samples are written to a ``.cu8`` payload plus a ``.json``
        sidecar while they are acquired, so memory use does not grow with the
        observation length.

        A measurement can be *named*: ``name=`` labels it, ``directory=`` chooses
        where it is written and ``catalog=`` registers it so it can be recalled
        later by name (for example as the reference of a calibration).

        A ``processor`` replaces the built-in raw recording: any object with a
        ``process(blocks, *, observation_id, progress)`` method — an FFT
        spectrometer, a GNU Radio flow or a user object.  The special value
        ``"built-in"`` (the default) keeps the current raw-recording behaviour.

        Args:
            duration: Requested duration in seconds.
            max_samples: Requested number of complex samples.
            output: Destination path; leave unset to keep samples in memory.
            name: Measurement name, stored as the ``observation_id``.
            directory: Directory for a named measurement written to disk; the
                file becomes ``<directory>/<name>.cu8``.
            catalog: Catalogue that registers the measurement under ``name``.
            processor: Processing object, or ``"built-in"`` for raw recording.
            block_samples: Nominal number of samples read per iteration.
            metadata: Extra annotations stored in the sidecar.
            overwrite: Allow replacing an existing observation file.
            journal: Session journal updated as the acquisition progresses; a
                crash then leaves a record of what was being attempted, and the
                partial payload can be resumed with
                :func:`rfstream.recovery.inspect_session`.
            restart: Retry policy applied to failures *inside* the recording
                loop (a USB dropout, a lost daemon).  Each retry restarts the
                stream and reopens the payload with ``resume=True``, so the
                samples already on disk are kept and the run continues instead
                of starting over.  ``None`` (the default) never retries.
            progress: Optional callback invoked after every written block; its
                report type is defined by the processor.

        Returns:
            The finished observation, or whatever the processor returns.

        Raises:
            RFClientStateError: If the client is not streaming.
            ValueError: If the duration/sample request is ambiguous, the naming
                arguments are inconsistent, or the client is not streaming.
        """
        if (duration is None) == (max_samples is None):
            raise ValueError("observe() requires exactly one of duration or max_samples")
        if duration is not None and duration <= 0:
            raise ValueError(f"duration must be positive, got {duration}")
        if name is not None:
            name = validate_name(name)
        if catalog is not None and name is None:
            raise ValueError("observe() needs a name= to register a measurement in a catalogue")
        if name is not None and output is None:
            if directory is not None:
                output = Path(directory) / f"{name}{DATA_SUFFIX}"
            elif catalog is not None:
                output = catalog.path_for(name)

        with self._lock:
            if self._state is not ClientState.STREAMING:
                raise RFClientStateError(
                    f"observe() requires the STREAMING state, current state is {self._state}"
                )
            status = self._status_from(self._backend.fields())
            target_samples = (
                round(duration * status.sample_rate)
                if duration is not None
                else int(max_samples or 0)
            )
            if target_samples <= 0:
                raise ValueError("observe() resolved a non-positive sample target")

            started = utc_now()
            self._observation_counter += 1
            observation_id = name or (metadata.get("observation_id") if metadata else None)
            if observation_id is None:
                if output is not None:
                    observation_id = Path(output).stem
                else:
                    observation_id = f"obs-{self._observation_counter:03d}"
            extra: dict[str, Any] = {
                "target": self.target,
                "instrument": "rfclient",
                "observation_id": observation_id,
                **dict(metadata or {}),
            }
            logger.info(
                "observation started",
                extra={
                    "observation_id": observation_id,
                    "target_samples": target_samples,
                    "output": None if output is None else str(output),
                },
            )

            if isinstance(processor, str) and processor != BUILTIN_PROCESSOR:
                raise ValueError(
                    f"unknown processor {processor!r}: pass {BUILTIN_PROCESSOR!r} or a "
                    f"Processor object"
                )
            if processor is not None and not isinstance(processor, str):
                if output is not None or catalog is not None:
                    raise ValueError(
                        "a custom processor is responsible for its own output; "
                        "do not combine it with output=/name=/catalog="
                    )
                return processor.process(
                    self._bounded_blocks(target_samples, block_samples),
                    observation_id=observation_id,
                    progress=progress,
                )

            recorder: Recorder | None = None
            collected: list[NDArray[np.uint8]] = []
            if output is not None:
                recorder = Recorder(
                    output,
                    source=status.source,
                    sample_rate=status.sample_rate,
                    center_frequency=status.center_frequency,
                    gain=status.gain,
                    protocol_version=status.protocol_version,
                    start=started,
                    metadata=extra,
                    overwrite=overwrite,
                )

            received: SampleCount = 0
            attempts = 1
            waits = iter((restart or RestartPolicy(attempts=1)).delays())
            while True:
                try:
                    while received < target_samples:
                        request = int(min(block_samples, target_samples - received))
                        block = self.read(request)
                        received += block.nsamples
                        if recorder is not None:
                            recorder.write(block)
                        else:
                            collected.append(block.samples)
                        if journal is not None:
                            journal.advance(received)
                        if progress is not None:
                            elapsed = (utc_now() - started).total_seconds()
                            progress(
                                ObservationProgress(
                                    samples=received,
                                    target_samples=target_samples,
                                    elapsed=elapsed,
                                    fraction=min(1.0, received / target_samples),
                                )
                            )
                    break
                except BaseException as error:
                    if recorder is not None:
                        recorder.close()
                    policy = restart
                    if policy is None or not policy.should_retry(attempts):
                        if journal is not None:
                            journal.fail(error)
                        raise
                    pause = next(waits, 0.0)
                    logger.warning(
                        "acquisition interrupted, retrying",
                        extra={
                            "observation_id": observation_id,
                            "attempt": attempts,
                            "samples": received,
                            "error": str(error),
                        },
                    )
                    if pause:
                        time.sleep(pause)
                    self._backend.stop()
                    self._backend.start()
                    status = self._status_from(self._backend.fields())
                    if recorder is not None and output is not None:
                        # Continue the same payload: `resume=True` appends and
                        # takes the sample count from the bytes already on disk.
                        recorder = Recorder(
                            output,
                            source=status.source,
                            sample_rate=status.sample_rate,
                            center_frequency=status.center_frequency,
                            gain=status.gain,
                            protocol_version=status.protocol_version,
                            start=started,
                            metadata=extra,
                            resume=True,
                        )
                        received = recorder.metadata.sample_count
                    else:
                        collected.clear()
                        received = 0
                    attempts += 1
                    if journal is not None:
                        journal.retry(error=error)

            if journal is not None:
                journal.finish(samples=received)
            if recorder is not None:
                observation = recorder.close(stop=utc_now())
                if catalog is not None and name is not None:
                    catalog.register(name, observation, overwrite=overwrite)
                logger.info(
                    "observation finished",
                    extra={
                        "observation_id": observation_id,
                        "samples": observation.sample_count,
                        "path": str(observation.path) if observation.path else None,
                    },
                )
                return observation

            samples = np.concatenate(collected, axis=0)
            metadata_final = ObservationMetadata(
                source=status.source,
                sample_rate=status.sample_rate,
                center_frequency=status.center_frequency,
                start=started,
                stop=utc_now(),
                gain=status.gain,
                sample_count=int(samples.shape[0]),
                packet_loss=self._lost_packets,
                blocks=len(collected),
                protocol_version=status.protocol_version,
                extra=extra,
            )
            logger.info(
                "observation finished",
                extra={"observation_id": observation_id, "samples": int(samples.shape[0])},
            )
            return Observation.from_memory(metadata_final, samples)

    def _bounded_blocks(
        self,
        target_samples: SampleCount,
        block_samples: SampleCount,
    ) -> Iterator[StreamBlock]:
        """Yield blocks until ``target_samples`` complex samples have been read.

        Args:
            target_samples: Total number of complex samples to hand out.
            block_samples: Nominal number of samples per block.

        Yields:
            Consecutive blocks from the active stream.
        """
        received: SampleCount = 0
        while received < target_samples:
            request = int(min(block_samples, target_samples - received))
            block = self.read(request)
            received += block.nsamples
            yield block

    def __enter__(self) -> RFClient:
        """Connect and return the client."""
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Disconnect and release resources."""
        self.disconnect()

    def __repr__(self) -> str:
        """Return a concise, debuggable representation."""
        return f"RFClient(target={self.target!r}, state={self._state.value})"


__all__ = [
    "ClientState",
    "RFClient",
    "RFClientError",
    "RFClientStateError",
    "RFStatus",
]
