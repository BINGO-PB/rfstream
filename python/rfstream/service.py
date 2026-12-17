"""Background observation control with bounded queues and xarray snapshots.

Only the worker touches the client. Commands return futures; a UI polls events
and spectra on its own thread. No GUI library or raw IQ crosses this boundary.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from .analysis.cu8 import samples_to_complex
from .analysis.live import IntegratedSpectrum, IQIntegrator
from .analysis.schema import spectrogram_dataset
from .client import ClientState, RFClient, RFClientStateError, RFStatus

if TYPE_CHECKING:
    import xarray as xr


@dataclass(frozen=True, slots=True)
class ObservationSettings:
    """Device and FFT settings applied together while acquisition is stopped."""

    center_frequency: float = 1_419_905_751.0
    sample_rate: float = 2.4e6
    gain: float | Literal["auto"] = 40.0
    fft_size: int = 4096
    integration: float = 1.0
    window: str = "hann"
    remove_dc: bool = False

    def __post_init__(self) -> None:
        """Reject invalid settings before sending anything to the hardware."""
        for name in ("center_frequency", "sample_rate", "integration"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.gain != "auto" and (not math.isfinite(self.gain) or self.gain < 0):
            raise ValueError("gain must be finite and non-negative or 'auto'")
        if isinstance(self.fft_size, bool) or not isinstance(self.fft_size, int):
            raise ValueError("fft_size must be an integer")
        self.integrator()

    def integrator(self) -> IQIntegrator:
        """Create a fresh incremental integrator using these settings."""
        return IQIntegrator(
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            fft_size=self.fft_size,
            integration=self.integration,
            window=self.window,
            remove_dc=self.remove_dc,
        )


@dataclass(frozen=True, slots=True)
class ObservationEvent:
    """Worker event; command futures remain authoritative if events overflow."""

    kind: Literal["state", "error", "gap", "closed"]
    status: RFStatus | None = None
    message: str = ""


BLOCK_SECONDS: Final[float] = 0.05
"""Length of one read request, in seconds, for backends that honour the count."""

MAX_BLOCK_SAMPLES: Final[int] = 65_536
"""Ceiling of one read request, so a fast radio does not ask for a huge buffer."""


def request_samples(source: str, sample_rate: float) -> int:
    """Return how many samples to ask the client for on each read.

    The daemon (``udp``) streams datagrams: one request already returns one
    whole datagram, so asking for more only adds latency.  Every other backend
    honours the count, and asking for a single sample there (the old behaviour)
    makes a real radio deliver ~2.4 million reads per second — no integration
    ever completes.

    Args:
        source: Backend kind, as reported by ``RFClient.source``.
        sample_rate: Configured sample rate in samples per second.

    Returns:
        The number of samples to request, at least 1.
    """
    if source == "udp":
        return 1
    wanted = int(max(1.0, float(sample_rate)) * BLOCK_SECONDS)
    return max(1, min(MAX_BLOCK_SAMPLES, wanted))


@dataclass(frozen=True, slots=True)
class _Command:
    name: str
    settings: ObservationSettings | None
    future: Future[RFStatus | None]


class ObservationService:
    """Own one client on a worker and publish bounded live waterfall snapshots.

    Args:
        target: Fake URI or daemon host.
        client_factory: Optional factory, called on the worker. Injected remote
            clients must use finite control and stream timeouts, and read() must
            return or raise within a bounded time.
        history_rows: Maximum integrated rows retained in each snapshot.
        publish_hz: Maximum snapshot publication rate, from 1 to 10 Hz.
        queue_size: Command and event queue capacity. Commands fail immediately
            with queue.Full when full. Old events/snapshots yield to newer ones.

    Example:
        >>> with ObservationService() as service:
        ...     service.configure(ObservationSettings()).result(timeout=2)
        ...     service.start().result(timeout=2)
        ...     waterfall = service.spectra.get(timeout=3)
        ...     service.stop().result(timeout=2)

    Notes:
        stop() drops unfinished integrations; it never fabricates a full row.
        Packets lost inside a block make its contiguity unknown: that block is
        discarded and the integrator is reset. Sample-index gaps also reset it.
        Snapshots are for display, not an archive; slow consumers lose updates.
    """

    def __init__(
        self,
        target: str = "fake://",
        *,
        client_factory: Callable[[], RFClient] | None = None,
        history_rows: int = 300,
        publish_hz: float = 5.0,
        queue_size: int = 64,
    ) -> None:
        """Allocate queues and start the idle worker without connecting."""
        if history_rows < 1 or queue_size < 1:
            raise ValueError("history_rows and queue_size must be positive")
        if not math.isfinite(publish_hz) or not 1 <= publish_hz <= 10:
            raise ValueError("publish_hz must be between 1 and 10")
        self.events: queue.Queue[ObservationEvent] = queue.Queue(maxsize=queue_size)
        self.spectra: queue.Queue[xr.Dataset] = queue.Queue(maxsize=2)
        self._commands: queue.Queue[_Command] = queue.Queue(maxsize=queue_size)
        self._factory = client_factory or (
            lambda: RFClient(target, timeout=0.5, stream_timeout=0.1)
        )
        self._closing = threading.Event()
        self._submission_lock = threading.Lock()
        self._client: RFClient | None = None
        self._status: RFStatus | None = None
        self._settings: ObservationSettings | None = None
        self._integrator: IQIntegrator | None = None
        self._rows: deque[tuple[int, IntegratedSpectrum]] = deque(maxlen=history_rows)
        self._expected_sample: int | None = None
        self._origin_sample: int | None = None
        self._row_sample = 0
        self._discarded_samples = 0
        self._dirty = False
        self._interval = 1.0 / publish_hz
        self._published = 0.0
        self._deadline = 0.0
        self._session = 0
        self._thread = threading.Thread(
            target=self._run, name="rfstream-observation", daemon=True
        )
        self._thread.start()

    def connect(self) -> Future[RFStatus | None]:
        """Queue connection and return its acknowledgement future."""
        return self._submit("connect")

    def configure(self, settings: ObservationSettings) -> Future[RFStatus | None]:
        """Queue device and processing settings; forbidden while streaming."""
        return self._submit("configure", settings)

    def start(self) -> Future[RFStatus | None]:
        """Queue a fresh observation, clearing previous display data."""
        return self._submit("start")

    def stop(self) -> Future[RFStatus | None]:
        """Queue an idempotent stop without waiting on the caller's thread."""
        return self._submit("stop")

    def disconnect(self) -> Future[RFStatus | None]:
        """Queue stop and client resource release."""
        return self._submit("disconnect")

    def close(self, timeout: float = 2.0) -> None:
        """Stop the worker and release resources, or raise on a bounded timeout.

        Call from application/session teardown, not the worker thread. Pending
        commands fail instead of waiting forever. Repeated calls are safe.
        """
        with self._submission_lock:
            self._closing.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("observation worker did not close before timeout")

    def __enter__(self) -> ObservationService:
        """Return the running service."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the worker on context exit."""
        self.close()

    def _submit(
        self, name: str, settings: ObservationSettings | None = None
    ) -> Future[RFStatus | None]:
        future: Future[RFStatus | None] = Future()
        with self._submission_lock:
            if self._closing.is_set():
                raise RuntimeError("observation service is closed")
            self._commands.put_nowait(_Command(name, settings, future))
        return future

    @staticmethod
    def _offer(channel: queue.Queue[Any], value: Any) -> None:
        """Keep the newest value without ever blocking acquisition."""
        try:
            channel.put_nowait(value)
        except queue.Full:
            with suppress(queue.Empty):
                channel.get_nowait()
            channel.put_nowait(value)

    def _event(
        self, kind: Literal["state", "error", "gap", "closed"], message: str = ""
    ) -> None:
        self._offer(self.events, ObservationEvent(kind, self._status, message))

    def _run(self) -> None:
        try:
            while not self._closing.is_set():
                # Um daemon (``rfstreamd``) entrega amostras desde o connect,
                # mas o integrador só existe depois do ``start()``. Ler antes
                # disso levantava AssertionError, o ``_fail`` zerava
                # ``_settings`` e o ``start()`` seguinte falhava com
                # "configure() before start()".
                streaming = (
                    self._status is not None
                    and self._status.streaming
                    and self._integrator is not None
                )
                delay = (
                    max(0.0, self._deadline - time.monotonic()) if streaming else 0.05
                )
                try:
                    command = self._commands.get(timeout=min(delay, 0.05))
                except queue.Empty:
                    if streaming and time.monotonic() >= self._deadline:
                        self._read()
                else:
                    self._execute(command)
        finally:
            self._closing.set()
            if self._client is not None:
                try:
                    self._client.disconnect()
                    self._status = self._client.status()
                except Exception as exc:
                    self._event("error", str(exc))
            with self._submission_lock:
                while not self._commands.empty():
                    command = self._commands.get_nowait()
                    if command.future.set_running_or_notify_cancel():
                        command.future.set_exception(
                            RuntimeError("observation service is closed")
                        )
            self._event("closed")

    def _execute(self, command: _Command) -> None:
        if not command.future.set_running_or_notify_cancel():
            return
        try:
            if self._client is None:
                self._client = self._factory()
            client = self._client
            if command.name == "configure":
                assert command.settings is not None
                settings = command.settings
                self._status = client.configure(
                    center_frequency=settings.center_frequency,
                    sample_rate=settings.sample_rate,
                    gain=settings.gain,
                )
                self._settings = replace(
                    settings,
                    sample_rate=self._status.sample_rate,
                    center_frequency=self._status.center_frequency,
                    gain=self._status.gain
                    if self._status.gain is not None
                    else settings.gain,
                )
            elif command.name == "start":
                if self._settings is None:
                    raise RFClientStateError("configure() before start()")
                # Resolve optional xarray before starting the hardware.
                spectrogram_dataset(
                    np.empty((0, 0)), time=np.empty(0), frequency=np.empty(0)
                )
                integrator = self._settings.integrator()
                self._status = client.start()
                self._integrator = integrator
                self._rows.clear()
                while True:
                    try:
                        self.spectra.get_nowait()
                    except queue.Empty:
                        break
                self._expected_sample = None
                self._origin_sample = None
                self._discarded_samples = 0
                self._dirty = False
                self._session += 1
                self._published = 0.0
                self._deadline = time.monotonic()
            elif command.name == "stop":
                if client.state is ClientState.STREAMING:
                    self._status = client.stop()
                else:
                    self._status = client.status()
                self._integrator = None
            elif command.name == "disconnect":
                client.disconnect()
                self._status = client.status()
                self._integrator = None
            else:
                self._status = client.connect()
            self._event("state")
            command.future.set_result(self._status)
        except Exception as exc:
            if isinstance(exc, RFClientStateError):
                self._event("error", f"{command.name}: {exc}")
            else:
                # A hardware command may take effect before its reply fails.
                # Release the backend rather than leave an unacknowledged run.
                self._fail(f"{command.name}: {exc}")
            command.future.set_exception(exc)

    def _read(self) -> None:
        try:
            assert self._client is not None
            assert self._status is not None
            assert self._integrator is not None
            settings = self._settings
            assert settings is not None
            # O daemon entrega datagramas, então um pedido já devolve um pacote
            # inteiro: pedir mais só somaria latência. Os outros backends
            # (fake, arquivo, USRP) respeitam a contagem, e pedir 1 amostra por
            # leitura num rádio real nunca fecha uma integração.
            request = request_samples(self._status.source, settings.sample_rate)
            block = self._client.read(request)
            if (block.sample_rate, block.center_frequency) != (
                self._status.sample_rate,
                self._status.center_frequency,
            ):
                raise ValueError("stream frequency/rate changed during observation")
            self._status = replace(
                self._status,
                samples_received=self._status.samples_received + block.nsamples,
                lost_packets=self._status.lost_packets + block.lost_packets,
            )
            gap = (
                self._expected_sample is not None
                and block.sample_index != self._expected_sample
            )
            if (
                self._expected_sample is not None
                and block.sample_index < self._expected_sample
            ):
                raise ValueError("sample index moved backwards during observation")
            if gap or block.lost_packets:
                self._discarded_samples += (
                    self._integrator.pending_spectra * settings.fft_size
                    + self._integrator.buffered_samples
                )
                self._integrator = settings.integrator()
                self._row_sample = block.sample_index
                self._event(
                    "gap", "sample discontinuity; unfinished integration discarded"
                )
            if self._expected_sample is None:
                self._row_sample = block.sample_index
                self._origin_sample = block.sample_index
            self._expected_sample = block.sample_index + block.nsamples
            if block.lost_packets:
                self._discarded_samples += block.nsamples
                self._row_sample = self._expected_sample
            else:
                for row in self._integrator.push(samples_to_complex(block.samples)):
                    self._rows.append((self._row_sample, row))
                    self._row_sample += row.n_spectra * settings.fft_size
                    self._dirty = True
            now = time.monotonic()
            if self._status.source == "fake":
                self._deadline = max(self._deadline + block.duration, now)
            if self._dirty and now - self._published >= self._interval:
                self._publish()
                self._published = now
                self._dirty = False
        except Exception as exc:
            # A timeout can occur after UDPStream consumed part of a block.
            # End this run rather than splice unseen losses into an integration.
            self._fail(f"acquisition: {exc}")

    def _fail(self, message: str) -> None:
        """Release a failed run and require explicit configuration to recover."""
        if self._client is not None:
            try:
                self._client.disconnect()
                self._status = self._client.status()
            except Exception as cleanup_error:
                self._event("error", f"cleanup: {cleanup_error}")
                if self._status is not None:
                    self._status = replace(self._status, streaming=False)
        self._settings = None
        self._integrator = None
        self._event("error", message)

    def _publish(self) -> None:
        assert self._integrator is not None
        assert self._settings is not None
        assert self._status is not None
        assert self._origin_sample is not None
        samples = np.array([sample for sample, _ in self._rows], dtype=np.int64)
        dataset = spectrogram_dataset(
            np.vstack([row.power for _, row in self._rows]),
            time=(samples - self._origin_sample) / self._status.sample_rate,
            frequency=self._integrator.frequency.copy(),
            sample=samples,
            n_spectra=np.array([row.n_spectra for _, row in self._rows]),
            timestamp=np.array([row.timestamp for _, row in self._rows]),
            attrs={
                "sample_rate": self._status.sample_rate,
                "center_frequency": self._status.center_frequency,
                "gain": self._status.gain,
                "source": self._status.source,
                "nfft": self._settings.fft_size,
                "integration_time": self._settings.integration,
                "window": self._settings.window,
                "session": self._session,
                "samples_received": self._status.samples_received,
                "lost_packets": self._status.lost_packets,
                "discarded_samples": self._discarded_samples,
            },
        )
        self._offer(self.spectra, dataset)
        self._event("state")
