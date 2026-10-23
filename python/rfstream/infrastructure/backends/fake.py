"""Fake source: complex white noise plus a Gaussian spectral line.

The fake is a transport and pipeline simulator, not a physical sky model.  It
produces the same CU8 representation as the RTL-SDR so that everything
downstream (UDP, recording, FFT, baseline, HI analysis) can be developed and
tested without hardware.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...core import CU8, RFStream, StreamBlock
from ...domain.defaults import DEFAULT_GAIN
from ...domain.errors import RFClientError, RFClientStateError
from ...types import GainSetting, Hertz, SampleCount, SampleRate, Seconds

DEFAULT_SAMPLE_RATE: SampleRate = 2.4e6
"""Default fake sample rate in samples per second."""

DEFAULT_CENTER_FREQUENCY: Hertz = 1_420_000_000.0
"""Default fake centre frequency in hertz."""

DEFAULT_SIGNAL_FREQUENCY: Hertz = 1_420_405_750.0
"""Default spectral line frequency in hertz."""

DEFAULT_SIGNAL_FWHM: Hertz = 50e3
"""Default spectral line full width at half maximum in hertz."""

CU8_MIDPOINT: float = 127.5
"""Quantisation midpoint of the unsigned 8-bit representation."""

CU8_PEAK: float = 110.0
"""Conservative peak amplitude used to avoid ADC clipping."""


class FakeStream(RFStream):
    """Deterministic fake acquisition source.

    Args:
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Centre frequency in hertz.
        signal_frequency: Absolute frequency of the Gaussian line in hertz.
        signal_fwhm: Full width at half maximum of the line in hertz.
        signal_amplitude: Peak spectral power of the line.
        noise_amplitude: Amplitude of the white noise floor.
        seed: Optional seed for the internal random generator.

    Example:
        >>> with FakeStream(seed=1) as stream:
        ...     block = stream.read(4096)
    """

    def __init__(
        self,
        sample_rate: SampleRate = DEFAULT_SAMPLE_RATE,
        center_frequency: Hertz = DEFAULT_CENTER_FREQUENCY,
        signal_frequency: Hertz = DEFAULT_SIGNAL_FREQUENCY,
        signal_fwhm: Hertz = DEFAULT_SIGNAL_FWHM,
        signal_amplitude: float = 1.0,
        noise_amplitude: float = 1.0,
        seed: int | None = None,
    ) -> None:
        """Initialise the fake source."""
        self.sample_rate = float(sample_rate)
        self.center_frequency = float(center_frequency)
        self.signal_frequency = float(signal_frequency)
        self.signal_fwhm = float(signal_fwhm)
        self.signal_amplitude = float(signal_amplitude)
        self.noise_amplitude = float(noise_amplitude)
        self.rng = np.random.default_rng(seed)
        self.sample_index: SampleCount = 0
        self.running = False

    def start(self) -> None:
        """Start the fake stream."""
        self.running = True

    def stop(self) -> None:
        """Stop the fake stream."""
        self.running = False

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Generate a block of fake CU8 samples.

        Args:
            nsamples: Number of complex samples to generate.

        Returns:
            A block of CU8 samples with the Gaussian line in place.

        Raises:
            RuntimeError: If the stream was not started.
            ValueError: If ``nsamples`` is not positive.
        """
        if not self.running:
            raise RuntimeError("stream is not active")
        if nsamples <= 0:
            raise ValueError(f"nsamples must be positive, got {nsamples}")

        n = int(nsamples)
        frequencies = np.fft.fftfreq(n, d=1.0 / self.sample_rate)
        offset = self.signal_frequency - self.center_frequency
        sigma = self.signal_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        # Random complex spectrum weighted by the square root of the target PSD
        # yields the requested expected spectral power distribution.
        gaussian_psd = self.signal_amplitude * np.exp(-0.5 * ((frequencies - offset) / sigma) ** 2)
        coefficients = (self.rng.normal(size=n) + 1j * self.rng.normal(size=n)) / np.sqrt(2.0)
        signal = np.fft.ifft(coefficients * np.sqrt(gaussian_psd) * np.sqrt(n))

        noise = (
            self.noise_amplitude
            * (self.rng.normal(size=n) + 1j * self.rng.normal(size=n))
            / np.sqrt(2.0)
        )

        waveform = noise + signal
        block = StreamBlock(
            samples=_quantise_cu8(waveform),
            sample_index=self.sample_index,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            metadata={"source": "fake", "format": "CU8"},
        )
        self.sample_index += n
        return block


def _quantise_cu8(waveform: NDArray[np.complexfloating[Any, Any]]) -> NDArray[np.uint8]:
    """Quantise a complex waveform to interleaved CU8.

    Args:
        waveform: Complex samples to quantise.

    Returns:
        Array of shape ``(N, 2)`` and dtype ``uint8``.

    Notes:
        The scaling is per block and conservative, mirroring how an RTL-SDR
        fills its 8-bit range without clipping.
    """
    peak = max(
        float(np.max(np.abs(waveform.real))),
        float(np.max(np.abs(waveform.imag))),
        1e-12,
    )
    scale = CU8_PEAK / peak
    in_phase = np.clip(np.rint(CU8_MIDPOINT + scale * waveform.real), 0, 255).astype(np.uint8)
    quadrature = np.clip(np.rint(CU8_MIDPOINT + scale * waveform.imag), 0, 255).astype(np.uint8)
    iq: NDArray[np.uint8] = np.empty((waveform.shape[0], 2), dtype=np.uint8)
    iq[:, 0] = in_phase
    iq[:, 1] = quadrature
    return iq


DEFAULT_SIGNAL_DURATION: Seconds = 1.0
"""Convenience duration used by examples when describing the fake line."""


@dataclass(slots=True)
class FakeBackend:
    """In-process backend reproducing the daemon behaviour without sockets.

    It is the reference implementation of :class:`rfstream.domain.backends.Backend`:
    settings live on the object, ``start()`` creates a fresh stream, and the
    status mapping has the same shape the daemon reports.
    """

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
        options.setdefault("signal_frequency", DEFAULT_SIGNAL_FREQUENCY)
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
