"""Incremental FFT integration over a live complex IQ stream.

The batch :class:`~rfstream.analysis.spectrometer.Spectrometer` consumes
:class:`~rfstream.core.StreamBlock` objects and returns a whole dataset at once.
A live flow needs the opposite: hand over whatever samples just arrived and get
finished rows back immediately, each stamped with the wall-clock time at which it
completed.  This module is that streaming core.  It reuses the window,
normalisation and integration semantics of the batch spectrometer, so the two
paths produce comparable numbers, and it stays free of any GNU Radio dependency
so it can be tested on its own.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..types import Hertz, SampleCount, SampleRate, Seconds
from .integration import IntegrationAccumulator, spectra_per_row
from .windows import available_windows, window_values

PowerScale: TypeAlias = Literal["relative", "psd"]
"""Power normalisation used for every channel."""

DEFAULT_BLOCK_SAMPLES: Final[SampleCount] = 65_536
"""Default number of complex samples pushed to an integrator at once."""


@dataclass(frozen=True, slots=True)
class IntegratedSpectrum:
    """One finished integrated row.

    Attributes:
        power: Mean power per frequency channel.
        timestamp: UTC time at which the row completed, in seconds since the UNIX
            epoch.  This is what places a live row in absolute time.
        n_spectra: Number of FFT frames averaged into the row.
    """

    power: NDArray[np.float64]
    timestamp: float
    n_spectra: int


@dataclass(slots=True)
class IQIntegrator:
    """Turn a live stream of complex IQ into timestamped integrated rows.

    Samples arrive in arbitrary chunks; FFT frames are carried across chunk
    boundaries so no frame is lost, and only one partial row is ever held in
    memory.

    Args:
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Absolute frequency of the centre bin, in hertz.
        fft_size: FFT length in samples; also the number of channels.
        window: Window function name, see :func:`available_windows`.
        integration: Integration time in seconds per row, or ``None`` for one
            row per FFT frame.
        scale: ``"relative"`` for amplitude-normalised power, or ``"psd"`` for
            power per hertz.
        remove_dc: Subtract the per-frame mean before windowing.
        clock: Callable returning UTC seconds; injectable for deterministic
            tests.

    Raises:
        ValueError: If any parameter is out of range.

    Example:
        >>> integrator = IQIntegrator(sample_rate=1e6, fft_size=8, integration=None)
        >>> rows = integrator.push(np.ones(8, dtype=np.complex64))
        >>> len(rows)
        1
    """

    sample_rate: SampleRate
    center_frequency: Hertz = 0.0
    fft_size: int = 1024
    window: str = "hann"
    integration: Seconds | None = 1.0
    scale: PowerScale = "relative"
    remove_dc: bool = False
    clock: Callable[[], float] = time.time
    _frequency: NDArray[np.float64] = field(init=False, repr=False)
    _window: NDArray[np.float64] = field(init=False, repr=False)
    _normalisation: float = field(init=False, repr=False)
    _accumulator: IntegrationAccumulator = field(init=False, repr=False)
    _buffer: NDArray[np.complex128] = field(init=False, repr=False)
    _samples_seen: SampleCount = field(init=False, default=0, repr=False)

    def __post_init__(self) -> None:
        """Validate the configuration and allocate the streaming state."""
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.fft_size < 2:
            raise ValueError(f"fft_size must be at least 2, got {self.fft_size}")
        if self.window.lower() not in available_windows():
            raise ValueError(
                f"unknown window {self.window!r}; available: {', '.join(available_windows())}"
            )
        if self.integration is not None and self.integration <= 0:
            raise ValueError(f"integration must be positive or None, got {self.integration}")
        if self.scale not in ("relative", "psd"):
            raise ValueError(f"scale must be 'relative' or 'psd', got {self.scale!r}")
        if not callable(self.clock):
            raise ValueError("clock must be callable")

        self.window = self.window.lower()
        offsets = np.fft.fftshift(np.fft.fftfreq(self.fft_size, d=1.0 / self.sample_rate))
        self._frequency = np.asarray(offsets + self.center_frequency, dtype=np.float64)
        self._window = window_values(self.window, self.fft_size)
        if self.scale == "relative":
            self._normalisation = float(self._window.sum()) ** 2
        else:
            self._normalisation = self.sample_rate * float(self._window @ self._window)
        self._accumulator = IntegrationAccumulator(
            spectra_per_row=spectra_per_row(self.sample_rate, self.fft_size, self.integration),
            n_channels=self.fft_size,
        )
        self._buffer = np.empty(0, dtype=np.complex128)

    @property
    def frequency(self) -> NDArray[np.float64]:
        """Absolute frequency of every channel, in hertz."""
        return self._frequency

    @property
    def spectra_per_row(self) -> int:
        """Number of FFT frames averaged into one row."""
        return self._accumulator.spectra_per_row

    @property
    def pending_spectra(self) -> int:
        """Number of frames accumulated in the incomplete row."""
        return self._accumulator.pending_spectra

    @property
    def samples_seen(self) -> SampleCount:
        """Complex samples pushed so far."""
        return self._samples_seen

    @property
    def buffered_samples(self) -> SampleCount:
        """Samples held back because they did not complete an FFT frame."""
        return int(self._buffer.size)

    def push(self, samples: NDArray[np.complexfloating]) -> list[IntegratedSpectrum]:
        """Consume a chunk of complex samples.

        Args:
            samples: Complex IQ samples of any length.

        Returns:
            The rows completed by this chunk, in order; empty when the chunk did
            not finish a row.
        """
        data = np.asarray(samples).reshape(-1)
        if data.size == 0:
            return []
        self._samples_seen += int(data.size)
        block = np.concatenate((self._buffer, data)) if self._buffer.size else np.asarray(data)
        frames = self._complete_frames(block)
        rows: list[IntegratedSpectrum] = []
        for index in range(frames):
            start = index * self.fft_size
            spectrum = self._frame_power(block[start : start + self.fft_size])
            row = self._accumulator.add(spectrum)
            if row is not None:
                rows.append(
                    IntegratedSpectrum(
                        power=np.asarray(row.power, dtype=np.float64),
                        timestamp=float(self.clock()),
                        n_spectra=row.n_spectra,
                    )
                )
        self._buffer = np.array(block[frames * self.fft_size :], dtype=np.complex128, copy=True)
        return rows

    def flush(self) -> IntegratedSpectrum | None:
        """Emit the incomplete row, if any.

        Returns:
            The final row, or ``None`` when no frame is pending.
        """
        row = self._accumulator.flush()
        if row is None:
            return None
        return IntegratedSpectrum(
            power=np.asarray(row.power, dtype=np.float64),
            timestamp=float(self.clock()),
            n_spectra=row.n_spectra,
        )

    def reset(self) -> None:
        """Drop buffered samples and the partial row."""
        self._buffer = np.empty(0, dtype=np.complex128)
        self._accumulator = IntegrationAccumulator(
            spectra_per_row=self.spectra_per_row,
            n_channels=self.fft_size,
        )

    def _complete_frames(self, block: NDArray[np.complex128]) -> int:
        """Return how many whole FFT frames fit in ``block``."""
        if block.size < self.fft_size:
            return 0
        return (block.size - self.fft_size) // self.fft_size + 1

    def _frame_power(self, frame: NDArray[np.complex128]) -> NDArray[np.float64]:
        """Return the normalised power spectrum of one frame."""
        values = np.asarray(frame, dtype=np.complex128)
        if self.remove_dc:
            values = values - values.mean()
        transformed = np.fft.fftshift(np.fft.fft(values * self._window))
        return np.asarray(np.abs(transformed) ** 2 / self._normalisation, dtype=np.float64)
