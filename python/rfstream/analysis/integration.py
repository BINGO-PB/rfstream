"""Incremental time integration of spectra.

Integration never buffers the whole observation: spectra are averaged into rows
as they arrive, which keeps memory proportional to one row instead of the
observation length.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..types import SampleRate, Seconds

Spectrum = NDArray[np.floating]
"""A single spectrum, one value per frequency channel."""


@dataclass(frozen=True, slots=True)
class IntegrationRow:
    """One integrated row of a spectrogram.

    Attributes:
        power: Mean power per frequency channel.
        n_spectra: Number of spectra averaged into the row.
    """

    power: NDArray[np.float64]
    n_spectra: int


def spectra_per_row(
    sample_rate: SampleRate,
    hop_samples: int,
    integration: Seconds | None,
) -> int:
    """Return how many FFT spectra make up one integrated row.

    Args:
        sample_rate: Complex sample rate in samples per second.
        hop_samples: Distance between consecutive FFT frames in samples.
        integration: Requested integration time in seconds, or ``None`` for one
            row per spectrum.

    Returns:
        Number of spectra per row, at least one.

    Raises:
        ValueError: If the sample rate or hop is not positive.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if hop_samples <= 0:
        raise ValueError(f"hop_samples must be positive, got {hop_samples}")
    if integration is None:
        return 1
    if integration <= 0:
        raise ValueError(f"integration must be positive, got {integration}")
    return max(1, round(integration * sample_rate / hop_samples))


@dataclass(slots=True)
class IntegrationAccumulator:
    """Accumulate spectra and emit mean rows at a fixed cadence.

    Args:
        spectra_per_row: Number of spectra to average into one row.
        n_channels: Number of frequency channels per spectrum.

    Example:
        >>> accumulator = IntegrationAccumulator(spectra_per_row=2, n_channels=4)
        >>> accumulator.add(np.ones(4)) is None
        True
        >>> accumulator.add(np.full(4, 3.0)).power
        array([2., 2., 2., 2.])
    """

    spectra_per_row: int
    n_channels: int
    completed_rows: int = field(init=False, default=0)
    _total: NDArray[np.float64] = field(init=False, repr=False)
    _count: int = field(init=False, default=0, repr=False)

    def __post_init__(self) -> None:
        """Validate the configuration and allocate the accumulator."""
        if self.spectra_per_row <= 0:
            raise ValueError(f"spectra_per_row must be positive, got {self.spectra_per_row}")
        if self.n_channels <= 0:
            raise ValueError(f"n_channels must be positive, got {self.n_channels}")
        self._total = np.zeros(self.n_channels, dtype=np.float64)

    @property
    def pending_spectra(self) -> int:
        """Number of spectra accumulated in the current, incomplete row."""
        return self._count

    def add(self, spectrum: Spectrum) -> IntegrationRow | None:
        """Add one spectrum.

        Args:
            spectrum: Power values, one per channel.

        Returns:
            The completed row, or ``None`` while the row is still filling.

        Raises:
            ValueError: If the spectrum shape does not match ``n_channels``.
        """
        if spectrum.shape != (self.n_channels,):
            raise ValueError(f"spectrum must have shape ({self.n_channels},), got {spectrum.shape}")
        self._total += spectrum
        self._count += 1
        if self._count < self.spectra_per_row:
            return None
        row = self._take()
        self.completed_rows += 1
        return row

    def flush(self) -> IntegrationRow | None:
        """Return the final, possibly partial, row.

        Returns:
            The partial row, or ``None`` when nothing is pending.
        """
        return self._take() if self._count else None

    def _take(self) -> IntegrationRow:
        """Average and reset the pending spectra."""
        row = IntegrationRow(power=self._total / self._count, n_spectra=self._count)
        self._total = np.zeros(self.n_channels, dtype=np.float64)
        self._count = 0
        return row


SpectrumLike = Spectrum | IntegrationRow
"""Accepted spectrum inputs for helpers that tolerate both forms."""
