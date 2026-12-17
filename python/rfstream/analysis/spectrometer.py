"""FFT spectrometer: CU8 to waterfall, incrementally and without buffering IQ.

Pipeline::

    CU8 -> centre around zero -> complex IQ -> window -> FFT -> fftshift
        -> |FFT|^2 -> incremental integration -> xarray.Dataset

The implementation is streaming: samples are carried between blocks so no FFT
frame is ever lost at a block boundary, and integration keeps only one row in
memory.  This makes the same object usable on recorded files and, later, on a
live UDP stream.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .._version import __version__
from ..core import CU8, RFStream, StreamBlock
from ..observation import DEFAULT_BLOCK_SAMPLES, Observation
from ..types import Hertz, SampleCount, SampleRate, Seconds
from .cu8 import samples_to_complex
from .integration import IntegrationAccumulator, spectra_per_row
from .schema import AnalysisProgress, acquisition_attrs, spectrogram_dataset
from .windows import WINDOW_FUNCTIONS, available_windows, window_values

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

PowerScale: TypeAlias = Literal["relative", "psd"]
"""Power normalisation used for every channel."""

SpectrumSource: TypeAlias = Observation | RFStream | Iterable[StreamBlock] | str | Path
"""Anything the spectrometer can consume."""


@dataclass(slots=True)
class Spectrometer:
    """Turn raw CU8 blocks into a ``power(time, frequency)`` dataset.

    Args:
        nfft: FFT length in samples; also the number of frequency channels.
        window: Window function name, see :func:`available_windows`.
        integration: Integration time in seconds, or ``None`` for one row per
            FFT frame.
        overlap: Fractional overlap between consecutive frames, in ``[0, 1)``.
        remove_dc: Subtract the per-frame mean before windowing.  Disabled by
            default so the DC spike stays visible during commissioning.
        scale: ``"relative"`` for amplitude-normalised power (a constant input
            gives its mean square), or ``"psd"`` for power per hertz.
        block_samples: Nominal block size requested from stream sources.

    Raises:
        ValueError: If any parameter is out of range.

    Example:
        >>> spectrometer = Spectrometer(nfft=1024, integration=0.1)
        >>> waterfall = spectrometer.process(observation)
        >>> waterfall.power.dims
        ('time', 'frequency')
    """

    nfft: int = 4096
    window: str = "hann"
    integration: Seconds | None = 1.0
    overlap: float = 0.0
    remove_dc: bool = False
    scale: PowerScale = "relative"
    block_samples: SampleCount = DEFAULT_BLOCK_SAMPLES

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if self.nfft < 2:
            raise ValueError(f"nfft must be at least 2, got {self.nfft}")
        self.window = self.window.lower()
        if self.window not in WINDOW_FUNCTIONS:
            raise ValueError(
                f"unknown window {self.window!r}; available: {', '.join(available_windows())}"
            )
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {self.overlap}")
        if self.integration is not None and self.integration <= 0:
            raise ValueError(f"integration must be positive or None, got {self.integration}")
        if self.scale not in ("relative", "psd"):
            raise ValueError(f"scale must be 'relative' or 'psd', got {self.scale!r}")
        if self.block_samples <= 0:
            raise ValueError(f"block_samples must be positive, got {self.block_samples}")

    @property
    def hop_samples(self) -> int:
        """Distance between consecutive FFT frames, in samples."""
        return max(1, round(self.nfft * (1.0 - self.overlap)))

    def frequency_resolution(self, sample_rate: SampleRate) -> Hertz:
        """Return the channel width in hertz for a given sample rate.

        Args:
            sample_rate: Complex sample rate in samples per second.

        Returns:
            Channel width in hertz.
        """
        return sample_rate / self.nfft

    def window_values(self) -> NDArray[np.float64]:
        """Return the window samples.

        Returns:
            Array of ``nfft`` window coefficients.
        """
        return np.asarray(window_values(self.window, self.nfft), dtype=np.float64)

    def process(
        self,
        source: SpectrumSource,
        *,
        observation_id: str | None = None,
        progress: Callable[[AnalysisProgress], None] | None = None,
    ) -> xr.Dataset:
        """Process a source into a spectrogram dataset.

        Args:
            source: An :class:`~rfstream.observation.Observation`, an
                :class:`~rfstream.core.RFStream`, an iterable of
                :class:`~rfstream.core.StreamBlock`, or a path to a recorded
                observation.
            observation_id: Identifier stored in the dataset attributes;
                defaults to the one carried by the source.
            progress: Optional callback invoked once per consumed block.

        Returns:
            Dataset with ``power(time, frequency)``, an ``n_spectra`` variable
            and acquisition attributes.

        Raises:
            ValueError: If the source yields no complete FFT frame.
            TypeError: If the source type is unsupported.
        """
        blocks, total_samples, source_attrs = self._resolve(source)
        hop = self.hop_samples
        window_values = self.window_values()

        buffer: NDArray[np.uint8] = np.empty((0, 2), dtype=np.uint8)
        buffer_offset: SampleCount = 0
        next_offset: SampleCount = 0
        origin: SampleCount | None = None

        sample_rate: SampleRate | None = None
        center_frequency: Hertz | None = None
        frequencies: NDArray[np.float64] | None = None
        accumulator: IntegrationAccumulator | None = None
        normalisation = 0.0

        rows: list[NDArray[np.float64]] = []
        row_times: list[Seconds] = []
        row_samples: list[SampleCount] = []
        row_counts: list[int] = []
        pending_offset: SampleCount | None = None
        lost_total = 0
        blocks_seen = 0

        for block in blocks:
            blocks_seen += 1
            lost_total += block.lost_packets
            if origin is None:
                origin = block.sample_index
            if sample_rate is None:
                sample_rate = block.sample_rate
                center_frequency = block.center_frequency
                frequencies = self._frequency_axis(sample_rate, center_frequency)
                accumulator = IntegrationAccumulator(
                    spectra_per_row=spectra_per_row(sample_rate, hop, self.integration),
                    n_channels=self.nfft,
                )
                normalisation = self._normalisation(window_values, sample_rate)

            payload = block.samples
            if payload.shape[0] == 0:
                continue
            assert accumulator is not None
            assert sample_rate is not None
            assert origin is not None
            if buffer.shape[0] == 0:
                buffer = payload
                buffer_offset = next_offset
            else:
                buffer = np.concatenate((buffer, payload), axis=0)
            next_offset += int(payload.shape[0])

            n_frames = (
                0 if buffer.shape[0] < self.nfft else (buffer.shape[0] - self.nfft) // hop + 1
            )
            for frame in range(n_frames):
                start = frame * hop
                if accumulator.pending_spectra == 0:
                    pending_offset = buffer_offset + start
                spectrum = self._frame_power(buffer[start : start + self.nfft], window_values)
                row = accumulator.add(spectrum / normalisation)
                if row is not None:
                    assert pending_offset is not None  # set above for this frame
                    self._append_row(
                        row_power=row.power,
                        row_spectra=row.n_spectra,
                        offset=pending_offset,
                        origin=origin,
                        sample_rate=sample_rate,
                        rows=rows,
                        row_times=row_times,
                        row_samples=row_samples,
                        row_counts=row_counts,
                    )
                    pending_offset = None
            consumed = n_frames * hop
            buffer = buffer[consumed:]
            buffer_offset += consumed

            if progress is not None:
                progress(
                    AnalysisProgress(
                        samples=next_offset,
                        total_samples=total_samples,
                        blocks=blocks_seen,
                        fraction=(
                            None if not total_samples else min(1.0, next_offset / total_samples)
                        ),
                    )
                )

        if accumulator is None or sample_rate is None or frequencies is None:
            raise ValueError("source produced no complete FFT frame")
        if accumulator.pending_spectra:
            row = accumulator.flush()
            if row is not None:
                self._append_row(
                    row_power=row.power,
                    row_spectra=row.n_spectra,
                    offset=pending_offset if pending_offset is not None else buffer_offset,
                    origin=origin if origin is not None else 0,
                    sample_rate=sample_rate,
                    rows=rows,
                    row_times=row_times,
                    row_samples=row_samples,
                    row_counts=row_counts,
                )
        if not rows:
            raise ValueError("source produced no complete FFT frame")

        attrs = acquisition_attrs(
            sample_rate=sample_rate,
            center_frequency=center_frequency if center_frequency is not None else 0.0,
            extra={
                "nfft": self.nfft,
                "window": self.window,
                "overlap": self.overlap,
                "integration_time": self.integration,
                "integration_time_actual": accumulator.spectra_per_row * hop / sample_rate,
                "spectra_per_row": accumulator.spectra_per_row,
                "hop_samples": hop,
                "frequency_resolution": self.frequency_resolution(sample_rate),
                "scale": self.scale,
                "remove_dc": self.remove_dc,
                "format": CU8,
                "processing": "spectrometer",
                "software_version": __version__,
                "observation_id": observation_id or source_attrs.get("observation_id"),
                "source": source_attrs.get("source"),
                "protocol_version": source_attrs.get("protocol_version"),
                "lost_packets": lost_total,
                "samples_processed": next_offset,
                "discarded_samples": int(buffer.shape[0]),
                "blocks": blocks_seen,
            },
        )
        return spectrogram_dataset(
            np.vstack(rows),
            time=np.asarray(row_times),
            frequency=frequencies,
            sample=np.asarray(row_samples, dtype=np.int64),
            n_spectra=np.asarray(row_counts, dtype=np.int64),
            attrs=attrs,
        )

    def _resolve(
        self, source: SpectrumSource
    ) -> tuple[Iterator[StreamBlock], SampleCount | None, Mapping[str, Any]]:
        """Normalise a source into a block iterator plus metadata."""
        if isinstance(source, (str, Path)):
            observation = Observation.from_path(source)
            return (
                observation.iter_blocks(self.block_samples),
                observation.sample_count,
                _observation_attrs(observation),
            )
        if isinstance(source, Observation):
            return (
                source.iter_blocks(self.block_samples),
                source.sample_count,
                _observation_attrs(source),
            )
        if isinstance(source, RFStream):
            return source.iter_blocks(self.block_samples), None, {"source": type(source).__name__}
        if isinstance(source, Iterable):
            iterator = iter(source)
            return iterator, None, {"source": "blocks"}
        raise TypeError(f"unsupported spectrum source: {type(source).__name__}")

    def _frequency_axis(
        self, sample_rate: SampleRate, center_frequency: Hertz
    ) -> NDArray[np.float64]:
        """Return absolute sky frequencies in hertz for the FFT bins."""
        offsets = np.fft.fftshift(np.fft.fftfreq(self.nfft, d=1.0 / sample_rate))
        return np.asarray(offsets + center_frequency, dtype=np.float64)

    def _normalisation(self, window_values: NDArray[np.float64], sample_rate: SampleRate) -> float:
        """Return the divisor applied to raw FFT power."""
        if self.scale == "relative":
            return float(window_values.sum()) ** 2
        return sample_rate * float(window_values @ window_values)

    def _frame_power(
        self, frame: NDArray[np.uint8], window_values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the unnormalised power spectrum of one frame."""
        iq = samples_to_complex(frame)
        if self.remove_dc:
            iq = iq - iq.mean()
        transformed = np.fft.fftshift(np.fft.fft(iq * window_values))
        return np.asarray(np.abs(transformed) ** 2, dtype=np.float64)

    @staticmethod
    def _append_row(
        *,
        row_power: NDArray[np.float64],
        row_spectra: int,
        offset: SampleCount,
        origin: SampleCount,
        sample_rate: SampleRate,
        rows: list[NDArray[np.float64]],
        row_times: list[Seconds],
        row_samples: list[SampleCount],
        row_counts: list[int],
    ) -> None:
        """Record one integrated row and its time/sample provenance."""
        rows.append(row_power)
        row_times.append(offset / sample_rate)
        row_samples.append(origin + offset)
        row_counts.append(row_spectra)


def _observation_attrs(observation: Observation) -> dict[str, Any]:
    """Return the dataset attributes implied by an observation."""
    return {
        "observation_id": observation.metadata.extra.get("observation_id"),
        "source": observation.source,
        "protocol_version": observation.metadata.protocol_version,
        "packet_loss": observation.packet_loss,
        "gain": observation.gain,
        "start": observation.start.isoformat(),
    }
