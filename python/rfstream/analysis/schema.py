"""The xarray data model of the scientific layers.

Every dataset produced by rfstream is built here, so dimension names, coordinate
units and attribute keys stay consistent between acquisition, analysis and
visualisation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from ..types import Fraction, Hertz, SampleCount, SampleRate, Seconds

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

TIME_DIM: Final[str] = "time"
"""Name of the time dimension."""

FREQUENCY_DIM: Final[str] = "frequency"
"""Name of the frequency dimension."""

POWER_VAR: Final[str] = "power"
"""Name of the power variable in a spectrogram."""

RAW_POWER_VAR: Final[str] = "power_raw"
"""Name of the uncorrected spectrum variable."""

BASELINE_VAR: Final[str] = "baseline"
"""Name of the fitted baseline variable."""

CORRECTED_POWER_VAR: Final[str] = "power_corrected"
"""Name of the baseline-corrected spectrum variable."""

VELOCITY_COORD: Final[str] = "velocity"
"""Name of the radial velocity coordinate."""

SAMPLE_COORD: Final[str] = "sample"
"""Name of the absolute sample-index coordinate."""

TIMESTAMP_COORD: Final[str] = "timestamp"
"""Name of the absolute UTC timestamp coordinate, in seconds since the epoch."""

N_SPECTRA_VAR: Final[str] = "n_spectra"
"""Name of the auxiliary variable counting spectra per integrated row."""

MASKED_VAR: Final[str] = "masked"
"""Name of the boolean variable marking channels excluded from a baseline fit."""

TEMPERATURE_VAR: Final[str] = "temperature"
"""Name of the calibrated antenna temperature in kelvin."""


@dataclass(frozen=True, slots=True)
class AnalysisProgress:
    """Progress report emitted while a spectrometer processes a source.

    Attributes:
        samples: Complex samples consumed so far.
        total_samples: Total samples of the source, or ``None`` when unknown.
        blocks: Number of acquisition blocks consumed.
        fraction: Completed fraction in ``[0, 1]``, or ``None`` when unknown.
    """

    samples: SampleCount
    total_samples: SampleCount | None
    blocks: int
    fraction: Fraction | None


def _require_xarray() -> Any:
    """Import xarray lazily with an actionable error message."""
    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError("rfstream analysis requires: pip install rfstream[xarray]") from exc
    return xr


def spectrogram_dataset(
    power: NDArray[np.floating],
    *,
    time: NDArray[np.floating],
    frequency: NDArray[np.floating],
    sample: NDArray[np.integer] | None = None,
    n_spectra: NDArray[np.integer] | None = None,
    timestamp: NDArray[np.floating] | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Build the ``power(time, frequency)`` spectrogram contract.

    Args:
        power: Two-dimensional power array with shape ``(n_time, n_frequency)``.
        time: Seconds from the start of processing, one per row.
        frequency: Absolute frequency in hertz, one per channel.
        sample: Absolute sample index of the first sample of each row.
        n_spectra: Number of FFT spectra averaged into each row.
        timestamp: Absolute UTC time of each row, in seconds since the UNIX
            epoch.  This is the coordinate that makes a live acquisition
            placeable in absolute time; ``time`` is only relative.
        attrs: Additional dataset attributes.

    Returns:
        Dataset with dimension coordinates ``time`` (seconds) and ``frequency``
        (hertz).

    Raises:
        ValueError: If the shapes are inconsistent.
    """
    xr = _require_xarray()
    power = np.asarray(power, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    frequency = np.asarray(frequency, dtype=np.float64)
    if power.shape != (time.size, frequency.size):
        raise ValueError(
            f"power shape {power.shape} does not match time/frequency sizes "
            f"({time.size}, {frequency.size})"
        )

    variables: dict[str, Any] = {POWER_VAR: ((TIME_DIM, FREQUENCY_DIM), power)}
    coordinates: dict[str, Any] = {
        TIME_DIM: (TIME_DIM, time),
        FREQUENCY_DIM: (FREQUENCY_DIM, frequency),
    }
    if sample is not None:
        coordinates[SAMPLE_COORD] = (TIME_DIM, np.asarray(sample))
    if timestamp is not None:
        timestamp = np.asarray(timestamp, dtype=np.float64)
        if timestamp.shape != (time.size,):
            raise ValueError(
                f"timestamp shape {timestamp.shape} does not match time size {time.size}"
            )
        coordinates[TIMESTAMP_COORD] = (TIME_DIM, timestamp)
    if n_spectra is not None:
        variables[N_SPECTRA_VAR] = (TIME_DIM, np.asarray(n_spectra))

    dataset = xr.Dataset(
        data_vars=variables,
        coords=coordinates,
        attrs=dict(attrs or {}),
    )
    dataset[TIME_DIM].attrs["units"] = "s from start of processing"
    dataset[TIME_DIM].attrs["long_name"] = "integration time"
    dataset[FREQUENCY_DIM].attrs["units"] = "Hz"
    dataset[FREQUENCY_DIM].attrs["long_name"] = "sky frequency"
    if timestamp is not None:
        dataset[TIMESTAMP_COORD].attrs["units"] = "s since 1970-01-01T00:00:00Z"
        dataset[TIMESTAMP_COORD].attrs["long_name"] = "absolute UTC time"
    return dataset


def spectrum_dataset(
    power_raw: NDArray[np.floating],
    *,
    frequency: NDArray[np.floating],
    baseline: NDArray[np.floating] | None = None,
    corrected: NDArray[np.floating] | None = None,
    masked: NDArray[np.bool_] | None = None,
    temperature: NDArray[np.floating] | None = None,
    velocity: NDArray[np.floating] | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Build the integrated spectrum contract.

    The dataset always keeps the raw power alongside any derived products, so a
    baseline is never applied destructively.

    Args:
        power_raw: Uncorrected power per channel.
        frequency: Absolute frequency in hertz, one per channel.
        baseline: Fitted baseline per channel, when available.
        corrected: Baseline-corrected power per channel, when available.
        masked: Boolean flags, ``True`` for channels excluded from the fit.
        temperature: Calibrated antenna temperature in kelvin, when a hot/cold
            reference allowed an absolute calibration.
        velocity: Optional radial velocity coordinate in km/s.
        attrs: Additional dataset attributes.

    Returns:
        Dataset with dimension ``frequency`` and unit-annotated coordinates.

    Raises:
        ValueError: If the arrays have inconsistent shapes.
    """
    xr = _require_xarray()
    power_raw = np.asarray(power_raw, dtype=np.float64)
    frequency = np.asarray(frequency, dtype=np.float64)
    if power_raw.shape != frequency.shape:
        raise ValueError(
            f"power_raw shape {power_raw.shape} does not match frequency size {frequency.size}"
        )

    variables: dict[str, Any] = {RAW_POWER_VAR: (FREQUENCY_DIM, power_raw)}
    for name, values in (
        (BASELINE_VAR, baseline),
        (CORRECTED_POWER_VAR, corrected),
        (MASKED_VAR, masked),
        (TEMPERATURE_VAR, temperature),
    ):
        if values is not None:
            array = np.asarray(values)
            if array.shape != frequency.shape:
                raise ValueError(
                    f"{name} shape {array.shape} does not match frequency size {frequency.size}"
                )
            variables[name] = (FREQUENCY_DIM, array)

    coordinates: dict[str, Any] = {FREQUENCY_DIM: (FREQUENCY_DIM, frequency)}
    if velocity is not None:
        velocity = np.asarray(velocity, dtype=np.float64)
        if velocity.shape != frequency.shape:
            raise ValueError(
                f"velocity shape {velocity.shape} does not match frequency size {frequency.size}"
            )
        coordinates[VELOCITY_COORD] = (FREQUENCY_DIM, velocity)

    dataset = xr.Dataset(
        data_vars=variables,
        coords=coordinates,
        attrs=dict(attrs or {}),
    )
    dataset[FREQUENCY_DIM].attrs["units"] = "Hz"
    dataset[FREQUENCY_DIM].attrs["long_name"] = "sky frequency"
    if velocity is not None:
        dataset[VELOCITY_COORD].attrs["units"] = "km/s"
        dataset[VELOCITY_COORD].attrs["long_name"] = "radial velocity"
    return dataset


def acquisition_attrs(
    *,
    sample_rate: SampleRate,
    center_frequency: Hertz,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the acquisition attributes required on every scientific dataset.

    Args:
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        extra: Additional attributes merged on top.

    Returns:
        Attribute mapping suitable for :func:`spectrogram_dataset`.
    """
    attrs: dict[str, Any] = {
        "sample_rate": sample_rate,
        "center_frequency": center_frequency,
    }
    attrs.update(extra or {})
    return attrs


def integration_time_seconds(
    *,
    n_spectra: int,
    hop_samples: int,
    sample_rate: SampleRate,
) -> Seconds:
    """Return the wall-clock duration covered by ``n_spectra`` FFT frames.

    Args:
        n_spectra: Number of averaged spectra.
        hop_samples: Distance between consecutive frames in samples.
        sample_rate: Complex sample rate in samples per second.

    Returns:
        Duration in seconds.
    """
    return n_spectra * hop_samples / sample_rate
