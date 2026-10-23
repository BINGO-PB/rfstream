"""Baseline estimation and non-destructive removal.

A baseline is a *scientific* operation, so it is never applied in place: the
dataset keeps ``power_raw``, ``baseline`` and ``power_corrected`` side by side,
plus the channel mask used for the fit.  This makes it possible to judge whether
astronomical structure was removed together with the instrumental baseline.

The available models cover three different physical situations:

* ``polynomial`` / ``median`` — a smooth instrumental response when the emission
  lines are masked out;
* ``arpls`` — asymmetric reweighted penalised least squares (Baek et al. 2015),
  which follows the *lower envelope* of the spectrum and therefore removes
  emission peaks without being told where they are;
* ``cold`` — an instrumental reference measured on a calibration load, scaled and
  subtracted, optionally turning the result into an absolute antenna temperature
  through a hot/cold (Y-factor) calibration.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..types import Degree, FrequencyInterval, Hertz
from .schema import (
    POWER_VAR,
    RAW_POWER_VAR,
    VELOCITY_COORD,
    spectrum_dataset,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

BaselineMethod: TypeAlias = Literal["polynomial", "median", "arpls", "cold", "none"]
"""Supported baseline models."""

DEFAULT_MEDIAN_WINDOW: Final[int] = 65
"""Default odd window length for the median baseline, in channels."""

DEFAULT_ARPLS_LAMBDA: Final[float] = 1e5
"""Default ARPLS smoothness penalty, applied to the median-normalised spectrum.

Two effects fix the order of magnitude.  The penalty is an absolute term added
to a weighted data-fidelity term, so ``lam`` is only comparable between spectra
of a similar scale (``arpls_baseline`` divides by the median to remove that
dependence).  On top of that, the second-difference penalty grows like the fourth
power of the number of channels, so a 4096-channel spectrum needs a much smaller
penalty than the ~1000-channel spectra of the original paper.

``lam`` must be large enough for the first, unweighted fit to come out smoother
than the line: otherwise there are no positive residuals to reweight away and the
baseline simply follows the line.  It must also be small enough to follow the
instrumental bandpass.  Measured on synthetic 4096-channel spectra::

    case                                 lam=1e4   lam=1e5   lam=1e6
    parabolic bandpass + 300 kHz line      47 %      83 %     100 %   line kept
    curved bandpass + 50 kHz HI line      100 %     100 %     104 %   line kept
    bandpass span kept (parabolic case)    90 %      88 %      86 %
    bandpass span kept (curved case)      100 %     100 %      68 %

``1e5`` is the point that satisfies both.  A line whose width approaches that of
the bandpass ripple cannot be separated by any stiffness: that is a limit of the
method, not of the default.
"""

DEFAULT_ARPLS_RATIO: Final[float] = 1e-3
"""Default ARPLS relative weight-change stopping criterion."""

DEFAULT_ARPLS_ITERATIONS: Final[int] = 20
"""Default maximum number of ARPLS reweighting iterations."""

ReferenceLike: TypeAlias = Any
"""A reference measurement: an xarray object, a registered name or a path."""


def channel_mask(
    frequency: NDArray[np.floating] | Sequence[float],
    *,
    exclude: Sequence[FrequencyInterval] = (),
    include: Sequence[FrequencyInterval] | None = None,
) -> NDArray[np.bool_]:
    """Build a channel mask from frequency intervals.

    Args:
        frequency: Channel frequencies in hertz.
        exclude: Intervals excluded from the baseline fit, for example an HI
            line or a known RFI band.
        include: When given, only channels inside these intervals are kept in the
            fit.

    Returns:
        Boolean array where ``True`` marks channels excluded from the fit.
    """
    values = np.asarray(frequency, dtype=np.float64)
    mask = np.zeros(values.shape, dtype=bool)
    if include is not None:
        kept = np.zeros(values.shape, dtype=bool)
        for low, high in include:
            kept |= (values >= low) & (values <= high)
        mask |= ~kept
    for low, high in exclude:
        mask |= (values >= low) & (values <= high)
    return mask


def median_filter(
    values: NDArray[np.floating],
    *,
    window: int = DEFAULT_MEDIAN_WINDOW,
    invalid: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Sliding median, ignoring masked channels.

    Args:
        values: Input samples.
        window: Window length in samples; must be odd and at least one.
        invalid: Boolean array marking samples excluded from the median.

    Returns:
        Filtered array of the same shape, with masked regions interpolated.

    Raises:
        ValueError: If ``window`` is even or smaller than one.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and at least one, got {window}")
    data = np.asarray(values, dtype=np.float64).copy()
    if invalid is not None:
        data[np.asarray(invalid, dtype=bool)] = np.nan
    if window == 1 or data.size == 1:
        return np.nan_to_num(data, nan=0.0) if np.isnan(data).any() else data

    pad = window // 2
    padded = np.pad(data, pad, mode="edge")
    windowed = np.lib.stride_tricks.sliding_window_view(padded, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        smoothed = np.nanmedian(windowed, axis=-1)
    gaps = np.isnan(smoothed)
    if gaps.any():
        positions = np.arange(smoothed.size)
        known = ~gaps
        if known.any():
            smoothed[gaps] = np.interp(positions[gaps], positions[known], smoothed[known])
        else:
            smoothed = np.zeros_like(smoothed)
    return np.asarray(smoothed, dtype=np.float64)


def arpls_baseline(
    values: NDArray[np.floating] | Sequence[float],
    *,
    lam: float = DEFAULT_ARPLS_LAMBDA,
    ratio: float = DEFAULT_ARPLS_RATIO,
    iterations: int = DEFAULT_ARPLS_ITERATIONS,
    invalid: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Estimate a baseline with asymmetric reweighted penalised least squares.

    Implements the ARPLS algorithm of Baek et al. (2015): a Whittaker smoother
    whose weights are re-estimated from the negative residuals only, so the fit
    converges onto the *lower envelope* of the spectrum.  Emission peaks are
    removed without knowing where they are, which is exactly what the polynomial
    method cannot do when a line is too wide to mask.

    The penalised normal equations are pentadiagonal (the penalty is the second
    difference), so they are solved with a banded Cholesky factorisation instead
    of a dense one: cost is linear in the number of channels and no SciPy is
    required.

    The spectrum is divided by its median before the fit and multiplied back
    afterwards.  The penalty is an absolute term added to a weighted
    data-fidelity term, so ``lam`` only means the same thing across datasets if
    the data have a comparable scale; normalising by the median makes the default
    work for a raw spectrum in ADC counts and for a ``Spectrometer`` output in
    ``1e-8`` relative units alike.

    Args:
        values: One-dimensional spectrum.
        lam: Smoothness penalty. It is an absolute term added to a weighted
            data-fidelity term, so it competes with the normalised data: the
            default was calibrated on a 4096 channel band and keeps a line as
            narrow as the HI one.
        ratio: Relative weight-change threshold that stops the iteration.
        iterations: Maximum number of reweighting iterations.
        invalid: Boolean array marking channels ignored by the fit.

    Note:
        The result is a *lower envelope*, not a mean level.  Measured on a pure
        Gaussian floor (mean 1, sigma 0.25, no lines) it settles about 3 sigma
        below the mean, so ``power - baseline`` carries a small positive
        pedestal of that size.  That is what makes it insensitive to emission
        lines, and it is harmless for line detection and for a subsequent
        velocity analysis; it does mean the corrected values are not flux
        calibrated, which they are not in any case.

        Being an envelope, it is also the wrong estimator for the instrumental
        response of a band: use
        :func:`rfstream.analysis.bandpass.bandpass_response` for that.

    Returns:
        The estimated baseline, with the same shape as ``values``.

    Raises:
        ValueError: If the input is not one-dimensional, has fewer than five
            channels, or a parameter is out of range.

    References:
        Baek, Park, Ahn & Choo (2015), *A completely automatic line-detection
        algorithm for Raman spectroscopy*, Analyst 140, 250.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError(f"arpls_baseline() needs a one-dimensional array, got shape {data.shape}")
    if lam <= 0:
        raise ValueError(f"lam must be positive, got {lam}")
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"ratio must be in (0, 1), got {ratio}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    n_channels = data.size
    if n_channels < 5:
        raise ValueError(f"arpls_baseline() needs at least 5 channels, got {n_channels}")

    scale = float(np.median(np.abs(data)))
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0
    normalised = data / scale

    weights = np.ones(n_channels, dtype=np.float64)
    ignored = None if invalid is None else np.asarray(invalid, dtype=bool)
    if ignored is not None:
        weights[ignored] = 0.0

    diagonal = _second_difference_diagonal(n_channels)
    off_first = _second_difference_offdiagonal(n_channels)
    off_second = np.ones(n_channels - 2, dtype=np.float64)

    baseline = normalised.copy()
    for _ in range(iterations):
        baseline = _solve_symmetric_banded(
            weights + lam * diagonal,
            lam * off_first,
            lam * off_second,
            weights * normalised,
        )
        residual = normalised - baseline
        negative = residual[residual < 0.0]
        if negative.size == 0:
            break
        spread = float(negative.std())
        if spread <= 0.0:
            break
        exponent = 2.0 * (residual - float(negative.mean())) / spread
        with np.errstate(over="ignore"):
            updated = 1.0 / (1.0 + np.exp(exponent))
        if ignored is not None:
            updated[ignored] = 0.0
        change = float(np.linalg.norm(weights - updated))
        magnitude = float(np.linalg.norm(weights))
        weights = updated
        if magnitude and change / magnitude < ratio:
            break
    return np.asarray(baseline * scale, dtype=np.float64)


def _second_difference_diagonal(n_channels: int) -> NDArray[np.float64]:
    """Return the main diagonal of ``D^T D`` for the second difference ``D``."""
    diagonal = np.full(n_channels, 6.0)
    diagonal[0] = 1.0
    diagonal[-1] = 1.0
    if n_channels > 1:
        diagonal[1] = 5.0
        diagonal[-2] = 5.0
    return diagonal


def _second_difference_offdiagonal(n_channels: int) -> NDArray[np.float64]:
    """Return the first superdiagonal of ``D^T D`` for the second difference."""
    off = np.full(n_channels - 1, -4.0)
    off[0] = -2.0
    off[-1] = -2.0
    return off


def _solve_symmetric_banded(
    diagonal: NDArray[np.float64],
    off_first: NDArray[np.float64],
    off_second: NDArray[np.float64],
    rhs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve ``A x = rhs`` for a symmetric positive definite bandwidth-2 matrix.

    Args:
        diagonal: Main diagonal, length ``n``.
        off_first: First superdiagonal, length ``n - 1``.
        off_second: Second superdiagonal, length ``n - 2``.
        rhs: Right-hand side, length ``n``.

    Returns:
        The solution vector.

    Raises:
        np.linalg.LinAlgError: If the matrix is not positive definite.
    """
    n = diagonal.size
    lower_0 = np.zeros(n, dtype=np.float64)
    lower_1 = np.zeros(n - 1, dtype=np.float64)
    lower_2 = np.zeros(n - 2, dtype=np.float64)
    floor = float(np.finfo(np.float64).tiny)

    for column in range(n):
        value = diagonal[column]
        if column >= 1:
            value -= lower_1[column - 1] ** 2
        if column >= 2:
            value -= lower_2[column - 2] ** 2
        if value < floor:
            raise np.linalg.LinAlgError("penalised least-squares matrix is not positive definite")
        lower_0[column] = math.sqrt(value)
        if column + 1 < n:
            entry = off_first[column]
            if column >= 1:
                entry -= lower_2[column - 1] * lower_1[column - 1]
            lower_1[column] = entry / lower_0[column]
        if column + 2 < n:
            lower_2[column] = off_second[column] / lower_0[column]

    forward = np.empty(n, dtype=np.float64)
    forward[0] = rhs[0] / lower_0[0]
    if n > 1:
        forward[1] = (rhs[1] - lower_1[0] * forward[0]) / lower_0[1]
    for row in range(2, n):
        forward[row] = (
            rhs[row] - lower_1[row - 1] * forward[row - 1] - lower_2[row - 2] * forward[row - 2]
        ) / lower_0[row]

    solution = np.empty(n, dtype=np.float64)
    solution[n - 1] = forward[n - 1] / lower_0[n - 1]
    if n > 1:
        solution[n - 2] = (forward[n - 2] - lower_1[n - 2] * solution[n - 1]) / lower_0[n - 2]
    for row in range(n - 3, -1, -1):
        solution[row] = (
            forward[row] - lower_1[row] * solution[row + 1] - lower_2[row] * solution[row + 2]
        ) / lower_0[row]
    return solution


def hot_cold_calibration(
    hot: NDArray[np.floating] | Sequence[float],
    cold: NDArray[np.floating] | Sequence[float],
    *,
    t_hot: float,
    t_cold: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Derive the gain and system temperature from a hot/cold (Y-factor) pair.

    For every channel, ``P = G (T_sys + T_load)``; measuring two loads at known
    temperatures therefore fixes both unknowns:

    .. math::

        G = \\frac{P_{hot} - P_{cold}}{T_{hot} - T_{cold}}, \\qquad
        T_{sys} = \\frac{P_{cold}}{G} - T_{cold}

    Args:
        hot: Power measured on the hot load, one value per channel.
        cold: Power measured on the cold load, one value per channel.
        t_hot: Physical temperature of the hot load in kelvin.
        t_cold: Physical temperature of the cold load in kelvin.

    Returns:
        Tuple ``(gain, system_temperature)``, both one value per channel.

    Raises:
        ValueError: If the inputs have different shapes or the temperatures are
            equal.
    """
    hot_values = np.asarray(hot, dtype=np.float64)
    cold_values = np.asarray(cold, dtype=np.float64)
    if hot_values.shape != cold_values.shape:
        raise ValueError(
            f"hot shape {hot_values.shape} does not match cold shape {cold_values.shape}"
        )
    if t_hot == t_cold:
        raise ValueError(f"hot and cold load temperatures must differ, both are {t_hot}")
    difference = hot_values - cold_values
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = difference / (t_hot - t_cold)
        system_temperature = np.where(gain != 0.0, cold_values / gain - t_cold, np.nan)
    return np.asarray(gain, dtype=np.float64), np.asarray(system_temperature, dtype=np.float64)


def remove_baseline(
    spectrum: xr.Dataset | xr.DataArray,
    *,
    method: BaselineMethod = "polynomial",
    degree: Degree = 3,
    mask: NDArray[np.bool_] | Sequence[FrequencyInterval] | None = None,
    window: int = DEFAULT_MEDIAN_WINDOW,
    exclude: Sequence[FrequencyInterval] = (),
    lam: float = DEFAULT_ARPLS_LAMBDA,
    ratio: float = DEFAULT_ARPLS_RATIO,
    iterations: int = DEFAULT_ARPLS_ITERATIONS,
    cold: ReferenceLike | None = None,
    hot: ReferenceLike | None = None,
    t_cold: float | None = None,
    t_hot: float | None = None,
    catalog: Any = None,
) -> xr.Dataset:
    """Estimate and subtract a baseline without destroying the raw spectrum.

    Args:
        spectrum: One-dimensional spectrum: a :class:`xarray.Dataset` carrying
            ``power`` or ``power_raw``, or a :class:`xarray.DataArray`.  A
            two-dimensional spectrogram must be integrated first, for example
            with ``waterfall.power.mean("time")``.
        method: ``"polynomial"``, ``"median"``, ``"arpls"``, ``"cold"`` or
            ``"none"``.
        degree: Polynomial degree when ``method="polynomial"``.
        mask: Boolean array with ``True`` on channels excluded from the fit, or a
            sequence of ``(low, high)`` hertz intervals to exclude.
        window: Window length in channels when ``method="median"``.
        exclude: Extra hertz intervals to exclude from the fit.
        lam: ARPLS smoothness penalty when ``method="arpls"``.
        ratio: ARPLS stopping threshold when ``method="arpls"``.
        iterations: ARPLS iteration cap when ``method="arpls"``.
        cold: Reference measurement on the cold load.  An in-memory xarray
            object, or a name resolved with ``catalog.spectrum(name)``.  Required
            when ``method="cold"``.
        hot: Reference measurement on the hot load; supplying it with the two
            temperatures switches the cold method to a full hot/cold calibration.
        t_cold: Physical temperature of the cold load in kelvin.
        t_hot: Physical temperature of the hot load in kelvin.
        catalog: Object exposing ``spectrum(name)``, used to resolve ``cold`` and
            ``hot`` given as names (typically
            :class:`~rfstream.catalog.ObservationCatalog`).

    Returns:
        Dataset with ``power_raw``, ``baseline``, ``power_corrected`` and
        ``masked``, plus the frequency (and velocity, when present) coordinate.
        The ``cold`` method also adds a ``temperature`` variable when a hot/cold
        calibration was possible.

    Raises:
        TypeError: If the input is not a one-dimensional xarray object.
        ValueError: If the frequency coordinate is missing, the method is
            unknown, a cold reference is missing or mismatched, or there are too
            few channels for the requested degree.
    """
    power, frequency, attrs, velocity = _extract(spectrum)
    if method not in ("polynomial", "median", "arpls", "cold", "none"):
        raise ValueError(
            f"unknown baseline method {method!r}; "
            "use 'polynomial', 'median', 'arpls', 'cold' or 'none'"
        )

    excluded = _resolve_mask(mask, frequency, exclude=exclude)
    fitted = ~excluded

    temperature: NDArray[np.float64] | None = None
    extra: dict[str, Any]
    if method == "polynomial":
        baseline, coefficients = _polynomial_baseline(power, frequency, degree, fitted)
        extra = {
            "baseline_method": method,
            "baseline_degree": int(degree),
            "baseline_coefficients": coefficients,
        }
    elif method == "median":
        baseline = median_filter(power, window=window, invalid=excluded)
        extra = {"baseline_method": method, "baseline_window": int(window)}
    elif method == "arpls":
        baseline = arpls_baseline(
            power, lam=lam, ratio=ratio, iterations=iterations, invalid=excluded
        )
        extra = {
            "baseline_method": method,
            "baseline_lam": float(lam),
            "baseline_ratio": float(ratio),
            "baseline_iterations": int(iterations),
        }
    elif method == "cold":
        baseline, temperature, extra = _cold_baseline(
            power,
            frequency,
            fitted=fitted,
            cold=cold,
            hot=hot,
            t_cold=t_cold,
            t_hot=t_hot,
            catalog=catalog,
        )
    else:
        baseline = np.zeros_like(power)
        extra = {"baseline_method": method}

    corrected = power - baseline
    result_attrs = {
        **dict(attrs),
        **extra,
        "baseline_n_channels": int(power.size),
        "baseline_n_fit": int(np.count_nonzero(fitted)),
        "baseline_n_excluded": int(np.count_nonzero(excluded)),
    }
    return spectrum_dataset(
        power,
        frequency=frequency,
        baseline=baseline,
        corrected=corrected,
        masked=excluded,
        temperature=temperature,
        velocity=velocity,
        attrs=result_attrs,
    )


def _cold_baseline(
    power: NDArray[np.float64],
    frequency: NDArray[np.float64],
    *,
    fitted: NDArray[np.bool_],
    cold: ReferenceLike | None,
    hot: ReferenceLike | None,
    t_cold: float | None,
    t_hot: float | None,
    catalog: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, dict[str, Any]]:
    """Build a baseline from a cold-load (and optionally hot-load) reference.

    Args:
        power: Spectrum under correction.
        frequency: Channel frequencies in hertz, used to check the reference.
        fitted: Boolean mask of channels included in the fit.
        cold: Cold-load reference.
        hot: Optional hot-load reference.
        t_cold: Cold-load temperature in kelvin.
        t_hot: Hot-load temperature in kelvin.
        catalog: Object exposing ``spectrum(name)``.

    Returns:
        Tuple of baseline, antenna temperature (or ``None``) and attributes.

    Notes:
        With a hot load the attributes carry ``calibration_gain``, the *per
        channel* gain in counts per kelvin, and ``system_temperature`` in
        kelvin.  The gain is per channel because it is measured channel by
        channel through the instrument bandpass: only ``system_temperature`` and
        the ``temperature`` variable are free of it, which is why they are the
        quantities to quote.  Under the cold-only branch, ``baseline_scale`` is
        the gain that matches the reference to the data, that is the ratio of
        the two loads' total power.

    Raises:
        ValueError: If the cold reference is missing or the hot/cold parameters
            are incomplete.
    """
    if cold is None:
        raise ValueError("method='cold' requires cold=<reference measurement>")
    cold_power, cold_name = _reference_power(cold, frequency, catalog)

    if hot is None:
        scale = _reference_scale(power, cold_power, fitted)
        extra: dict[str, Any] = {
            "baseline_method": "cold",
            "calibration": "cold_load",
            "baseline_reference": cold_name,
            "baseline_scale": float(scale),
        }
        return scale * cold_power, None, extra

    if t_cold is None or t_hot is None:
        raise ValueError("a hot reference requires both t_hot= and t_cold= in kelvin")
    hot_power, hot_name = _reference_power(hot, frequency, catalog)
    gain, system_temperature = hot_cold_calibration(
        hot_power, cold_power, t_hot=float(t_hot), t_cold=float(t_cold)
    )
    offset = np.nan_to_num(system_temperature, nan=0.0)
    baseline = gain * offset
    with np.errstate(divide="ignore", invalid="ignore"):
        temperature = np.where(gain != 0.0, power / gain - system_temperature, np.nan)
    extra = {
        "baseline_method": "cold",
        "calibration": "hot_cold",
        "baseline_reference": cold_name,
        "baseline_hot_reference": hot_name,
        "baseline_t_cold": float(t_cold),
        "baseline_t_hot": float(t_hot),
        "calibration_gain": float(np.nanmedian(gain)),
        "system_temperature": float(np.nanmedian(system_temperature)),
    }
    return np.asarray(baseline, dtype=np.float64), np.asarray(temperature, dtype=np.float64), extra


def _reference_scale(
    power: NDArray[np.float64],
    reference: NDArray[np.float64],
    fitted: NDArray[np.bool_],
) -> float:
    """Return the gain that matches ``reference`` to ``power``.

    The median of the per-channel ratios is used instead of a least-squares
    slope: a strong emission line biases the least-squares estimate (which is
    what makes a polynomial fit eat the line), while the median over the whole
    band is unaffected by a line covering a minority of the channels.  A
    least-squares fallback keeps the estimator defined when the reference is not
    strictly positive.
    """
    usable = fitted & (reference > 0.0)
    minimum = max(3, int(0.1 * float(np.count_nonzero(fitted))))
    if np.count_nonzero(usable) >= minimum:
        return float(np.median(power[usable] / reference[usable]))
    denominator = float(np.dot(reference[fitted], reference[fitted]))
    if denominator == 0.0:
        raise ValueError("cold reference is zero on every fitted channel")
    return float(np.dot(power[fitted], reference[fitted])) / denominator


def _reference_power(
    reference: ReferenceLike,
    frequency: NDArray[np.float64],
    catalog: Any,
) -> tuple[NDArray[np.float64], str | None]:
    """Resolve a reference measurement to a channel-aligned power array.

    Args:
        reference: In-memory spectrum, or a name resolved with the catalogue.
        frequency: Frequency axis of the spectrum under correction.
        catalog: Object exposing ``spectrum(name)``.

    Returns:
        Tuple of power values and the reference name (``None`` for in-memory
        objects).

    Raises:
        ValueError: If a name cannot be resolved or the channel count and
            frequency axis do not match.
    """
    name: str | None = None
    resolved = reference
    if isinstance(reference, str):
        name = reference
        if catalog is None:
            raise ValueError(
                f"reference {reference!r} is a name; pass catalog= to resolve it by name"
            )
        resolved = catalog.spectrum(reference)

    values, ref_frequency = _as_spectrum(resolved)
    if values.size != frequency.size:
        raise ValueError(
            f"reference {name or 'measurement'} has {values.size} channels, "
            f"the spectrum has {frequency.size}"
        )
    if ref_frequency is not None and not np.allclose(
        ref_frequency, frequency, rtol=0.0, atol=_channel_tolerance(frequency)
    ):
        raise ValueError(
            f"reference {name or 'measurement'} frequency axis does not match the spectrum"
        )
    return values, name


def _as_spectrum(obj: ReferenceLike) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return the power and optional frequency axis of an in-memory spectrum."""
    import xarray as xr

    if isinstance(obj, xr.Dataset):
        candidates = [name for name in (RAW_POWER_VAR, POWER_VAR) if name in obj]
        if not candidates:
            raise ValueError(
                f"reference dataset has no {POWER_VAR!r} or {RAW_POWER_VAR!r} variable; "
                f"found {sorted(map(str, obj.data_vars))}"
            )
        data = obj[candidates[0]]
        return _array_and_frequency(data)

    if isinstance(obj, xr.DataArray):
        return _array_and_frequency(obj)

    values = np.asarray(obj, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"reference must be one-dimensional, got shape {values.shape}")
    return values, None


def _array_and_frequency(
    data: Any,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return the values of a DataArray plus its leading coordinate, if any."""
    values = np.asarray(data.values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(
            "reference must be a one-dimensional spectrum; integrate a spectrogram "
            'first with waterfall.power.mean("time")'
        )
    dimension = data.dims[0]
    if dimension in data.coords:
        return values, np.asarray(data.coords[dimension].values, dtype=np.float64)
    return values, None


def _channel_tolerance(frequency: NDArray[np.float64]) -> float:
    """Return half a channel width, used when comparing frequency axes."""
    if frequency.size < 2:
        return 0.0
    return 0.5 * abs(float(frequency[1] - frequency[0]))


def _extract(
    spectrum: xr.Dataset | xr.DataArray,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    Mapping[str, Any],
    NDArray[np.float64] | None,
]:
    """Return power, frequency, attributes and velocity from an input object."""
    import xarray as xr

    if isinstance(spectrum, xr.Dataset):
        candidates = [name for name in (RAW_POWER_VAR, POWER_VAR) if name in spectrum]
        if not candidates:
            raise ValueError(
                f"dataset has no {POWER_VAR!r} or {RAW_POWER_VAR!r} variable; "
                f"found {sorted(map(str, spectrum.data_vars))}"
            )
        data = spectrum[candidates[0]]
        attrs: Mapping[str, Any] = spectrum.attrs
    elif isinstance(spectrum, xr.DataArray):
        data = spectrum
        attrs = spectrum.attrs
    else:
        raise TypeError(
            f"remove_baseline() needs an xarray Dataset or DataArray, got {type(spectrum).__name__}"
        )

    if data.ndim != 1:
        raise TypeError(
            "remove_baseline() applies to a one-dimensional spectrum; integrate a "
            'spectrogram first with waterfall.power.mean("time")'
        )
    dimension = data.dims[0]
    if dimension not in data.coords:
        raise ValueError(f"spectrum has no {dimension!r} coordinate")
    frequency = np.asarray(data.coords[dimension].values, dtype=np.float64)
    velocity = None
    if VELOCITY_COORD in data.coords:
        velocity = np.asarray(data.coords[VELOCITY_COORD].values, dtype=np.float64)
    return np.asarray(data.values, dtype=np.float64), frequency, attrs, velocity


def _resolve_mask(
    mask: NDArray[np.bool_] | Sequence[FrequencyInterval] | None,
    frequency: NDArray[np.float64],
    *,
    exclude: Sequence[FrequencyInterval],
) -> NDArray[np.bool_]:
    """Normalise the exclusion mask to a boolean array."""
    excluded = channel_mask(frequency, exclude=exclude)
    if mask is None:
        return excluded
    values = np.asarray(mask)
    if values.dtype == bool:
        if values.shape != frequency.shape:
            raise ValueError(
                f"mask shape {values.shape} does not match frequency size {frequency.size}"
            )
        return excluded | values
    intervals: list[FrequencyInterval] = []
    for interval in np.atleast_2d(values):
        if interval.size != 2:
            raise ValueError("mask must be a boolean array or a sequence of (low, high) intervals")
        intervals.append((float(interval[0]), float(interval[1])))
    return excluded | channel_mask(frequency, exclude=intervals)


def _polynomial_baseline(
    power: NDArray[np.float64],
    frequency: NDArray[np.float64],
    degree: Degree,
    fitted: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], list[float]]:
    """Fit a polynomial baseline on the non-excluded channels."""
    order = int(degree)
    if order < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if np.count_nonzero(fitted) < order + 1:
        raise ValueError(
            f"need at least {order + 1} channels for a degree-{order} fit, "
            f"only {int(np.count_nonzero(fitted))} available"
        )

    # Fit in a centred, scaled abscissa for numerical conditioning, then report
    # the coefficients in that same normalised variable.
    reference = float(frequency[fitted].mean())
    scale = float(frequency[fitted].std()) or 1.0
    normalised = (frequency[fitted] - reference) / scale
    coefficients = np.polynomial.polynomial.polyfit(normalised, power[fitted], order)
    baseline = np.polynomial.polynomial.polyval((frequency - reference) / scale, coefficients)
    return np.asarray(baseline, dtype=np.float64), [float(value) for value in coefficients]


def polynomial_abscissa(frequency: NDArray[np.floating]) -> tuple[Hertz, Hertz]:
    """Return the centring and scaling used for polynomial fits.

    Args:
        frequency: Channel frequencies in hertz.

    Returns:
        Tuple of reference frequency and scale.
    """
    values = np.asarray(frequency, dtype=np.float64)
    return float(values.mean()), float(values.std()) or 1.0
