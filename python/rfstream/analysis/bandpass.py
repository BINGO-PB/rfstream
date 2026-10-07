"""Instrumental passband and the part of the band worth keeping.

Two steps, both numpy-only and both free of any assumption about units:

:func:`bandpass_response`
    the spectrum smoothed with a sliding median, which leaves the shape of the
    receiver alone (a passband is smooth) and ignores the peaks (a carrier, a DC
    spur or a broadband burst is not);
:func:`bandpass_window`
    the contiguous interval around the peak of that response where it stays at or
    above ``level`` times its own median, which is how the flat top of the band
    gets selected and the roll-off -- where a relative calibration would amplify
    noise -- gets dropped.

The reference of :func:`bandpass_window` is the median rather than the maximum on
purpose.  On the 60 s product of the real flow the estimated response has a
plateau at 1.023x the noise floor and a single noisy channel at 1.095x; 90 % of
the *maximum* is then a bound that the plateau itself only touches, so the walk
stops at the first channel that dips below it.  The median of a band whose flat
part occupies most of the channels *is* the plateau.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from .baseline import median_filter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from numpy.typing import NDArray

BandpassReference = Literal["median", "max"]

DEFAULT_BANDPASS_WINDOW: Final[int] = 401
"""Default window of the sliding median that defines the response, in channels."""

DEFAULT_BANDPASS_LEVEL: Final[float] = 0.9
"""Default fraction of the reference level kept by :func:`bandpass_window`."""

DEFAULT_BANDPASS_REFERENCE: Final[BandpassReference] = "median"
"""Default statistic the kept level is measured against."""


def bandpass_response(
    values: NDArray[np.floating],
    *,
    window: int = DEFAULT_BANDPASS_WINDOW,
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Estimate the instrumental response of a one-dimensional spectrum.

    The estimate is a sliding median, so it follows the curve of the spectrum --
    the shape of the receiver -- and not the peaks on top of it.  Channels known
    to be peaks can be marked with ``mask``; they are interpolated from their
    neighbours, which makes the estimate independent of how loud the peak is.

    Args:
        values: One-dimensional spectrum of power values.
        window: Window of the sliding median, in channels.  Must be odd and at
            least three, and it should be wider than any peak that has to be
            rejected and narrower than the structure of the response itself.
        mask: Boolean array marking the channels to ignore, typically the output
            of :func:`rfstream.analysis.rfi.remove_peaks`.

    Returns:
        The estimated response, with the shape of ``values``.

    Raises:
        ValueError: If the input is not one-dimensional, if ``window`` is even or
            smaller than three, or if ``mask`` has the wrong shape.

    Example:
        >>> bandpass = np.full(99, 0.5)
        >>> bandpass[50] = 40.0
        >>> float(bandpass_response(bandpass, window=21)[50])
        0.5
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError(
            f"bandpass_response() needs a one-dimensional spectrum, got shape {data.shape}"
        )
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be odd and at least three, got {window}")
    if mask is None:
        return median_filter(data, window=window)
    invalid = np.asarray(mask, dtype=bool)
    if invalid.shape != data.shape:
        raise ValueError(f"mask shape {invalid.shape} does not match spectrum {data.shape}")
    return median_filter(data, window=window, invalid=invalid)


def bandpass_window(
    response: NDArray[np.floating],
    *,
    level: float = DEFAULT_BANDPASS_LEVEL,
    reference: BandpassReference = DEFAULT_BANDPASS_REFERENCE,
) -> NDArray[np.bool_]:
    """Select the contiguous band around the peak of the response.

    The selection starts at the channel where the response is highest and walks
    outwards while the response stays at or above ``level`` times the reference.
    Walking instead of comparing every channel against the bound keeps the result
    a single interval: on an estimated response, a channel of the roll-off that
    happens to wiggle above the bound would otherwise punch a hole in the middle of
    the band, or extend it to the far edge.

    Args:
        response: Response produced by :func:`bandpass_response`.
        level: Fraction of the reference kept, in ``(0, 1]``.
        reference: Statistic the fraction is measured against: ``"median"`` (the
            robust choice, and what the flat top of a passband looks like) or
            ``"max"`` (the peak of the estimate, which on a noisy response stops
            the walk early).

    Returns:
        Boolean array with the shape of ``response``, ``True`` on kept channels.
        The band is assumed to be a single lobe, which is what one tuner produces.

    Raises:
        ValueError: If the input is not one-dimensional, if ``level`` is outside
            ``(0, 1]``, if the reference statistic is unknown, or if the response is
            not positive.

    Example:
        >>> response = np.array([0.2, 1.0, 1.0, 0.2])
        >>> bandpass_window(response).tolist()
        [False, True, True, False]
    """
    data = np.asarray(response, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError(f"bandpass_window() needs a one-dimensional response, got {data.shape}")
    if not 0.0 < level <= 1.0:
        raise ValueError(f"level must be in (0, 1], got {level}")
    if reference == "median":
        centre = float(np.median(data))
    elif reference == "max":
        centre = float(np.max(data))
    else:
        raise ValueError(f"unknown reference {reference!r}; use 'median' or 'max'")
    if centre <= 0.0:
        raise ValueError("the response must be positive to select a fraction of it")
    bound = level * centre
    kept = np.zeros(data.shape, dtype=bool)
    peak = int(np.argmax(data))
    for step in (-1, 1):
        index = peak
        while 0 <= index < data.size and data[index] >= bound:
            kept[index] = True
            index += step
    return kept


def bandpass_range(
    frequency: NDArray[np.floating],
    mask: NDArray[np.bool_],
) -> tuple[float, float]:
    """Return the frequency interval containing every selected channel.

    Args:
        frequency: Channel frequencies in hertz.
        mask: Boolean mask produced by :func:`bandpass_window`.

    Returns:
        Pair ``(low, high)`` in hertz.

    Raises:
        ValueError: If the shapes differ or nothing is selected.

    Example:
        >>> bandpass_range(np.array([1.0, 2.0, 3.0]), np.array([False, True, True]))
        (2.0, 3.0)
    """
    values = np.asarray(frequency, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if values.shape != selected.shape:
        raise ValueError(f"mask shape {selected.shape} does not match frequency {values.shape}")
    if not selected.any():
        raise ValueError("the mask selects no channel")
    return float(values[selected].min()), float(values[selected].max())
