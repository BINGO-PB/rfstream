"""Flagging of narrow-band and impulsive RFI.

The primitive here is deliberately simple and free of any noise model: a channel
is a **peak** when it stands ``threshold`` times above the *local level*, taken as
a sliding median along the chosen axis.  The test is one-sided (only upward
excursions are flagged) and *relative*, which matters for two reasons:

* the level is estimated from the data itself, so nothing depends on whether the
  spectrum is in ADC counts or in relative power;
* a relative threshold keeps a smooth instrumental response out of the way.  The
  R820T passband falls about 30 % from the tuned centre towards the band edge and
  a running median follows that slope exactly, so no channel of the roll-off ever
  trips a 1.5x test -- while a DC spur, a narrow carrier or a broadband burst do.

Applied along **frequency**, the mask marks narrow-band carriers; applied along
**time**, it marks broadband bursts that stand above that row's own level.  Both
are impulsive in the sense that sets this module apart from a baseline fit: the
RFI is not a smooth function of the axis.

The flagged channels are *interpolated* between iterations, so a peak wider than
half the window cannot hold the level up and hide itself.  Because the test is
relative, a channel whose local level is not positive cannot be judged and is
left unflagged; spectra meant for this test are power spectra, which are
positive by construction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from .baseline import median_filter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from numpy.typing import NDArray

DEFAULT_PEAK_WINDOW: Final[int] = 101
"""Default window length of the local level, in channels."""

DEFAULT_PEAK_THRESHOLD: Final[float] = 1.5
"""Default ratio to the local level above which a channel is a peak."""

DEFAULT_PEAK_ITERATIONS: Final[int] = 3
"""Default number of flagging passes."""

PEAK_REFERENCE: Final[str] = "median"
"""Name of the statistic used as the local level."""


def remove_peaks(
    values: NDArray[np.floating],
    *,
    axis: int = -1,
    window: int = DEFAULT_PEAK_WINDOW,
    threshold: float = DEFAULT_PEAK_THRESHOLD,
    iterations: int = DEFAULT_PEAK_ITERATIONS,
) -> NDArray[np.bool_]:
    """Flag channels that stand above the local level by a factor.

    Args:
        values: Array of power values; any number of dimensions.
        axis: Axis along which the peak test runs.  Use the frequency axis to
            catch narrow-band carriers, the time axis to catch broadband bursts.
        window: Length of the sliding median that defines the local level, in
            samples along ``axis``.  Must be odd and at least three; it has to be
            wider than the peaks to detect and much narrower than the features of
            the instrumental response to leave them alone.
        threshold: Ratio to the local level above which a sample is a peak.
        iterations: Number of passes; flagged samples are interpolated before the
            next one, which is what makes peaks wider than half the window
            detectable.

    Returns:
        Boolean array with the shape of ``values``, ``True`` on flagged samples.

    Raises:
        ValueError: If ``window`` is even or smaller than three, if ``threshold``
            is not greater than one, if ``iterations`` is below one, or if
            ``axis`` is out of range.

    Example:
        >>> floor = np.ones(200)
        >>> floor[100] = 40.0
        >>> mask = remove_peaks(floor, window=31)
        >>> bool(mask[100]), int(mask.sum())
        (True, 1)
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim == 0:
        raise ValueError("remove_peaks() needs at least one dimension")
    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be odd and at least three, got {window}")
    if threshold <= 1.0:
        raise ValueError(
            f"threshold is a ratio to the local level and must be greater than one, got {threshold}"
        )
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    if not -data.ndim <= axis < data.ndim:
        raise ValueError(f"axis {axis} is out of range for {data.ndim} dimensions")

    moved = np.moveaxis(data, axis, -1)
    shape = moved.shape
    rows = moved.reshape(-1, shape[-1])
    flagged = np.zeros(rows.shape, dtype=bool)
    for _ in range(iterations):
        level = np.stack(
            [
                median_filter(row, window=window, invalid=bad)
                for row, bad in zip(rows, flagged, strict=True)
            ]
        )
        marked = (level > 0.0) & (rows > threshold * level) & ~flagged
        if not marked.any():
            break
        flagged |= marked
    return np.moveaxis(flagged.reshape(shape), -1, axis)
