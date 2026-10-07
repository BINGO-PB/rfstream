"""Named window functions shared by the batch and live spectrometers.

Keeping the mapping in one place guarantees that an FFT frame computed by the
batch spectrometer and one computed by a live flow use the same coefficients.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final

import numpy as np
from numpy.typing import NDArray

WINDOW_FUNCTIONS: Final[Mapping[str, Callable[[int], NDArray[np.float64]]]] = {
    "boxcar": np.ones,
    "rect": np.ones,
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "bartlett": np.bartlett,
}
"""Supported window functions, mapped to their numpy generator."""


def available_windows() -> tuple[str, ...]:
    """Return the accepted window names.

    Returns:
        Sorted tuple of window names.
    """
    return tuple(sorted(WINDOW_FUNCTIONS))


def window_values(name: str, size: int) -> NDArray[np.float64]:
    """Return the coefficients of a named window.

    Args:
        name: Window name, see :func:`available_windows`.
        size: Number of coefficients.

    Returns:
        Array of ``size`` window coefficients.

    Raises:
        ValueError: If the window name is unknown.
    """
    key = name.lower()
    if key not in WINDOW_FUNCTIONS:
        raise ValueError(f"unknown window {name!r}; available: {', '.join(available_windows())}")
    return np.asarray(WINDOW_FUNCTIONS[key](size), dtype=np.float64)
