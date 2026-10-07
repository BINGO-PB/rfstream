"""CU8 decoding: the only place where raw transport bytes become complex IQ.

The transformation is deliberately memory-less and configuration-free so the
same code serves the fake source, the RTL-SDR daemon and recorded files.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

CU8_MIDPOINT: Final[float] = 127.5
"""Value representing zero in the unsigned 8-bit representation."""

CU8_FULL_SCALE: Final[float] = 127.5
"""Half of the CU8 range, used to normalise samples to unit magnitude."""


def cu8_to_complex(samples: NDArray[np.uint8]) -> NDArray[np.complex64]:
    """Convert interleaved CU8 samples to normalised complex IQ.

    Args:
        samples: Array of shape ``(N, 2)`` and dtype ``uint8``.

    Returns:
        Complex array of shape ``(N,)`` and dtype ``complex64`` with values in
        ``[-1, 1]``.

    Raises:
        ValueError: If the input is not a CU8 ``(N, 2)`` array.

    Example:
        >>> cu8_to_complex(np.array([[255, 0]], dtype=np.uint8))
        array([1.-1.j], dtype=complex64)
    """
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"samples must have shape (N, 2), got {samples.shape}")
    if samples.dtype != np.uint8:
        raise ValueError(f"samples must be uint8 (CU8), got {samples.dtype}")
    scaled = (samples.astype(np.float32) - CU8_MIDPOINT) / CU8_FULL_SCALE
    return (scaled[:, 0] + 1j * scaled[:, 1]).astype(np.complex64)
