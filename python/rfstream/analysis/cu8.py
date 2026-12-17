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


CI16_FULL_SCALE: Final[float] = 32767.0
"""Amplitude that corresponds to full scale in the signed 16-bit format."""


def ci16_to_complex(samples: NDArray[np.int16]) -> NDArray[np.complex64]:
    """Convert interleaved signed 16-bit samples to normalised complex IQ.

    Args:
        samples: Array of shape ``(N, 2)`` and dtype ``int16``.

    Returns:
        Complex array of shape ``(N,)`` and dtype ``complex64`` with values in
        ``[-1, 1]``.

    Raises:
        ValueError: If the input is not a CI16 ``(N, 2)`` array.

    Example:
        >>> ci16_to_complex(np.array([[32767, -32767]], dtype=np.int16))
        array([ 1.-1.j], dtype=complex64)
    """
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"samples must have shape (N, 2), got {samples.shape}")
    if samples.dtype != np.int16:
        raise ValueError(f"samples must be int16 (CI16), got {samples.dtype}")
    scaled = samples.astype(np.float32) / CI16_FULL_SCALE
    return (scaled[:, 0] + 1j * scaled[:, 1]).astype(np.complex64)


def samples_to_complex(
    samples: NDArray[np.uint8] | NDArray[np.int16],
) -> NDArray[np.complex64]:
    """Convert a block payload to complex IQ, whatever format it carries.

    Args:
        samples: ``(N, 2)`` array in CU8 (``uint8``) or CI16 (``int16``).

    Returns:
        Complex array of shape ``(N,)`` in units of full scale.

    Raises:
        ValueError: If the dtype is not one of the supported formats.
    """
    if samples.dtype == np.uint8:
        return cu8_to_complex(samples)
    if samples.dtype == np.int16:
        return ci16_to_complex(samples)
    raise ValueError(f"samples must be uint8 (CU8) or int16 (CI16), got {samples.dtype}")
