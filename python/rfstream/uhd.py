"""Compatibility shim: the USRP backend moved to ``infrastructure.backends``.

Kept so existing imports (``from rfstream.uhd import find_usrps``) keep working;
new code should import from :mod:`rfstream.infrastructure.backends.uhd`.
"""

from __future__ import annotations

from .infrastructure.backends.uhd import (
    CU8_FULL_SCALE,
    DEFAULT_ANTENNA,
    DEFAULT_RX_TIMEOUT,
    UHDBackend,
    UHDError,
    UHDStream,
    complex_to_cu8,
    find_usrps,
)

__all__ = [
    "CU8_FULL_SCALE",
    "DEFAULT_ANTENNA",
    "DEFAULT_RX_TIMEOUT",
    "UHDBackend",
    "UHDError",
    "UHDStream",
    "complex_to_cu8",
    "find_usrps",
]
