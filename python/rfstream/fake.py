"""Compatibility shim: :class:`FakeStream` moved to ``infrastructure.backends``.

Kept so existing imports (``from rfstream.fake import FakeStream``) keep working;
new code should import from :mod:`rfstream.infrastructure.backends.fake`.
"""

from __future__ import annotations

from .infrastructure.backends.fake import (
    CU8_PEAK,
    DEFAULT_CENTER_FREQUENCY,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SIGNAL_DURATION,
    DEFAULT_SIGNAL_FREQUENCY,
    DEFAULT_SIGNAL_FWHM,
    FakeBackend,
    FakeStream,
)

__all__ = [
    "CU8_PEAK",
    "DEFAULT_CENTER_FREQUENCY",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SIGNAL_DURATION",
    "DEFAULT_SIGNAL_FREQUENCY",
    "DEFAULT_SIGNAL_FWHM",
    "FakeBackend",
    "FakeStream",
]
