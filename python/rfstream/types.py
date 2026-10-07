"""Semantic type aliases used by the public rfstream API.

The public API never annotates physical or protocol quantities with bare
``float``/``int``: every annotated value carries a name that states its unit and
meaning.  These aliases are plain aliases (not :func:`typing.NewType`), so they
stay fully interoperable with numpy, xarray and astropy while documenting intent.

Example:
    >>> from rfstream.types import Hertz, SampleRate
    >>> def tune(frequency: Hertz, sample_rate: SampleRate) -> None: ...
"""

from __future__ import annotations

from typing import Literal, TypeAlias

Hertz: TypeAlias = float
"""Absolute frequency in hertz (Hz)."""

Seconds: TypeAlias = float
"""Time interval or duration in seconds (s)."""

SampleRate: TypeAlias = float
"""Complex sample rate in samples per second (Sa/s)."""

SampleCount: TypeAlias = int
"""Number of complex samples; one sample is one ``(I, Q)`` pair."""

ByteCount: TypeAlias = int
"""Number of bytes."""

Decibel: TypeAlias = float
"""Tuner gain in decibels (dB)."""

GainSetting: TypeAlias = Decibel | Literal["auto"]
"""Tuner gain request: a value in dB, or ``"auto"`` for AGC."""

KilometresPerSecond: TypeAlias = float
"""Radial velocity in kilometres per second (km/s)."""

Metre: TypeAlias = float
"""Length in metres (m)."""

Degree: TypeAlias = float
"""Angle in degrees (deg)."""

Fraction: TypeAlias = float
"""Dimensionless ratio in the closed interval ``[0, 1]``."""

FrequencyInterval: TypeAlias = tuple[Hertz, Hertz]
"""Closed ``(low, high)`` frequency interval in hertz."""

PacketSequence: TypeAlias = int
"""Monotonic UDP packet counter carried by the wire protocol."""

ProtocolVersion: TypeAlias = int
"""Version number of the RFStream wire control/data protocol."""
