"""Astronomy layer: HI 21-cm line semantics on top of the xarray data model."""

from __future__ import annotations

from .hi import (
    HI_REST_FREQUENCY,
    LSRK_FRAME_NAME,
    SOLAR_APEX_GALACTIC,
    SOLAR_LSRK_SPEED,
    SPEED_OF_LIGHT,
    HISpectrum,
    VelocityConvention,
    VelocityConventionName,
    VelocityFrame,
    frequency_to_velocity,
    lsrk_correction,
    velocity_to_frequency,
)

__all__ = [
    "HI_REST_FREQUENCY",
    "LSRK_FRAME_NAME",
    "SOLAR_APEX_GALACTIC",
    "SOLAR_LSRK_SPEED",
    "SPEED_OF_LIGHT",
    "HISpectrum",
    "VelocityConvention",
    "VelocityConventionName",
    "VelocityFrame",
    "frequency_to_velocity",
    "lsrk_correction",
    "velocity_to_frequency",
]
