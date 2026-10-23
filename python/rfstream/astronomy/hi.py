"""HI 21-cm line science: rest frequency, velocity conventions and frames.

This module owns the astronomy-specific semantics of the stack.  It works on
xarray datasets and never touches acquisition or baseline code, which keeps
baseline removal independent of astronomical coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ..types import Hertz, KilometresPerSecond

if TYPE_CHECKING:  # pragma: no cover - typing only
    import astropy.time
    import astropy.units
    import xarray as xr

HI_REST_FREQUENCY: Final[Hertz] = 1_420_405_751.768
"""Rest frequency of the neutral hydrogen 21-cm line, in hertz."""

SPEED_OF_LIGHT: Final[KilometresPerSecond] = 299_792.458
"""Speed of light in vacuum, in kilometres per second."""

SOLAR_LSRK_SPEED: Final[KilometresPerSecond] = 11.1
"""Solar motion relative to the kinematic LSR, in kilometres per second."""

SOLAR_APEX_GALACTIC: Final[tuple[float, float]] = (140.75, -5.6)
"""Galactic longitude and latitude of the solar apex, in degrees."""

LSRK_FRAME_NAME: Final = "lsrk"
"""Identifier of the kinematic LSR frame used for corrections."""

VelocityConvention: TypeAlias = Literal["radio", "optical", "relativistic"]
"""Supported definitions of radial velocity."""

VelocityFrame: TypeAlias = Literal["topocentric", "barycentric", "lsrk"]
"""Reference frame of a velocity axis."""


class VelocityConventionName(str, Enum):
    """Enumeration of the supported velocity definitions."""

    RADIO = "radio"
    OPTICAL = "optical"
    RELATIVISTIC = "relativistic"

    def __str__(self) -> str:
        """Return the convention value."""
        return self.value


def frequency_to_velocity(
    frequency: NDArray[np.floating] | float,
    *,
    rest_frequency: Hertz = HI_REST_FREQUENCY,
    convention: VelocityConvention = "radio",
) -> NDArray[np.float64]:
    """Convert observed frequency to radial velocity.

    Args:
        frequency: Observed frequency in hertz.
        rest_frequency: Rest frequency of the line in hertz.
        convention: ``"radio"``, ``"optical"`` or ``"relativistic"``.

    Returns:
        Radial velocity in kilometres per second, positive for recession.

    Raises:
        ValueError: If the convention is unknown or a frequency is not positive.
    """
    observed = np.asarray(frequency, dtype=np.float64)
    if rest_frequency <= 0:
        raise ValueError(f"rest_frequency must be positive, got {rest_frequency}")
    if observed.size and float(np.min(observed)) <= 0:
        raise ValueError("observed frequencies must be positive")

    ratio = rest_frequency / observed
    if convention == "radio":
        # v = c (f_rest - f_obs) / f_rest
        velocity = SPEED_OF_LIGHT * (1.0 - 1.0 / ratio)
    elif convention == "optical":
        # v = c (f_rest - f_obs) / f_obs
        velocity = SPEED_OF_LIGHT * (ratio - 1.0)
    elif convention == "relativistic":
        # v = c (f_rest^2 - f_obs^2) / (f_rest^2 + f_obs^2)
        velocity = SPEED_OF_LIGHT * (ratio**2 - 1.0) / (ratio**2 + 1.0)
    else:
        raise ValueError(f"unknown velocity convention {convention!r}")
    return np.asarray(velocity, dtype=np.float64)


def velocity_to_frequency(
    velocity: NDArray[np.floating] | float,
    *,
    rest_frequency: Hertz = HI_REST_FREQUENCY,
    convention: VelocityConvention = "radio",
) -> NDArray[np.float64]:
    """Convert radial velocity to observed frequency.

    Args:
        velocity: Radial velocity in kilometres per second, positive for
            recession.
        rest_frequency: Rest frequency of the line in hertz.
        convention: ``"radio"``, ``"optical"`` or ``"relativistic"``.

    Returns:
        Observed frequency in hertz.

    Raises:
        ValueError: If the convention is unknown or the velocity is unphysical.
    """
    values = np.asarray(velocity, dtype=np.float64)
    beta = values / SPEED_OF_LIGHT
    if convention == "radio":
        frequency = rest_frequency * (1.0 - beta)
    elif convention == "optical":
        frequency = rest_frequency / (1.0 + beta)
    elif convention == "relativistic":
        if np.any(np.abs(beta) >= 1.0):
            raise ValueError("relativistic convention requires |velocity| < c")
        frequency = rest_frequency * np.sqrt((1.0 - beta) / (1.0 + beta))
    else:
        raise ValueError(f"unknown velocity convention {convention!r}")
    return np.asarray(frequency, dtype=np.float64)


@dataclass(slots=True)
class HISpectrum:
    """An HI spectrum with explicit rest frequency and velocity convention.

    Args:
        dataset: One-dimensional spectrum dataset carrying a ``frequency``
            coordinate and, ideally, ``power_corrected``.
        rest_frequency: Assumed rest frequency in hertz.
        convention: Velocity definition used when building the velocity axis.

    Example:
        >>> hi = HISpectrum(result).to_velocity()
        >>> float(hi.dataset.velocity[0])
    """

    dataset: xr.Dataset
    rest_frequency: Hertz = HI_REST_FREQUENCY
    convention: VelocityConvention = "radio"
    frame: VelocityFrame = "topocentric"

    def __post_init__(self) -> None:
        """Validate the dataset and the requested convention."""
        if "frequency" not in self.dataset.coords:
            raise ValueError("HISpectrum requires a 'frequency' coordinate")
        if self.convention not in ("radio", "optical", "relativistic"):
            raise ValueError(f"unknown velocity convention {self.convention!r}")
        if self.rest_frequency <= 0:
            raise ValueError(f"rest_frequency must be positive, got {self.rest_frequency}")

    @property
    def frequency(self) -> xr.DataArray:
        """Sky frequency coordinate in hertz."""
        return self.dataset["frequency"]

    @property
    def spectrum(self) -> xr.DataArray:
        """Best available power variable."""
        for name in ("power_corrected", "power", "power_raw"):
            if name in self.dataset:
                return self.dataset[name]
        raise ValueError(
            f"dataset has no power variable; found {sorted(map(str, self.dataset.data_vars))}"
        )

    def to_velocity(self, *, convention: VelocityConvention | None = None) -> HISpectrum:
        """Attach a radial velocity coordinate.

        The frequency coordinate stays topocentric; the velocity axis states
        which definition and frame it refers to through attributes.

        Args:
            convention: Override the velocity definition.

        Returns:
            A new :class:`HISpectrum` whose dataset carries a ``velocity``
            coordinate in km/s.
        """
        selected = convention or self.convention
        velocity = frequency_to_velocity(
            self.dataset["frequency"].values,
            rest_frequency=self.rest_frequency,
            convention=selected,
        )
        dataset = self.dataset.assign_coords(velocity=("frequency", velocity))
        dataset["velocity"].attrs["units"] = "km/s"
        dataset["velocity"].attrs["long_name"] = f"radial velocity ({selected})"
        dataset.attrs["velocity_convention"] = selected
        dataset.attrs["velocity_frame"] = self.frame
        dataset.attrs["rest_frequency"] = self.rest_frequency
        return replace(self, dataset=dataset, convention=selected)

    def to_frequency(self) -> HISpectrum:
        """Drop the velocity coordinate.

        Returns:
            A new :class:`HISpectrum` without a ``velocity`` coordinate.
        """
        dataset = self.dataset.drop_vars("velocity", errors="ignore")
        dataset.attrs.pop("velocity_convention", None)
        dataset.attrs.pop("velocity_frame", None)
        return replace(self, dataset=dataset)

    def to_lsrk(
        self,
        observer: Any,
        pointing: Any,
        *,
        obstime: astropy.time.Time | str | None = None,
        convention: VelocityConvention | None = None,
    ) -> HISpectrum:
        """Express velocities in the kinematic local standard of rest.

        The sky frequency coordinate remains topocentric: what changes is the
        velocity attached to each channel, which becomes the LSRK velocity.  The
        applied correction is recorded in the dataset attributes so it can be
        audited.

        Args:
            observer: ``astropy.coordinates.EarthLocation`` or a
                ``(longitude_deg, latitude_deg, height_m)`` tuple.
            pointing: ``astropy.coordinates.SkyCoord`` or a
                ``(ra_deg, dec_deg)`` tuple in ICRS.
            obstime: Observation time; defaults to the dataset ``start``
                attribute, then to the current time.
            convention: Override the velocity definition.

        Returns:
            A new :class:`HISpectrum` in the LSRK frame.

        Raises:
            ImportError: If astropy is not installed.
            ValueError: If the observer or pointing specification is invalid.
        """
        correction = lsrk_correction(observer, pointing, obstime=obstime or self._obstime())
        in_velocity = "velocity" in self.dataset.coords
        current = (
            self.dataset["velocity"].values
            if in_velocity
            else frequency_to_velocity(
                self.dataset["frequency"].values,
                rest_frequency=self.rest_frequency,
                convention=convention or self.convention,
            )
        )
        corrected = np.asarray(current, dtype=np.float64) + correction
        dataset = self.dataset.assign_coords(velocity=("frequency", corrected))
        dataset["velocity"].attrs["units"] = "km/s"
        dataset["velocity"].attrs["long_name"] = "radial velocity (lsrk)"
        dataset.attrs["velocity_convention"] = convention or self.convention
        dataset.attrs["velocity_frame"] = LSRK_FRAME_NAME
        dataset.attrs["rest_frequency"] = self.rest_frequency
        dataset.attrs["lsrk_correction_km_s"] = float(correction)
        dataset.attrs["lsrk_observer"] = _describe(observer)
        dataset.attrs["lsrk_pointing"] = _describe(pointing)
        return replace(
            self,
            dataset=dataset,
            convention=convention or self.convention,
            frame=LSRK_FRAME_NAME,
        )

    def velocity(self) -> xr.DataArray:
        """Return the velocity coordinate, computing it when necessary.

        Returns:
            Velocity in km/s, in the current frame.
        """
        return self.to_velocity().dataset["velocity"]

    def _obstime(self) -> Any:
        """Return the observation time to use for frame corrections."""
        import astropy.time

        recorded = self.dataset.attrs.get("start")
        return astropy.time.Time(recorded) if recorded else astropy.time.Time.now()


def lsrk_correction(
    observer: Any,
    pointing: Any,
    *,
    obstime: Any = None,
) -> KilometresPerSecond:
    """Return the velocity correction towards the LSRK, in km/s.

    The correction combines the barycentric motion of the observatory with the
    projection of the solar motion relative to the kinematic LSR onto the line
    of sight.

    Args:
        observer: ``EarthLocation`` or ``(longitude_deg, latitude_deg, height_m)``.
        pointing: ``SkyCoord`` or ``(ra_deg, dec_deg)`` in ICRS.
        obstime: Observation time; defaults to the current time.

    Returns:
        Velocity to add to a topocentric radio velocity to obtain the LSRK
        velocity.

    Raises:
        ImportError: If astropy is not installed.
        ValueError: If the observer or pointing tuple is malformed.
    """
    try:
        import astropy.units as units
        from astropy.coordinates import EarthLocation, SkyCoord
        from astropy.time import Time
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError("frame corrections require: pip install rfstream[astro]") from exc

    location = (
        observer
        if isinstance(observer, EarthLocation)
        else _earth_location(observer, EarthLocation, units)
    )
    target = pointing if isinstance(pointing, SkyCoord) else _sky_coord(pointing, SkyCoord, units)
    moment = Time(obstime) if obstime is not None else Time.now()

    barycentric = target.radial_velocity_correction(
        kind="barycentric", obstime=moment, location=location
    ).to_value(units.km / units.s)

    apex = SkyCoord(
        l=SOLAR_APEX_GALACTIC[0] * units.deg,
        b=SOLAR_APEX_GALACTIC[1] * units.deg,
        frame="galactic",
    )
    projected = float(apex.cartesian.dot(target.galactic.cartesian))
    return float(barycentric) + SOLAR_LSRK_SPEED * projected


def _earth_location(specification: Any, cls: Any, units: Any) -> Any:
    """Build an ``EarthLocation`` from a ``(lon, lat, height)`` tuple."""
    try:
        longitude, latitude, height = specification
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "observer must be an EarthLocation or a (longitude_deg, latitude_deg, height_m) tuple"
        ) from exc
    return cls.from_geodetic(
        lon=np.deg2rad(float(longitude)),
        lat=np.deg2rad(float(latitude)),
        height=float(height) * units.m,
    )


def _sky_coord(specification: Any, cls: Any, units: Any) -> Any:
    """Build an ICRS ``SkyCoord`` from a ``(ra_deg, dec_deg)`` tuple."""
    try:
        ra, dec = specification
    except (TypeError, ValueError) as exc:
        raise ValueError("pointing must be a SkyCoord or a (ra_deg, dec_deg) tuple") from exc
    return cls(ra=float(ra) * units.deg, dec=float(dec) * units.deg, frame="icrs")


def _describe(value: Any) -> str:
    """Return a compact, serialisable description of an astropy object."""
    frame = getattr(value, "frame", None)
    name = getattr(frame, "name", None)
    if callable(getattr(value, "to_string", None)):
        text = str(value.to_string())
        return f"{text} [{name}]" if name else text
    return str(value)
