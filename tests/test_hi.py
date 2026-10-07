"""Tests for the HI 21-cm line science layer."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("xarray")

import xarray as xr

from rfstream.analysis.baseline import remove_baseline
from rfstream.analysis.schema import spectrum_dataset
from rfstream.astronomy.hi import (
    HI_REST_FREQUENCY,
    SPEED_OF_LIGHT,
    HISpectrum,
    frequency_to_velocity,
    lsrk_correction,
    velocity_to_frequency,
)

FREQUENCY = np.linspace(1_420_000_000.0, 1_420_800_000.0, 512)


@pytest.fixture
def spectrum() -> xr.Dataset:
    """A synthetic HI spectrum centred on the rest frequency."""
    line = 1.0 + 0.5 * np.exp(-0.5 * ((FREQUENCY - HI_REST_FREQUENCY) / 30e3) ** 2)
    return spectrum_dataset(line, frequency=FREQUENCY, attrs={"observation_id": "hi-test"})


def test_rest_frequency_constant() -> None:
    assert pytest.approx(1_420_405_751.768) == HI_REST_FREQUENCY
    assert pytest.approx(299_792.458) == SPEED_OF_LIGHT


def test_velocity_sign_convention_is_recession_positive() -> None:
    rest = HI_REST_FREQUENCY
    assert frequency_to_velocity(rest)[()] == pytest.approx(0.0)
    assert frequency_to_velocity(rest * 0.999)[()] > 0
    assert frequency_to_velocity(rest * 1.001)[()] < 0


def test_radio_velocity_matches_closed_form() -> None:
    frequency = HI_REST_FREQUENCY * (1.0 - 100.0 / SPEED_OF_LIGHT)
    assert frequency_to_velocity(frequency)[()] == pytest.approx(100.0, abs=1e-9)


@pytest.mark.parametrize("convention", ["radio", "optical", "relativistic"])
def test_velocity_round_trip(convention: str) -> None:
    velocity = np.linspace(-500.0, 500.0, 21)
    frequency = velocity_to_frequency(velocity, convention=convention)  # type: ignore[arg-type]
    recovered = frequency_to_velocity(frequency, convention=convention)  # type: ignore[arg-type]
    assert np.allclose(recovered, velocity, atol=1e-9)


def test_conventions_differ_at_high_velocity() -> None:
    frequency = velocity_to_frequency(np.array([300.0]), convention="radio")
    radio = frequency_to_velocity(frequency, convention="radio")
    optical = frequency_to_velocity(frequency, convention="optical")
    assert radio[0] == pytest.approx(300.0, abs=1e-9)
    assert abs(float(optical[0]) - 300.0) > 0.1


def test_invalid_convention_and_frequency() -> None:
    with pytest.raises(ValueError, match="unknown velocity convention"):
        frequency_to_velocity(HI_REST_FREQUENCY, convention="galilean")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be positive"):
        frequency_to_velocity(0.0)
    with pytest.raises(ValueError, match="rest_frequency must be positive"):
        frequency_to_velocity(HI_REST_FREQUENCY, rest_frequency=0.0)


def test_to_velocity_attaches_coordinate_and_attributes(spectrum: xr.Dataset) -> None:
    hi = HISpectrum(spectrum).to_velocity()
    velocity = hi.dataset["velocity"]

    assert velocity.dims == ("frequency",)
    assert velocity.attrs["units"] == "km/s"
    assert hi.dataset.attrs["velocity_convention"] == "radio"
    assert hi.dataset.attrs["velocity_frame"] == "topocentric"
    assert hi.dataset.attrs["rest_frequency"] == pytest.approx(HI_REST_FREQUENCY)

    centre = int(np.argmin(np.abs(FREQUENCY - HI_REST_FREQUENCY)))
    assert float(velocity.values[centre]) == pytest.approx(0.0, abs=1.0)
    assert float(velocity.values[0]) > 0


def test_to_velocity_is_not_destructive(spectrum: xr.Dataset) -> None:
    original = spectrum.copy(deep=True)
    hi = HISpectrum(spectrum).to_velocity()
    assert "velocity" not in spectrum.coords
    xr.testing.assert_identical(spectrum, original)
    assert np.allclose(hi.dataset["power_raw"].values, original["power_raw"].values)


def test_to_velocity_preserves_the_baseline_result(spectrum: xr.Dataset) -> None:
    result = remove_baseline(spectrum, degree=2, method="polynomial")
    hi = HISpectrum(result).to_velocity(convention="optical")
    assert hi.dataset.attrs["velocity_convention"] == "optical"
    assert "power_corrected" in hi.dataset
    assert "velocity" in hi.dataset.coords


def test_to_frequency_removes_the_coordinate(spectrum: xr.Dataset) -> None:
    hi = HISpectrum(spectrum).to_velocity()
    back = hi.to_frequency()
    assert "velocity" not in back.dataset.coords
    assert "velocity_convention" not in back.dataset.attrs


def test_velocity_helper_computes_on_demand(spectrum: xr.Dataset) -> None:
    hi = HISpectrum(spectrum)
    assert "velocity" in hi.velocity().coords or hi.velocity().dims == ("frequency",)


def test_hispectrum_validates_input() -> None:
    with pytest.raises(ValueError, match="'frequency' coordinate"):
        HISpectrum(xr.Dataset({"power_raw": ("channel", np.ones(4))}))
    with pytest.raises(ValueError, match="unknown velocity convention"):
        HISpectrum(spectrum_dataset(np.ones(4), frequency=np.arange(4.0)), convention="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rest_frequency must be positive"):
        HISpectrum(spectrum_dataset(np.ones(4), frequency=np.arange(4.0)), rest_frequency=0.0)


def test_spectrum_property_prefers_corrected(spectrum: xr.Dataset) -> None:
    result = remove_baseline(spectrum, degree=2)
    hi = HISpectrum(result)
    assert hi.spectrum.identical(result.power_corrected)


astropy = pytest.importorskip("astropy", reason="LSRK tests need astropy")


def test_lsrk_correction_has_expected_magnitude() -> None:
    from astropy.time import Time

    correction = lsrk_correction(
        (21.4283, -30.7215, 1050.0),  # MeerKAT site
        (266.4051, -28.9362),  # Galactic centre
        obstime=Time("2026-09-26T22:00:00"),
    )
    assert -60.0 < correction < 60.0
    assert correction != 0.0


def test_lsrk_correction_accepts_astropy_objects() -> None:
    import astropy.units as units
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time

    location = EarthLocation.from_geodetic(
        lon=21.4283 * units.deg, lat=-30.7215 * units.deg, height=1050 * units.m
    )
    target = SkyCoord(ra=266.4051 * units.deg, dec=-28.9362 * units.deg, frame="icrs")
    correction = lsrk_correction(location, target, obstime=Time("2026-09-26T22:00:00"))
    assert np.isfinite(correction)


def test_lsrk_correction_rejects_bad_specifications() -> None:
    from astropy.time import Time

    with pytest.raises(ValueError, match="observer must be"):
        lsrk_correction(21.4, (266.4, -28.9), obstime=Time("2026-09-26T22:00:00"))
    with pytest.raises(ValueError, match="pointing must be"):
        lsrk_correction((21.4, -30.7, 1050.0), 266.4, obstime=Time("2026-09-26T22:00:00"))


def test_to_lsrk_shifts_velocity_and_records_the_correction(spectrum: xr.Dataset) -> None:
    import astropy.units as units
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time

    location = EarthLocation.from_geodetic(
        lon=21.4283 * units.deg, lat=-30.7215 * units.deg, height=1050 * units.m
    )
    target = SkyCoord(ra=266.4051 * units.deg, dec=-28.9362 * units.deg, frame="icrs")
    moment = Time("2026-09-26T22:00:00")

    topocentric = HISpectrum(spectrum).to_velocity()
    lsrk = topocentric.to_lsrk(location, target, obstime=moment)

    correction = lsrk.dataset.attrs["lsrk_correction_km_s"]
    difference = lsrk.dataset["velocity"].values - topocentric.dataset["velocity"].values
    assert np.allclose(difference, correction)
    assert lsrk.dataset.attrs["velocity_frame"] == "lsrk"
    assert lsrk.frame == "lsrk"
    assert "MeerKAT" not in str(lsrk.dataset.attrs["lsrk_observer"])  # no site name leaks
    assert "icrs" in str(lsrk.dataset.attrs["lsrk_pointing"]).lower()


def test_to_lsrk_uses_dataset_start_when_obstime_is_omitted(
    spectrum: xr.Dataset,
) -> None:
    from astropy.coordinates import SkyCoord

    spectrum.attrs["start"] = "2026-09-26T22:00:00"
    target = SkyCoord(ra=266.4051, dec=-28.9362, unit="deg", frame="icrs")
    hi = HISpectrum(spectrum).to_lsrk((21.4283, -30.7215, 1050.0), target)
    assert "lsrk_correction_km_s" in hi.dataset.attrs


def test_to_lsrk_works_without_a_previous_velocity_axis(spectrum: xr.Dataset) -> None:
    from astropy.coordinates import SkyCoord

    target = SkyCoord(ra=266.4051, dec=-28.9362, unit="deg", frame="icrs")
    hi = HISpectrum(spectrum).to_lsrk((21.4283, -30.7215, 1050.0), target)
    assert hi.dataset["velocity"].dims == ("frequency",)
    assert hi.dataset.attrs["velocity_convention"] == "radio"
