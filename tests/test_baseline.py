"""Tests for baseline estimation and non-destructive removal."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("xarray")

import xarray as xr

from rfstream.analysis.baseline import (
    arpls_baseline,
    channel_mask,
    hot_cold_calibration,
    median_filter,
    remove_baseline,
)
from rfstream.analysis.schema import spectrum_dataset

N_CHANNELS = 2048
FREQUENCY = np.linspace(1_420_000_000.0, 1_421_000_000.0, N_CHANNELS)
LINE_FREQUENCY = 1_420_400_000.0
LINE_WIDTH = 20e3
LINE_AMPLITUDE = 5.0
NOISE = 0.02


def synthetic_spectrum(*, seed: int = 4) -> tuple[xr.Dataset, np.ndarray]:
    """Return a spectrum with a quadratic baseline plus a Gaussian line."""
    rng = np.random.default_rng(seed)
    baseline = 1.0 + 0.4 * ((FREQUENCY - FREQUENCY.mean()) / 1e6) ** 2
    line = LINE_AMPLITUDE * np.exp(-0.5 * ((FREQUENCY - LINE_FREQUENCY) / LINE_WIDTH) ** 2)
    noise = rng.normal(scale=NOISE, size=N_CHANNELS)
    dataset = spectrum_dataset(
        baseline + line + noise,
        frequency=FREQUENCY,
        attrs={"center_frequency": 1_420_500_000.0, "observation_id": "baseline-test"},
    )
    return dataset, line


def test_channel_mask_intervals() -> None:
    mask = channel_mask(FREQUENCY, exclude=[(LINE_FREQUENCY - 50e3, LINE_FREQUENCY + 50e3)])
    assert mask.dtype == bool
    assert mask.sum() > 0
    assert mask[np.argmin(np.abs(FREQUENCY - LINE_FREQUENCY))]

    assert not channel_mask(FREQUENCY).any()
    assert not channel_mask(FREQUENCY, exclude=[(0.0, 1.0)]).any()


def test_median_filter_ignores_masked_channels() -> None:
    values = np.zeros(101)
    values[48:53] = 100.0
    invalid = np.zeros(101, dtype=bool)
    invalid[48:53] = True
    smoothed = median_filter(values, window=9, invalid=invalid)
    assert np.allclose(smoothed, 0.0, atol=1e-9)


def test_median_filter_validates_window() -> None:
    with pytest.raises(ValueError, match="window must be odd"):
        median_filter(np.zeros(10), window=4)


def test_polynomial_baseline_recovers_the_line() -> None:
    dataset, line = synthetic_spectrum()
    result = remove_baseline(
        dataset,
        method="polynomial",
        degree=3,
        mask=[(LINE_FREQUENCY - 100e3, LINE_FREQUENCY + 100e3)],
    )

    assert set(result.data_vars) >= {"power_raw", "baseline", "power_corrected", "masked"}
    assert result.attrs["baseline_method"] == "polynomial"
    assert result.attrs["baseline_degree"] == 3
    assert result.attrs["observation_id"] == "baseline-test"
    assert result.attrs["baseline_n_excluded"] > 0

    corrected = result.power_corrected.values
    inside = np.abs(FREQUENCY - LINE_FREQUENCY) < LINE_WIDTH
    outside = np.abs(FREQUENCY - LINE_FREQUENCY) > 200e3

    assert np.allclose(corrected[outside], 0.0, atol=5 * NOISE)
    assert corrected[inside].max() == pytest.approx(LINE_AMPLITUDE, rel=0.1)

    line_energy = np.trapezoid(line, FREQUENCY)
    recovered = np.trapezoid(corrected, FREQUENCY)
    assert recovered == pytest.approx(line_energy, rel=0.05)


def test_polynomial_baseline_keeps_raw_data() -> None:
    dataset, _ = synthetic_spectrum()
    result = remove_baseline(dataset, degree=2)
    assert np.allclose(result.power_raw.values, dataset.power_raw.values)
    assert np.allclose(
        result.power_corrected.values,
        result.power_raw.values - result.baseline.values,
    )


def test_median_baseline_recovers_the_line() -> None:
    dataset, _line = synthetic_spectrum()
    result = remove_baseline(
        dataset,
        method="median",
        window=51,
        mask=[(LINE_FREQUENCY - 100e3, LINE_FREQUENCY + 100e3)],
    )
    assert result.attrs["baseline_method"] == "median"
    corrected = result.power_corrected.values
    inside = np.abs(FREQUENCY - LINE_FREQUENCY) < LINE_WIDTH
    assert corrected[inside].max() == pytest.approx(LINE_AMPLITUDE, rel=0.2)
    assert np.allclose(corrected[np.abs(FREQUENCY - LINE_FREQUENCY) > 200e3], 0.0, atol=5 * NOISE)


def test_none_method_returns_zero_baseline() -> None:
    dataset, _ = synthetic_spectrum()
    result = remove_baseline(dataset, method="none")
    assert np.allclose(result.baseline.values, 0.0)
    assert np.allclose(result.power_corrected.values, dataset.power_raw.values)


def test_boolean_mask_is_accepted() -> None:
    dataset, _ = synthetic_spectrum()
    mask = np.zeros(N_CHANNELS, dtype=bool)
    mask[np.argmin(np.abs(FREQUENCY - LINE_FREQUENCY))] = True
    result = remove_baseline(dataset, degree=2, mask=mask)
    assert result.masked.values.sum() == 1


def test_data_array_input_is_supported() -> None:
    dataset, _ = synthetic_spectrum()
    result = remove_baseline(dataset.power_raw, degree=2)
    assert "power_corrected" in result


def test_dataset_with_power_variable_is_supported() -> None:
    waterfall = xr.Dataset(
        {"power": (("time", "frequency"), np.ones((3, N_CHANNELS)))},
        coords={"time": np.arange(3.0), "frequency": FREQUENCY},
    )
    result = remove_baseline(waterfall.power.mean("time"), degree=2)
    assert "power_corrected" in result
    assert result.attrs["baseline_method"] == "polynomial"


def test_velocity_coordinate_is_preserved() -> None:
    dataset, _ = synthetic_spectrum()
    dataset = dataset.assign_coords(velocity=("frequency", np.linspace(-100.0, 100.0, N_CHANNELS)))
    result = remove_baseline(dataset, degree=2)
    assert np.allclose(result.velocity.values, dataset.velocity.values)


def test_two_dimensional_input_is_rejected() -> None:
    spectrogram = xr.Dataset(
        {"power": (("time", "frequency"), np.ones((4, N_CHANNELS)))},
        coords={"frequency": FREQUENCY},
    )
    with pytest.raises(TypeError, match="one-dimensional spectrum"):
        remove_baseline(spectrogram)


def test_unknown_method_and_missing_coordinate() -> None:
    dataset, _ = synthetic_spectrum()
    with pytest.raises(ValueError, match="unknown baseline method"):
        remove_baseline(dataset, method="spline")  # type: ignore[arg-type]
    bare = xr.Dataset({"power": ("channel", np.ones(8))})
    with pytest.raises(ValueError, match="no 'channel' coordinate"):
        remove_baseline(bare)


def test_polynomial_requires_enough_channels() -> None:
    small = spectrum_dataset(np.ones(3), frequency=np.arange(3.0))
    with pytest.raises(ValueError, match="need at least 4 channels"):
        remove_baseline(small, degree=3)


def test_mask_shape_is_validated() -> None:
    dataset, _ = synthetic_spectrum()
    with pytest.raises(ValueError, match="mask shape"):
        remove_baseline(dataset, mask=np.ones(4, dtype=bool))


def test_arpls_baseline_follows_the_lower_envelope() -> None:
    dataset, _line = synthetic_spectrum()
    result = remove_baseline(dataset, method="arpls", lam=1e5)

    assert result.attrs["baseline_method"] == "arpls"
    assert result.attrs["baseline_lam"] == 1e5

    corrected = result.power_corrected.values
    inside = np.abs(FREQUENCY - LINE_FREQUENCY) < LINE_WIDTH
    outside = np.abs(FREQUENCY - LINE_FREQUENCY) > 200e3
    # The line survives without being told where it is...
    assert corrected[inside].max() == pytest.approx(LINE_AMPLITUDE, rel=0.15)
    # ...and the rest of the band collapses onto zero.
    assert np.allclose(corrected[outside], 0.0, atol=10 * NOISE)


def test_arpls_removes_wide_structures_the_polynomial_cannot() -> None:
    baseline = 1.0 + 0.42 * ((FREQUENCY - FREQUENCY.mean()) / 1e6) ** 2
    broad = 3.0 * np.exp(-0.5 * ((FREQUENCY - 1_420_500_000.0) / 250e3) ** 2)
    dataset = spectrum_dataset(baseline + broad, frequency=FREQUENCY)

    result = remove_baseline(dataset, method="arpls", lam=1e6)
    corrected = result.power_corrected.values
    peak = corrected[np.argmin(np.abs(FREQUENCY - 1_420_500_000.0))]
    assert peak == pytest.approx(3.0, rel=0.2)
    edges = corrected[FREQUENCY < 1_420_050_000.0]
    assert np.abs(edges).max() < 0.4


def test_arpls_ignores_invalid_channels() -> None:
    values = np.ones(64)
    values[30:34] = 100.0
    invalid = np.zeros(64, dtype=bool)
    invalid[30:34] = True
    baseline = arpls_baseline(values, lam=1e3, invalid=invalid)
    assert np.allclose(baseline, 1.0, atol=0.05)


def test_arpls_default_keeps_a_broad_line_on_a_smooth_bandpass() -> None:
    """The default must follow the bandpass without eating a 300 kHz line.

    Both failure modes are covered: a penalty that is too soft follows the line
    (recovered collapses), and one that is too stiff flattens the bandpass
    (span collapses).
    """
    frequency = np.linspace(1_420_405_751.0 - 1.2e6, 1_420_405_751.0 + 1.2e6, 4096)
    offset = frequency - 1_420_405_751.0
    bandpass = 1.0 + 1.6 * (offset / 1.2e6) ** 2
    sigma = 300e3 / (2 * np.sqrt(2 * np.log(2)))
    line = 0.9 * np.exp(-0.5 * (offset / sigma) ** 2)
    spectrum = spectrum_dataset(bandpass + line, frequency=frequency)
    centre = int(np.argmin(np.abs(offset)))

    result = remove_baseline(spectrum, method="arpls")

    recovered = result.power_corrected.values[centre]
    assert recovered > 0.7 * 0.9, f"default lam ate the line: recovered {recovered:.3f}"

    smooth = median_filter(result.baseline.values, window=301)
    span = float(smooth.max() - smooth.min())
    bandpass_span = float(bandpass.max() - bandpass.min())
    assert span > 0.8 * bandpass_span, f"default lam flattened the bandpass: span {span:.3f}"


def test_arpls_default_keeps_a_narrow_hi_line() -> None:
    """A 50 kHz HI line on a curved bandpass is the commissioning case."""
    frequency = np.linspace(1_420_405_751.0 - 1.2e6, 1_420_405_751.0 + 1.2e6, 4096)
    offset = frequency - 1_420_405_751.0
    bandpass = 1.0 + 0.35 * (offset / 1.2e6) ** 2 + 0.05 * np.sin(2 * np.pi * offset / 1.2e6)
    sigma = 50e3 / (2 * np.sqrt(2 * np.log(2)))
    line = 0.8 * np.exp(-0.5 * (offset / sigma) ** 2)
    spectrum = spectrum_dataset(bandpass + line, frequency=frequency)
    centre = int(np.argmin(np.abs(offset)))

    result = remove_baseline(spectrum, method="arpls")

    recovered = result.power_corrected.values[centre]
    assert recovered > 0.9 * 0.8, f"default lam ate the HI line: recovered {recovered:.3f}"

    smooth = median_filter(result.baseline.values, window=301)
    span = float(smooth.max() - smooth.min())
    bandpass_span = float(bandpass.max() - bandpass.min())
    assert span > 0.9 * bandpass_span, f"default lam flattened the bandpass: span {span:.3f}"


def test_arpls_validates_its_parameters() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        arpls_baseline(np.ones((4, 4)))
    with pytest.raises(ValueError, match="at least 5 channels"):
        arpls_baseline(np.ones(4))
    with pytest.raises(ValueError, match="lam must be positive"):
        arpls_baseline(np.ones(32), lam=0.0)
    with pytest.raises(ValueError, match="ratio must be in"):
        arpls_baseline(np.ones(32), ratio=1.5)
    with pytest.raises(ValueError, match="iterations must be at least 1"):
        arpls_baseline(np.ones(32), iterations=0)


def test_hot_cold_calibration_recovers_gain_and_temperature() -> None:
    gain = 2.0 + 0.1 * np.sin(np.linspace(0.0, 3.0, N_CHANNELS))
    t_sys = 28.0
    hot = gain * (t_sys + 300.0)
    cold = gain * (t_sys + 10.0)

    recovered_gain, recovered_t_sys = hot_cold_calibration(hot, cold, t_hot=300.0, t_cold=10.0)
    assert np.allclose(recovered_gain, gain)
    assert np.allclose(recovered_t_sys, t_sys)

    with pytest.raises(ValueError, match="must differ"):
        hot_cold_calibration(hot, cold, t_hot=10.0, t_cold=10.0)
    with pytest.raises(ValueError, match="does not match"):
        hot_cold_calibration(hot, cold[:-1], t_hot=300.0, t_cold=10.0)


def test_cold_load_removes_the_instrumental_bandpass() -> None:
    bandpass = 1.0 + 0.5 * np.sin(np.linspace(0.0, 3.0 * np.pi, N_CHANNELS))
    rng = np.random.default_rng(12)
    line = LINE_AMPLITUDE * np.exp(-0.5 * ((FREQUENCY - LINE_FREQUENCY) / LINE_WIDTH) ** 2)
    noise = rng.normal(scale=NOISE, size=N_CHANNELS)
    cold = spectrum_dataset(bandpass, frequency=FREQUENCY)
    sky = spectrum_dataset(2.5 * bandpass + line + noise, frequency=FREQUENCY)

    result = remove_baseline(sky, method="cold", cold=cold)

    assert result.attrs["calibration"] == "cold_load"
    assert result.attrs["baseline_scale"] == pytest.approx(2.5, rel=2e-2)
    corrected = result.power_corrected.values
    outside = np.abs(FREQUENCY - LINE_FREQUENCY) > 200e3
    assert np.abs(corrected[outside]).max() < 5 * NOISE
    assert corrected[np.abs(FREQUENCY - LINE_FREQUENCY) < LINE_WIDTH].max() == pytest.approx(
        LINE_AMPLITUDE, rel=0.15
    )


def test_cold_name_is_resolved_through_the_catalogue() -> None:
    bandpass = 1.0 + 0.2 * np.sin(np.linspace(0.0, 3.0, N_CHANNELS))
    cold = spectrum_dataset(bandpass, frequency=FREQUENCY)
    sky = spectrum_dataset(3.0 * cold.power_raw.values, frequency=FREQUENCY)

    class _Resolver:
        def spectrum(self, name: str) -> xr.Dataset:
            assert name == "cold_load"
            return cold

    result = remove_baseline(sky, method="cold", cold="cold_load", catalog=_Resolver())
    assert result.attrs["baseline_reference"] == "cold_load"
    assert np.abs(result.power_corrected.values).max() < 1e-9

    with pytest.raises(ValueError, match="pass catalog="):
        remove_baseline(sky, method="cold", cold="cold_load")


def test_cold_requires_a_reference_and_matching_axis() -> None:
    dataset, _ = synthetic_spectrum()
    with pytest.raises(ValueError, match="requires cold="):
        remove_baseline(dataset, method="cold")

    short = spectrum_dataset(np.ones(16), frequency=np.arange(16.0))
    with pytest.raises(ValueError, match="channels, the spectrum has"):
        remove_baseline(dataset, method="cold", cold=short)

    shifted = spectrum_dataset(np.ones(N_CHANNELS), frequency=FREQUENCY + 5e6)
    with pytest.raises(ValueError, match="frequency axis does not match"):
        remove_baseline(dataset, method="cold", cold=shifted)


def test_cold_hot_calibration_yields_antenna_temperature() -> None:
    gain = 2.0 + 0.3 * np.sin(np.linspace(0.0, 3.0 * np.pi, N_CHANNELS))
    t_sys = 25.0
    line_kelvin = 4.0 * np.exp(-0.5 * ((FREQUENCY - LINE_FREQUENCY) / LINE_WIDTH) ** 2)
    hot = spectrum_dataset(gain * (t_sys + 300.0), frequency=FREQUENCY)
    cold = spectrum_dataset(gain * (t_sys + 10.0), frequency=FREQUENCY)
    sky = spectrum_dataset(gain * (t_sys + 5.0 + line_kelvin), frequency=FREQUENCY)

    result = remove_baseline(
        sky,
        method="cold",
        cold=cold,
        hot=hot,
        t_cold=10.0,
        t_hot=300.0,
    )

    assert result.attrs["calibration"] == "hot_cold"
    assert result.attrs["calibration_gain"] == pytest.approx(2.0, rel=0.2)
    assert result.attrs["system_temperature"] == pytest.approx(t_sys, rel=0.05)

    temperature = result.temperature.values
    assert temperature.min() == pytest.approx(5.0, abs=0.5)
    assert temperature.max() == pytest.approx(9.0, rel=0.1)

    with pytest.raises(ValueError, match="requires both t_hot= and t_cold="):
        remove_baseline(sky, method="cold", cold=cold, hot=hot)
