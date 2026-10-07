"""Tests for the RFI peak flagging."""

from __future__ import annotations

import numpy as np
import pytest

from rfstream.analysis.rfi import DEFAULT_PEAK_WINDOW, remove_peaks

RNG = np.random.default_rng(20260927)


def smooth_bandpass(size: int = 4096, *, depth: float = 0.6) -> np.ndarray:
    """Return a quadratic passband with a rounded top, in relative units."""
    x = np.linspace(-1.0, 1.0, size)
    return 1.0 + depth * x**2


def test_a_narrow_peak_is_flagged_and_the_floor_is_not() -> None:
    floor = np.ones(2000) * 1e-8
    floor[1000] = 4e-7
    mask = remove_peaks(floor, window=DEFAULT_PEAK_WINDOW)
    assert mask.dtype == np.bool_
    assert mask[1000]
    assert mask.sum() == 1


def test_a_smooth_bandpass_triggers_nothing() -> None:
    bandpass = smooth_bandpass() + RNG.normal(0.0, 0.01, 4096)
    mask = remove_peaks(bandpass, window=101, threshold=1.5)
    assert mask.sum() == 0, "the roll-off of the band is not RFI"


def test_a_science_line_below_the_threshold_survives() -> None:
    # A 50 kHz wide line 20 % above the floor of a 1750 kHz band: it is narrow
    # enough to be a peak, but the test is relative, so it must survive.
    bandpass = smooth_bandpass()
    x = np.linspace(-1.0, 1.0, 4096)
    line = 0.2 * np.exp(-0.5 * (x / 0.03) ** 2)
    mask = remove_peaks(bandpass + line, window=101, threshold=1.5)
    assert mask.sum() == 0


def test_a_peak_as_wide_as_the_dc_spur_is_flagged_by_the_iterations() -> None:
    # 21 channels is what the RTL-SDR DC spur spans at 586 Hz per channel.
    floor = np.ones(1024)
    floor[500:521] = 58.0
    mask = remove_peaks(floor, window=51, threshold=1.5, iterations=3)
    assert mask[500:521].all()


def test_a_broadband_burst_is_flagged_along_time() -> None:
    cube = RNG.normal(1.0, 0.02, (60, 512))
    cube[30, :] += 1.0  # one row 100 % above the level: impulsive, not narrow
    mask = remove_peaks(cube, axis=0, window=15, threshold=1.5)
    assert mask[30, :].all()
    assert mask.sum() == 512
    assert mask.mean(axis=1)[30] == 1.0
    assert mask.mean() == pytest.approx(512 / (60 * 512))


def test_a_narrow_carrier_is_flagged_along_frequency() -> None:
    cube = RNG.normal(1.0, 0.02, (60, 512))
    cube[:, 200] += 5.0
    mask = remove_peaks(cube, axis=1, window=31, threshold=1.5)
    assert mask[:, 200].all()
    assert mask.sum() == 60


def test_the_last_axis_is_the_default() -> None:
    cube = RNG.normal(1.0, 0.02, (8, 256))
    cube[:, 100] += 5.0
    assert np.array_equal(remove_peaks(cube, window=31), remove_peaks(cube, axis=-1, window=31))


def test_a_non_positive_level_is_never_flagged() -> None:
    # A baseline-subtracted spectrum crosses zero: a ratio to the local level is
    # meaningless there and the channel must be left alone.
    residual = RNG.normal(0.0, 1.0, 512)
    assert not remove_peaks(residual, window=51, threshold=1.5).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window": 100}, "odd"),
        ({"window": 1}, "at least three"),
        ({"threshold": 1.0}, "greater than one"),
        ({"iterations": 0}, "at least 1"),
        ({"axis": 3}, "out of range"),
    ],
)
def test_invalid_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        remove_peaks(np.ones(64), **kwargs)  # type: ignore[arg-type]


def test_scalar_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one dimension"):
        remove_peaks(np.float64(1.0))
