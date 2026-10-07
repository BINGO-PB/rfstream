"""Tests for the passband estimate and the useful band selection."""

from __future__ import annotations

import numpy as np
import pytest

from rfstream.analysis.bandpass import (
    bandpass_range,
    bandpass_response,
    bandpass_window,
)
from rfstream.analysis.rfi import remove_peaks

FREQUENCY = np.linspace(-1.2e6, 1.2e6, 4096)


def response_shape(size: int = 4096, *, edge: float = 0.75, depth: float = 0.75) -> np.ndarray:
    """Return a flat-top passband with a smooth roll-off, in relative units.

    The shape mimics the measured R820T response: a plateau out to ``edge`` of the
    half band and a fall of ``depth`` towards the edge, without any peak.
    """
    x = np.abs(np.linspace(-1.0, 1.0, size))
    u = np.clip((x - edge) / (1.0 - edge), 0.0, 1.0)
    return 1.0 - depth * u**3


def test_the_response_follows_the_curve_of_a_noisy_bandpass() -> None:
    bandpass = response_shape()
    noisy = bandpass + np.random.default_rng(7).normal(0.0, 0.02, bandpass.size)
    estimate = bandpass_response(noisy, window=401)
    assert estimate.size == bandpass.size
    assert np.mean(np.abs(estimate - bandpass)) < 0.01
    assert estimate.min() > 0.2


def test_a_strong_carrier_does_not_bend_the_response() -> None:
    bandpass = response_shape()
    loud = bandpass.copy()
    loud[2000:2021] = 58.0  # the DC spur of the real product, 21 channels wide
    masked = bandpass_response(loud, window=401, mask=remove_peaks(loud, window=51))
    assert abs(masked[2010] - bandpass[2010]) < 0.02
    assert masked[500] == pytest.approx(bandpass[500], abs=0.02)


def test_the_flat_top_is_kept_and_the_roll_off_is_dropped() -> None:
    response = response_shape()
    kept = bandpass_window(response, level=0.9)
    low, high = bandpass_range(FREQUENCY, kept)
    assert kept[kept.size // 2], "the top of the band is kept"
    assert not kept[0], "the roll-off is dropped"
    assert not kept[-1], "the roll-off is dropped"
    assert np.all(np.diff(np.flatnonzero(kept)) == 1), "the selected band is one interval"
    assert 0.4e6 < -low < 1.2e6
    assert 0.4e6 < high < 1.2e6


def test_a_level_of_one_keeps_only_the_plateau() -> None:
    response = np.array([0.2, 1.0, 1.0, 0.2])
    assert bandpass_window(response, level=1.0).tolist() == [False, True, True, False]


def test_the_maximum_reference_stops_earlier_on_a_wiggly_plateau() -> None:
    # A response estimated from a real product is not perfectly flat on top.  With
    # the robust median as reference the walk keeps the plateau; 90 % of the
    # maximum stops at the first channel that drops below the noisier bound.
    response = response_shape() + np.random.default_rng(11).normal(0.0, 0.01, 4096)
    by_median = bandpass_window(response, level=0.9)
    by_max = bandpass_window(response, level=0.9, reference="max")
    assert by_max.sum() < by_median.sum()
    assert np.all(np.diff(np.flatnonzero(by_median)) == 1)
    assert np.all(np.diff(np.flatnonzero(by_max)) == 1)


def test_a_flat_response_keeps_everything() -> None:
    assert bandpass_window(np.full(64, 2.5e-8), level=0.9).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"level": 0.0}, r"in \(0, 1\]"),
        ({"level": 1.5}, r"in \(0, 1\]"),
        ({"reference": "mean"}, "unknown reference"),
    ],
)
def test_invalid_window_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bandpass_window(np.ones(16), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window": 100}, "odd"),
        ({"window": 1}, "at least three"),
        ({"mask": np.ones(8, dtype=bool)}, "does not match"),
    ],
)
def test_invalid_response_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bandpass_response(np.ones(16), **kwargs)  # type: ignore[arg-type]


def test_two_dimensional_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        bandpass_response(np.ones((2, 3)))
    with pytest.raises(ValueError, match="one-dimensional"):
        bandpass_window(np.ones((2, 3)))


def test_a_negative_response_has_no_fraction() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        bandpass_window(np.array([-2.0, -1.0, -3.0]))


def test_the_range_needs_a_selection() -> None:
    with pytest.raises(ValueError, match="selects no channel"):
        bandpass_range(FREQUENCY, np.zeros(FREQUENCY.size, dtype=bool))
    with pytest.raises(ValueError, match="does not match"):
        bandpass_range(FREQUENCY, np.ones(3, dtype=bool))
