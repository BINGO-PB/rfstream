"""Tests for the fake source."""

from __future__ import annotations

import numpy as np
import pytest

from rfstream.fake import CU8_PEAK, FakeStream


def test_fake_shape_dtype_and_continuity() -> None:
    stream = FakeStream(seed=1)
    stream.start()
    first = stream.read(4096)
    second = stream.read(4096)
    stream.stop()

    assert first.samples.shape == (4096, 2)
    assert first.samples.dtype == np.uint8
    assert second.sample_index == 4096
    assert first.sequence is None
    assert first.lost_packets == 0
    assert first.metadata["source"] == "fake"


def test_fake_is_deterministic_for_a_given_seed() -> None:
    first = FakeStream(seed=42)
    second = FakeStream(seed=42)
    first.start()
    second.start()
    assert np.array_equal(first.read(2048).samples, second.read(2048).samples)


def test_fake_samples_stay_inside_quantisation_range() -> None:
    stream = FakeStream(seed=9)
    stream.start()
    samples = stream.read(8192).samples.astype(np.int16) - 127
    assert np.max(np.abs(samples)) <= CU8_PEAK + 1


def test_fake_requires_start_and_positive_size() -> None:
    stream = FakeStream(seed=0)
    with pytest.raises(RuntimeError, match="not active"):
        stream.read(16)
    stream.start()
    with pytest.raises(ValueError, match="nsamples must be positive"):
        stream.read(0)
    stream.stop()


def test_fake_spectrum_peak_matches_requested_offset() -> None:
    stream = FakeStream(
        seed=4,
        sample_rate=2.4e6,
        center_frequency=1_420_000_000.0,
        signal_frequency=1_420_400_000.0,
        signal_fwhm=50e3,
    )
    stream.start()
    size = 1 << 16
    samples = stream.read(size).samples.astype(np.float64)
    stream.stop()

    iq = (samples - 127.5) / 127.5
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq[:, 0] + 1j * iq[:, 1]))) ** 2
    frequencies = (
        np.fft.fftshift(np.fft.fftfreq(size, d=1.0 / stream.sample_rate)) + stream.center_frequency
    )
    window = np.abs(frequencies - 1_420_400_000.0) < 100e3
    centroid = np.sum(frequencies[window] * spectrum[window]) / np.sum(spectrum[window])
    assert centroid == pytest.approx(1_420_400_000.0, abs=3e3)
