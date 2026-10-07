"""Tests for the streaming IQ integrator used by live flows."""

from __future__ import annotations

import numpy as np
import pytest

from rfstream.analysis.live import IntegratedSpectrum, IQIntegrator


def tone(frequency: float, sample_rate: float, count: int, amplitude: float = 0.5):
    """Return a complex tone of ``count`` samples at ``frequency`` hertz."""
    time = np.arange(count) / sample_rate
    return (amplitude * np.exp(2j * np.pi * frequency * time)).astype(np.complex64)


def test_single_frame_is_integrated_and_located() -> None:
    sample_rate = 1e6
    integrator = IQIntegrator(sample_rate=sample_rate, fft_size=64, integration=None)

    rows = integrator.push(tone(sample_rate / 8, sample_rate, 64))

    assert len(rows) == 1
    row = rows[0]
    assert isinstance(row, IntegratedSpectrum)
    assert row.n_spectra == 1
    assert row.power.shape == (64,)
    assert integrator.frequency.shape == (64,)
    peak = int(row.power.argmax())
    assert integrator.frequency[peak] == pytest.approx(sample_rate / 8)
    assert row.power[peak] > 0.0


def test_frequency_axis_is_centred_on_the_tuner() -> None:
    integrator = IQIntegrator(
        sample_rate=2e6, center_frequency=1.42e9, fft_size=8, integration=None
    )
    frequency = integrator.frequency
    assert frequency.size == 8
    assert frequency[4] == pytest.approx(1.42e9)
    assert frequency[-1] - frequency[0] == pytest.approx(2e6 - 2e6 / 8)


def test_frames_are_carried_across_ragged_chunks() -> None:
    integrator = IQIntegrator(sample_rate=1e6, fft_size=16, integration=None)
    data = np.arange(64, dtype=np.complex64)

    rows: list[IntegratedSpectrum] = []
    for start in range(0, 64, 5):
        rows.extend(integrator.push(data[start : start + 5]))

    assert len(rows) == 4
    assert integrator.buffered_samples == 0
    assert integrator.samples_seen == 64


def test_integration_averages_the_requested_number_of_frames() -> None:
    ticks = iter([1_800_000_000.0, 1_800_000_001.0])
    integrator = IQIntegrator(
        sample_rate=1e6,
        fft_size=8,
        integration=16e-6,
        clock=lambda: next(ticks),
    )
    assert integrator.spectra_per_row == 2

    rows = integrator.push(np.ones(32, dtype=np.complex64))

    assert [row.n_spectra for row in rows] == [2, 2]
    assert [row.timestamp for row in rows] == [1_800_000_000.0, 1_800_000_001.0]
    assert integrator.pending_spectra == 0


def test_flush_emits_the_partial_row() -> None:
    integrator = IQIntegrator(sample_rate=1e6, fft_size=8, integration=16e-6, clock=lambda: 42.0)

    rows = integrator.push(np.ones(24, dtype=np.complex64))
    assert len(rows) == 1
    assert integrator.pending_spectra == 1

    final = integrator.flush()
    assert final is not None
    assert final.n_spectra == 1
    assert final.timestamp == 42.0
    assert integrator.flush() is None


def test_empty_push_and_reset() -> None:
    integrator = IQIntegrator(sample_rate=1e6, fft_size=8, integration=None)
    assert integrator.push(np.empty(0, dtype=np.complex64)) == []
    integrator.push(np.ones(4, dtype=np.complex64))
    assert integrator.buffered_samples == 4

    integrator.reset()
    assert integrator.buffered_samples == 0
    assert integrator.pending_spectra == 0


def test_remove_dc_centres_the_frame() -> None:
    integrator = IQIntegrator(sample_rate=1e6, fft_size=8, integration=None, remove_dc=True)
    row = integrator.push(np.full(8, 3.0, dtype=np.complex64))[0]
    assert row.power.max() == pytest.approx(0.0, abs=1e-12)


def test_psd_scale_divides_by_the_noise_bandwidth() -> None:
    relative = IQIntegrator(sample_rate=1e6, fft_size=32, integration=None)
    psd = IQIntegrator(sample_rate=1e6, fft_size=32, integration=None, scale="psd")
    data = tone(0.0, 1e6, 32)
    assert (relative.push(data)[0].power.sum()) > (psd.push(data)[0].power.sum())


def test_integrator_validates_its_configuration() -> None:
    with pytest.raises(ValueError, match="sample_rate must be positive"):
        IQIntegrator(sample_rate=0.0)
    with pytest.raises(ValueError, match="fft_size must be at least 2"):
        IQIntegrator(sample_rate=1e6, fft_size=1)
    with pytest.raises(ValueError, match="unknown window"):
        IQIntegrator(sample_rate=1e6, window="gaussian")
    with pytest.raises(ValueError, match="integration must be positive or None"):
        IQIntegrator(sample_rate=1e6, integration=0.0)
    with pytest.raises(ValueError, match="scale must be 'relative' or 'psd'"):
        IQIntegrator(sample_rate=1e6, scale="raw")
    with pytest.raises(ValueError, match="clock must be callable"):
        IQIntegrator(sample_rate=1e6, clock=1.0)
