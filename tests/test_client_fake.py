"""Tests for the RFClient state machine and recording API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rfstream.client import (
    ClientState,
    RFClient,
    RFClientError,
    RFClientStateError,
)
from rfstream.observation import Observation, ObservationProgress


@pytest.fixture
def radio() -> RFClient:
    """A configured, non-streaming fake client."""
    client = RFClient.fake(seed=17)
    client.configure(center_frequency=1_420_405_751.0, sample_rate=2.4e6, gain=40)
    return client


def test_state_machine_transitions() -> None:
    client = RFClient.fake(seed=1)
    assert client.state is ClientState.DISCONNECTED
    assert client.status().streaming is False

    status = client.configure(sample_rate=2.4e6)
    assert client.state is ClientState.CONFIGURED
    assert status.sample_rate == 2.4e6
    assert status.state is ClientState.CONFIGURED

    client.start()
    assert client.state is ClientState.STREAMING
    with pytest.raises(RFClientStateError, match="stop\\(\\) before configure"):
        client.configure(sample_rate=1.2e6)
    with pytest.raises(RFClientStateError, match="start\\(\\) requires"):
        client.start()

    client.stop()
    assert client.state is ClientState.CONFIGURED
    with pytest.raises(RFClientStateError, match="stop\\(\\) requires"):
        client.stop()


def test_read_requires_streaming(radio: RFClient) -> None:
    with pytest.raises(RFClientStateError, match="read\\(\\) requires"):
        radio.read(1024)


def test_start_stop_and_status_fields(radio: RFClient) -> None:
    radio.start()
    status = radio.status()
    assert status.streaming is True
    assert status.source == "fake"
    assert status.center_frequency == pytest.approx(1_420_405_751.0)
    assert status.gain == 40
    assert status.sample_format == "CU8"
    assert status.protocol_version == 1

    block = radio.read(4096)
    assert block.nsamples == 4096
    assert block.center_frequency == pytest.approx(1_420_405_751.0)
    assert radio.status().samples_received == 4096

    radio.stop()
    assert radio.status().streaming is False


def test_configure_validation(tmp_path: Path) -> None:
    client = RFClient.fake()
    with pytest.raises(ValueError, match="center_frequency"):
        client.configure(center_frequency=-1)
    with pytest.raises(ValueError, match="sample_rate"):
        client.configure(sample_rate=0)
    with pytest.raises(ValueError, match="gain"):
        client.configure(gain=-5.0)


def test_fake_options_rejected_for_remote_target() -> None:
    with pytest.raises(ValueError, match="only valid for 'fake://'"):
        RFClient("127.0.0.1", seed=1)


def test_unsupported_target_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported RFClient target"):
        RFClient("ftp://example.org")


def test_context_manager_disconnects() -> None:
    with RFClient.fake(seed=2) as client:
        client.configure(sample_rate=2.4e6)
        client.start()
        assert client.state is ClientState.STREAMING
    assert client.state is ClientState.DISCONNECTED


def test_observe_in_memory(radio: RFClient) -> None:
    radio.start()
    observation = radio.observe(duration=0.02)
    radio.stop()

    assert observation.is_disk_backed is False
    assert observation.sample_count == 48_000
    assert observation.samples is not None
    assert observation.samples.shape == (48_000, 2)
    assert observation.metadata.extra["observation_id"] == "obs-001"
    assert observation.metadata.stop is not None
    assert observation.packet_loss == 0


def test_observe_to_disk_is_streamed(radio: RFClient, tmp_path: Path) -> None:
    radio.start()
    observation = radio.observe(duration=0.02, output=tmp_path / "hi_001.cu8")
    radio.stop()

    assert observation.path == tmp_path / "hi_001.cu8"
    assert observation.metadata.extra["observation_id"] == "hi_001"
    assert observation.path.stat().st_size == 48_000 * 2
    reopened = Observation.from_path(tmp_path / "hi_001.cu8")
    assert reopened.sample_count == 48_000
    assert sum(block.nsamples for block in reopened.iter_blocks(4096)) == 48_000


def test_observe_reports_progress(radio: RFClient) -> None:
    reports: list[ObservationProgress] = []
    radio.start()
    radio.observe(duration=0.02, block_samples=16_384, progress=reports.append)
    radio.stop()

    assert reports
    assert reports[-1].fraction == pytest.approx(1.0)
    assert reports[-1].samples >= reports[-1].target_samples
    assert all(0.0 < report.fraction <= 1.0 for report in reports if report.fraction)


def test_observe_validates_arguments(radio: RFClient) -> None:
    radio.start()
    with pytest.raises(ValueError, match="exactly one of duration or max_samples"):
        radio.observe()
    with pytest.raises(ValueError, match="exactly one of duration or max_samples"):
        radio.observe(duration=1.0, max_samples=10)
    with pytest.raises(ValueError, match="duration must be positive"):
        radio.observe(duration=-1.0)
    radio.stop()


def test_observe_requires_streaming(radio: RFClient) -> None:
    with pytest.raises(RFClientStateError, match="observe\\(\\) requires"):
        radio.observe(duration=1.0)


def test_observe_overwrite_guard(radio: RFClient, tmp_path: Path) -> None:
    radio.start()
    radio.observe(duration=0.01, output=tmp_path / "obs.cu8")
    radio.stop()
    radio.start()
    with pytest.raises(FileExistsError):
        radio.observe(duration=0.01, output=tmp_path / "obs.cu8")
    radio.observe(duration=0.01, output=tmp_path / "obs.cu8", overwrite=True)
    radio.stop()


def test_fake_client_reports_line_in_spectrum() -> None:
    radio = RFClient.fake(seed=17, signal_frequency=1_420_400_000.0)
    radio.configure(center_frequency=1_420_000_000.0, sample_rate=2.4e6)
    radio.start()
    observation = radio.observe(max_samples=1 << 16)
    radio.stop()

    assert observation.samples is not None
    iq = (observation.samples.astype(np.float64) - 127.5) / 127.5
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(iq[:, 0] + 1j * iq[:, 1]))) ** 2
    frequencies = (
        np.fft.fftshift(np.fft.fftfreq(iq.shape[0], d=1.0 / observation.sample_rate))
        + observation.center_frequency
    )
    # A single realisation of the noisy fake line has an exponential per-bin
    # power distribution, so compare the centroid inside a window around the
    # expected frequency instead of the noisiest bin.
    window = np.abs(frequencies - 1_420_400_000.0) < 100e3
    centroid = np.sum(frequencies[window] * spectrum[window]) / np.sum(spectrum[window])
    assert centroid == pytest.approx(1_420_400_000.0, abs=3e3)


def test_fake_backend_rejects_extra_settings() -> None:
    client = RFClient.fake()
    with pytest.raises(RFClientError, match="does not support"):
        client.configure(sample_rate=2.4e6, device=0)
