"""Tests for the FFT spectrometer and the xarray data model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xarray")

import xarray as xr

from rfstream.analysis.integration import IntegrationAccumulator, spectra_per_row
from rfstream.analysis.schema import spectrogram_dataset, spectrum_dataset
from rfstream.analysis.spectrometer import Spectrometer, available_windows
from rfstream.fake import FakeStream
from rfstream.observation import Observation, ObservationMetadata, utc_now

SAMPLE_RATE = 2.4e6
CENTER_FREQUENCY = 1_420_000_000.0
LINE_FREQUENCY = 1_420_400_000.0
OFFSET = LINE_FREQUENCY - CENTER_FREQUENCY


def fake_observation(
    nsamples: int = 1 << 16, *, seed: int = 5, signal_amplitude: float = 1.0
) -> Observation:
    """Return an in-memory observation of the fake source."""
    stream = FakeStream(
        seed=seed,
        sample_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
        signal_frequency=LINE_FREQUENCY,
        signal_fwhm=50e3,
        signal_amplitude=signal_amplitude,
    )
    stream.start()
    blocks = [stream.read(4096) for _ in range(nsamples // 4096)]
    stream.stop()
    samples = np.concatenate([block.samples for block in blocks], axis=0)
    metadata = ObservationMetadata(
        source="fake",
        sample_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
        start=utc_now(),
        stop=utc_now(),
        sample_count=int(samples.shape[0]),
        extra={"observation_id": "unit-test"},
    )
    return Observation.from_memory(metadata, samples)


def test_available_windows_are_stable() -> None:
    assert "hann" in available_windows()
    assert "boxcar" in available_windows()
    assert available_windows() == tuple(sorted(available_windows()))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nfft": 0}, "nfft"),
        ({"window": "triangle"}, "unknown window"),
        ({"overlap": 1.0}, "overlap"),
        ({"integration": 0.0}, "integration"),
        ({"scale": "volts"}, "scale"),
        ({"block_samples": 0}, "block_samples"),
    ],
)
def test_spectrometer_validates_configuration(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Spectrometer(**kwargs)  # type: ignore[arg-type]


def test_spectrogram_contract_and_attributes() -> None:
    spectrometer = Spectrometer(nfft=1024, window="hann", integration=0.05)
    dataset = spectrometer.process(fake_observation(1 << 15))

    assert dataset.power.dims == ("time", "frequency")
    assert dataset.sizes["frequency"] == 1024
    assert "n_spectra" in dataset
    assert dataset.attrs["nfft"] == 1024
    assert dataset.attrs["window"] == "hann"
    assert dataset.attrs["integration_time"] == 0.05
    assert dataset.attrs["scale"] == "relative"
    assert dataset.attrs["observation_id"] == "unit-test"
    assert dataset.attrs["hop_samples"] == 1024
    assert dataset.attrs["format"] == "CU8"
    assert dataset.frequency.attrs["units"] == "Hz"
    assert dataset.time.attrs["units"] == "s from start of processing"
    assert dataset.attrs["frequency_resolution"] == pytest.approx(SAMPLE_RATE / 1024)


def test_line_lands_in_the_expected_channel() -> None:
    spectrometer = Spectrometer(nfft=4096, integration=0.25)
    dataset = spectrometer.process(fake_observation(1 << 18, signal_amplitude=50.0))
    integrated = dataset.power.mean("time")
    frequency = dataset.frequency.values

    window = np.abs(frequency - LINE_FREQUENCY) < 100e3
    centroid = np.sum(frequency[window] * integrated.values[window]) / np.sum(
        integrated.values[window]
    )
    resolution = dataset.attrs["frequency_resolution"]
    assert centroid == pytest.approx(LINE_FREQUENCY, abs=2 * resolution)

    outside = integrated.values[(np.abs(frequency - LINE_FREQUENCY) > 400e3)]
    inside = integrated.values[np.abs(frequency - LINE_FREQUENCY) < 10e3]
    assert inside.mean() > 20 * outside.mean()


def test_results_are_independent_of_block_size() -> None:
    observation = fake_observation(1 << 16)
    coarse = Spectrometer(nfft=512, integration=None).process(observation, progress=None)
    observation.rewind()
    fine = Spectrometer(nfft=512, integration=None, block_samples=700).process(observation)

    assert coarse.sizes == fine.sizes
    assert np.allclose(coarse.power.values, fine.power.values)
    assert np.allclose(coarse.frequency.values, fine.frequency.values)


def test_integration_matches_requested_time() -> None:
    integration = 0.1
    spectrometer = Spectrometer(nfft=1024, integration=integration)
    dataset = spectrometer.process(fake_observation(1 << 17))

    expected = spectra_per_row(SAMPLE_RATE, spectrometer.hop_samples, integration)
    assert dataset.attrs["spectra_per_row"] == expected
    assert int(dataset.n_spectra.max()) <= expected
    assert dataset.attrs["integration_time_actual"] == pytest.approx(
        expected * spectrometer.hop_samples / SAMPLE_RATE
    )
    assert dataset.sizes["time"] == dataset.power.shape[0]


def test_overlap_produces_more_rows() -> None:
    observation = fake_observation(1 << 15)
    without = Spectrometer(nfft=1024, integration=None, overlap=0.0).process(observation)
    observation.rewind()
    with_overlap = Spectrometer(nfft=1024, integration=None, overlap=0.5).process(observation)
    assert with_overlap.sizes["time"] == pytest.approx(2 * without.sizes["time"] - 1, rel=0.01)


def test_remove_dc_reduces_zero_channel_power() -> None:
    observation = fake_observation(1 << 14)
    # A constant offset creates a strong DC spike in the centre channel.
    observation.samples[:, 0] = np.uint8(200)
    observation.samples[:, 1] = np.uint8(60)
    observation.metadata = ObservationMetadata(
        source="fake",
        sample_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
        start=utc_now(),
        stop=utc_now(),
        sample_count=observation.sample_count,
    )

    kept = Spectrometer(nfft=512, integration=None, remove_dc=False).process(observation)
    observation.rewind()
    removed = Spectrometer(nfft=512, integration=None, remove_dc=True).process(observation)

    centre = int(np.argmin(np.abs(kept.frequency.values - CENTER_FREQUENCY)))
    assert kept.power.values[:, centre].mean() > 1e3 * removed.power.values[:, centre].mean()


def test_psd_scale_divides_by_bandwidth() -> None:
    observation = fake_observation(1 << 14)
    spectrometer_relative = Spectrometer(nfft=512, integration=None)
    relative = spectrometer_relative.process(observation)
    observation.rewind()
    psd = Spectrometer(nfft=512, integration=None, scale="psd").process(observation)

    window = spectrometer_relative.window_values()
    expected_ratio = float(window.sum()) ** 2 / (SAMPLE_RATE * float(window @ window))
    assert np.allclose(psd.power.values, relative.power.values * expected_ratio)


def test_process_accepts_path_and_reports_progress(tmp_path: Path) -> None:
    observation = fake_observation(1 << 14)
    target = tmp_path / "obs.cu8"
    raw = observation.samples
    target.write_bytes(raw.tobytes())
    (tmp_path / "obs.json").write_text(
        __import__("json").dumps(observation.metadata.as_dict()), encoding="utf-8"
    )

    reports: list[object] = []
    dataset = Spectrometer(nfft=512, integration=1.0).process(
        target, observation_id="from-file", progress=reports.append
    )
    assert dataset.attrs["observation_id"] == "from-file"
    assert reports
    assert reports[-1].fraction == pytest.approx(1.0)


def test_process_rejects_empty_and_unsupported_sources() -> None:
    with pytest.raises(ValueError, match="no complete FFT frame"):
        Spectrometer(nfft=512).process([])
    with pytest.raises(TypeError, match="unsupported spectrum source"):
        Spectrometer(nfft=512).process(42)  # type: ignore[arg-type]


def test_integration_accumulator_contract() -> None:
    accumulator = IntegrationAccumulator(spectra_per_row=3, n_channels=2)
    assert accumulator.add(np.ones(2)) is None
    assert accumulator.pending_spectra == 1
    assert accumulator.add(np.full(2, 3.0)) is None
    row = accumulator.add(np.full(2, 5.0))
    assert row is not None
    assert row.n_spectra == 3
    assert np.allclose(row.power, [3.0, 3.0])
    assert accumulator.completed_rows == 1
    assert accumulator.flush() is None

    accumulator.add(np.ones(2))
    partial = accumulator.flush()
    assert partial is not None
    assert partial.n_spectra == 1


def test_integration_accumulator_rejects_wrong_shape() -> None:
    accumulator = IntegrationAccumulator(spectra_per_row=2, n_channels=4)
    with pytest.raises(ValueError, match="spectrum must have shape"):
        accumulator.add(np.ones(3))


def test_schema_builders_validate_shapes() -> None:
    with pytest.raises(ValueError, match="power shape"):
        spectrogram_dataset(np.ones((3, 4)), time=np.zeros(2), frequency=np.zeros(4))
    with pytest.raises(ValueError, match="power_raw shape"):
        spectrum_dataset(np.ones(3), frequency=np.zeros(4))
    with pytest.raises(ValueError, match="velocity shape"):
        spectrum_dataset(np.ones(3), frequency=np.zeros(3), velocity=np.zeros(4))


def test_spectrogram_metadata_is_serialisable() -> None:
    dataset = Spectrometer(nfft=256, integration=None).process(fake_observation(1 << 13))
    assert isinstance(dataset, xr.Dataset)
    assert dataset.attrs["nfft"] == 256
    xr.testing.assert_identical(dataset.copy(deep=True), dataset)
