"""Tests for HDF5 spectra storage with absolute timestamps and frequencies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xarray")
h5py = pytest.importorskip("h5py")

from rfstream.hdf5 import (  # noqa: E402
    CHANNELS_GROUP,
    FULLBAND_NAME,
    HDF5_SCHEMA,
    HDF5SpectrumWriter,
    read_spectra_hdf5,
)

FREQUENCY = np.linspace(1_420e6, 1_421e6, 128)
BASE_TIMESTAMP = 1_800_000_000.0


def test_writer_creates_fullband_and_channels(tmp_path: Path) -> None:
    path = tmp_path / "spectra.h5"
    with HDF5SpectrumWriter(path, title="unit test", attrs={"target": "fake://"}) as writer:
        fullband = writer.add_channel(
            FULLBAND_NAME,
            frequency=FREQUENCY,
            fullband=True,
            center_frequency=1_420.5e6,
            sample_rate=2.4e6,
        )
        channel = writer.add_channel(
            "ch0",
            frequency=FREQUENCY[:16],
            center_frequency=1_420.5e6,
            sample_rate=480e3,
        )
        for row in range(3):
            fullband.append(np.full(128, row, dtype=float), timestamp=BASE_TIMESTAMP + row)
            channel.append(np.full(16, -row, dtype=float), timestamp=BASE_TIMESTAMP + row)

    with h5py.File(path, "r") as handle:
        assert handle.attrs["schema"] == HDF5_SCHEMA
        assert handle.attrs["title"] == "unit test"
        assert handle.attrs["target"] == "fake://"
        group = handle[FULLBAND_NAME]
        assert group.attrs["kind"] == FULLBAND_NAME
        assert group.attrs["rows"] == 3
        assert group.attrs["sample_rate"] == pytest.approx(2.4e6)
        assert group["power"].shape == (3, 128)
        channel_group = handle[f"{CHANNELS_GROUP}/ch0"]
        assert channel_group["power"].shape == (3, 16)
        assert channel_group.attrs["kind"] == "channel"
        assert channel_group.attrs["rows"] == 3
        assert channel_group["frequency"].attrs["units"] == "Hz"


def test_read_back_gives_time_timestamp_and_frequency(tmp_path: Path) -> None:
    path = tmp_path / "spectra.h5"
    with HDF5SpectrumWriter(path) as writer:
        fullband = writer.add_channel(
            FULLBAND_NAME, frequency=FREQUENCY, fullband=True, sample_rate=2.4e6
        )
        for row in range(5):
            fullband.append(
                np.arange(FREQUENCY.size, dtype=float) + row,
                timestamp=BASE_TIMESTAMP + 0.5 * row,
                n_spectra=10,
            )

    datasets = read_spectra_hdf5(path)
    assert set(datasets) == {FULLBAND_NAME}
    dataset = datasets[FULLBAND_NAME]
    assert dataset.power.dims == ("time", "frequency")
    assert np.allclose(dataset.time.values, 0.5 * np.arange(5))
    assert np.allclose(dataset.timestamp.values, BASE_TIMESTAMP + 0.5 * np.arange(5))
    assert np.allclose(dataset.frequency.values, FREQUENCY)
    assert np.allclose(dataset.n_spectra.values, 10)
    assert dataset.attrs["sample_rate"] == pytest.approx(2.4e6)
    assert dataset.timestamp.attrs["units"] == "s since 1970-01-01T00:00:00Z"


def test_empty_file_reads_back_as_zero_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.h5"
    with HDF5SpectrumWriter(path) as writer:
        writer.add_channel(FULLBAND_NAME, frequency=FREQUENCY, fullband=True)
    dataset = read_spectra_hdf5(path)[FULLBAND_NAME]
    assert dataset["power"].shape == (0, FREQUENCY.size)


def test_channels_are_selected_on_read(tmp_path: Path) -> None:
    path = tmp_path / "spectra.h5"
    with HDF5SpectrumWriter(path) as writer:
        writer.add_channel(FULLBAND_NAME, frequency=FREQUENCY, fullband=True)
        writer.add_channel("ch1", frequency=FREQUENCY[:32], sample_rate=480e3)
        writer.channel("ch1").append(np.ones(32), timestamp=BASE_TIMESTAMP)
    datasets = read_spectra_hdf5(path, channels={"band": FULLBAND_NAME, "one": "channels/ch1"})
    assert set(datasets) == {"band", "one"}
    assert datasets["one"].power.shape == (1, 32)
    assert datasets["one"].attrs["sample_rate"] == pytest.approx(480e3)
    with pytest.raises(KeyError, match="no group"):
        read_spectra_hdf5(path, channels={"missing": "channels/nope"})


def test_every_group_is_read_by_default(tmp_path: Path) -> None:
    """The nested channel paths must be resolved without an explicit mapping."""
    path = tmp_path / "spectra.h5"
    with HDF5SpectrumWriter(path) as writer:
        writer.add_channel(FULLBAND_NAME, frequency=FREQUENCY, fullband=True)
        writer.add_channel("ch0", frequency=FREQUENCY[:16])
        writer.add_channel("ch1", frequency=FREQUENCY[:8])
        writer.channel("ch0").append(np.zeros(16), timestamp=BASE_TIMESTAMP)
        writer.channel("ch1").append(np.zeros(8), timestamp=BASE_TIMESTAMP + 1.0)

    datasets = read_spectra_hdf5(path)
    assert set(datasets) == {FULLBAND_NAME, "ch0", "ch1"}
    assert datasets["ch0"].power.shape == (1, 16)
    assert datasets["ch1"].timestamp.values[0] == pytest.approx(BASE_TIMESTAMP + 1.0)


def test_writer_validates_its_inputs(tmp_path: Path) -> None:
    path = tmp_path / "spectra.h5"
    with HDF5SpectrumWriter(path) as writer:
        fullband = writer.add_channel(FULLBAND_NAME, frequency=FREQUENCY, fullband=True)
        with pytest.raises(ValueError, match="already exists"):
            writer.add_channel(FULLBAND_NAME, frequency=FREQUENCY, fullband=True)
        with pytest.raises(ValueError, match="does not match"):
            fullband.append(np.zeros(4))
        with pytest.raises(ValueError, match="non-empty one-dimensional"):
            writer.add_channel("bad", frequency=np.ones((2, 2)))

    with pytest.raises(FileExistsError, match="already exists"):
        HDF5SpectrumWriter(path, overwrite=False)


def test_an_existing_file_is_not_truncated_by_default(tmp_path: Path) -> None:
    """The safe behaviour must be the default: `overwrite` is opt-in."""
    path = tmp_path / "spectra.h5"
    path.write_bytes(b"previous recording")
    with pytest.raises(FileExistsError, match="already exists"):
        HDF5SpectrumWriter(path)
    assert path.read_bytes() == b"previous recording"


def test_reader_rejects_foreign_files(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.h5"
    with h5py.File(foreign, "w") as handle:
        handle.create_dataset("data", data=np.arange(4))
    with pytest.raises(ValueError, match="not an rfstream spectra file"):
        read_spectra_hdf5(foreign)
    with pytest.raises(FileNotFoundError, match="spectra file not found"):
        read_spectra_hdf5(tmp_path / "missing.h5")
