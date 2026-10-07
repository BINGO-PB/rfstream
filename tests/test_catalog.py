"""Tests for named observations and the observation catalogue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rfstream.catalog import (
    DuplicateObservationError,
    ObservationCatalog,
    UnknownObservationError,
    validate_name,
)
from rfstream.client import RFClient
from rfstream.observation import Observation, data_path_for

SAMPLE_RATE = 240_000.0
CENTER_FREQUENCY = 1_420_405_751.0


def record(path: str | Path, *, seed: int = 5, duration: float = 0.02) -> Observation:
    """Record a short fake observation to ``path`` and return it."""
    client = RFClient.fake(seed=seed, signal_frequency=CENTER_FREQUENCY)
    client.configure(
        center_frequency=CENTER_FREQUENCY,
        sample_rate=SAMPLE_RATE,
        gain=40,
    )
    client.start()
    try:
        return client.observe(duration=duration, output=path)
    finally:
        client.stop()
        client.disconnect()


def test_validate_name_accepts_and_rejects() -> None:
    assert validate_name("cold_load-01") == "cold_load-01"
    for bad in ("", "../escape", "a/b", ".hidden", "with space"):
        with pytest.raises(ValueError, match="invalid observation name"):
            validate_name(bad)


def test_register_get_and_iterate(tmp_path: Path) -> None:
    observation = record(tmp_path / "cold.cu8")
    catalog = ObservationCatalog(tmp_path)

    entry = catalog.register("cold", observation)
    assert entry.name == "cold"
    assert entry.sample_count == observation.sample_count
    assert entry.sample_rate == pytest.approx(SAMPLE_RATE)
    assert entry.duration == pytest.approx(observation.duration)

    assert "cold" in catalog
    assert len(catalog) == 1
    assert list(catalog) == ["cold"]
    assert catalog.names() == ["cold"]
    assert catalog["cold"].name == "cold"

    reopened = catalog.get("cold")
    assert reopened.sample_count == observation.sample_count
    assert reopened.name == "cold"
    assert catalog.data_path("cold") == data_path_for(tmp_path / "cold")

    reloaded = ObservationCatalog(tmp_path)
    assert reloaded.entry("cold").data_file == "cold.cu8"


def test_duplicate_and_unknown_names(tmp_path: Path) -> None:
    record(tmp_path / "hot.cu8")
    catalog = ObservationCatalog(tmp_path)
    catalog.register("hot", tmp_path / "hot.cu8")

    with pytest.raises(DuplicateObservationError, match="already registered"):
        catalog.register("hot", tmp_path / "hot.cu8")
    catalog.register("hot", tmp_path / "hot.cu8", overwrite=True)

    with pytest.raises(UnknownObservationError, match="no observation named"):
        catalog.get("missing")
    with pytest.raises(UnknownObservationError):
        catalog.unregister("missing")


def test_register_rejects_in_memory_observation(tmp_path: Path) -> None:
    client = RFClient.fake(seed=1)
    client.configure(sample_rate=SAMPLE_RATE)
    client.start()
    try:
        in_memory = client.observe(max_samples=2048)
    finally:
        client.stop()
    assert in_memory.path is None
    with pytest.raises(ValueError, match="in-memory observation"):
        ObservationCatalog(tmp_path).register("mem", in_memory)


def test_sync_adopts_existing_recordings(tmp_path: Path) -> None:
    record(tmp_path / "galactic_hi_001.cu8")
    record(tmp_path / "cold_load.cu8", seed=9)
    catalog = ObservationCatalog(tmp_path)

    assert catalog.names() == []
    added = catalog.sync()
    assert sorted(added) == ["cold_load", "galactic_hi_001"]
    assert "galactic_hi_001" in catalog
    assert catalog.sync() == []


def test_observe_registers_named_measurement(tmp_path: Path) -> None:
    catalog = ObservationCatalog(tmp_path)
    client = RFClient.fake(seed=3)
    client.configure(center_frequency=CENTER_FREQUENCY, sample_rate=SAMPLE_RATE)
    client.start()
    try:
        observation = client.observe(duration=0.02, name="cold_load", catalog=catalog)
        assert catalog.names() == ["cold_load"]
        assert data_path_for(catalog.path_for("cold_load")).exists()
    finally:
        client.stop()
        client.disconnect()

    assert observation.name == "cold_load"
    assert catalog.get("cold_load").name == "cold_load"


def test_observe_name_with_directory(tmp_path: Path) -> None:
    directory = tmp_path / "measurements"
    client = RFClient.fake(seed=4)
    client.configure(sample_rate=SAMPLE_RATE)
    client.start()
    try:
        observation = client.observe(duration=0.01, name="hot_load", directory=directory)
    finally:
        client.stop()
        client.disconnect()

    assert observation.name == "hot_load"
    assert observation.path == directory / "hot_load.cu8"
    assert observation.path.exists()


def test_catalogue_requires_a_name(tmp_path: Path) -> None:
    client = RFClient.fake(seed=2)
    client.configure(sample_rate=SAMPLE_RATE)
    client.start()
    try:
        with pytest.raises(ValueError, match="needs a name="):
            client.observe(duration=0.01, catalog=ObservationCatalog(tmp_path))
    finally:
        client.stop()
        client.disconnect()


def test_invalid_name_is_rejected_before_streaming() -> None:
    client = RFClient.fake(seed=2)
    client.configure(sample_rate=SAMPLE_RATE)
    client.start()
    try:
        with pytest.raises(ValueError, match="invalid observation name"):
            client.observe(duration=0.01, name="bad/name")
    finally:
        client.stop()
        client.disconnect()


def test_spectrum_of_named_measurement(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    record(tmp_path / "cold.cu8", duration=0.05)
    catalog = ObservationCatalog(tmp_path)
    catalog.register("cold", tmp_path / "cold.cu8")

    spectrum = catalog.spectrum("cold")
    assert "power_raw" in spectrum
    assert "frequency" in spectrum.coords
    assert spectrum.attrs["observation_id"] == "cold"
    assert spectrum.attrs["integrated"] is True
    assert np.isfinite(spectrum["power_raw"].values).all()
