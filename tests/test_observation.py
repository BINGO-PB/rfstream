"""Tests for recording and replaying observations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from rfstream.fake import FakeStream
from rfstream.observation import (
    OBSERVATION_SCHEMA,
    OBSERVATION_SCHEMA_VERSION,
    Observation,
    ObservationMetadata,
    Recorder,
    data_path_for,
    metadata_path_for,
)


def write_fake_observation(path: Path, *, blocks: int = 3, nsamples: int = 2048) -> Observation:
    """Record a deterministic fake observation to disk."""
    stream = FakeStream(seed=11)
    stream.start()
    with Recorder(
        path,
        source="fake",
        sample_rate=stream.sample_rate,
        center_frequency=stream.center_frequency,
        gain="auto",
        protocol_version=1,
        metadata={"observation_id": "test"},
    ) as recorder:
        for _ in range(blocks):
            recorder.write(stream.read(nsamples))
    stream.stop()
    return Observation.from_path(path)


def test_recorder_writes_payload_and_sidecar(tmp_path: Path) -> None:
    observation = write_fake_observation(tmp_path / "obs")
    assert observation.path == tmp_path / "obs.cu8"
    assert observation.sample_count == 3 * 2048
    assert observation.packet_loss == 0
    assert observation.duration == pytest.approx(3 * 2048 / 2.4e6)
    assert observation.metadata.start.tzinfo is not None
    assert observation.metadata.stop is not None

    raw = json.loads((tmp_path / "obs.json").read_text(encoding="utf-8"))
    assert raw["schema"] == OBSERVATION_SCHEMA
    assert raw["schema_version"] == OBSERVATION_SCHEMA_VERSION
    assert raw["source"] == "fake"
    assert raw["format"] == "CU8"
    assert raw["data"]["file"] == "obs.cu8"
    assert raw["data"]["bytes"] == 3 * 2048 * 2
    assert raw["blocks"] == 3
    assert raw["protocol_version"] == 1
    assert raw["extra"]["observation_id"] == "test"


def test_observation_replay_matches_written_samples(tmp_path: Path) -> None:
    observation = write_fake_observation(tmp_path / "obs")
    replayed = [block.samples for block in observation.iter_blocks(1024)]
    assert sum(block.shape[0] for block in replayed) == observation.sample_count

    on_disk = np.frombuffer((tmp_path / "obs.cu8").read_bytes(), dtype=np.uint8).reshape(-1, 2)
    assert np.array_equal(np.concatenate(replayed, axis=0), on_disk)


def test_observation_iteration_rewinds_and_detects_eof(tmp_path: Path) -> None:
    observation = write_fake_observation(tmp_path / "obs")
    first_pass = sum(block.nsamples for block in observation.iter_blocks(4096))
    second_pass = sum(block.nsamples for block in observation.iter_blocks(4096))
    assert first_pass == second_pass == observation.sample_count
    with pytest.raises(EOFError):
        observation.read(1)


def test_observation_rejects_truncated_payload(tmp_path: Path) -> None:
    write_fake_observation(tmp_path / "obs")
    with (tmp_path / "obs.cu8").open("r+b") as handle:
        handle.truncate(100)
    with pytest.raises(ValueError, match="payload size mismatch"):
        Observation.from_path(tmp_path / "obs")


def test_recorder_refuses_to_overwrite(tmp_path: Path) -> None:
    write_fake_observation(tmp_path / "obs")
    with pytest.raises(FileExistsError):
        Recorder(
            tmp_path / "obs",
            source="fake",
            sample_rate=2.4e6,
            center_frequency=1.42e9,
        )


def test_recorder_rejects_mismatched_block(tmp_path: Path) -> None:
    stream = FakeStream(seed=2)
    stream.start()
    with (
        Recorder(
            tmp_path / "obs",
            source="fake",
            sample_rate=stream.sample_rate,
            center_frequency=stream.center_frequency,
        ) as recorder,
        pytest.raises(ValueError, match="center_frequency"),
    ):
        recorder.write(
            type(stream.read(16))(
                samples=np.zeros((16, 2), dtype=np.uint8),
                sample_index=0,
                sample_rate=stream.sample_rate,
                center_frequency=stream.center_frequency + 1.0,
            )
        )
    stream.stop()


def test_metadata_round_trip() -> None:
    metadata = ObservationMetadata(
        source="udp",
        sample_rate=2.4e6,
        center_frequency=1.42e9,
        start=datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc),
        gain=40.0,
        sample_count=100,
        data_file="x.cu8",
        extra={"observation_id": "x"},
    )
    restored = ObservationMetadata.from_dict(metadata.as_dict())
    assert restored == metadata
    assert restored.duration == pytest.approx(100 / 2.4e6)


def test_metadata_rejects_foreign_schema() -> None:
    with pytest.raises(ValueError, match="not an rfstream observation"):
        ObservationMetadata.from_dict({"schema": "something-else"})


def test_path_helpers_accept_any_suffix(tmp_path: Path) -> None:
    assert data_path_for(tmp_path / "a") == tmp_path / "a.cu8"
    assert data_path_for(tmp_path / "a.cu8") == tmp_path / "a.cu8"
    assert data_path_for(tmp_path / "a.json") == tmp_path / "a.cu8"
    assert metadata_path_for(tmp_path / "a.cu8") == tmp_path / "a.json"
    assert metadata_path_for(tmp_path / "a.json") == tmp_path / "a.json"
