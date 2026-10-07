"""Tests for the optional xarray adapter."""

from __future__ import annotations

import pytest

pytest.importorskip("xarray")

import numpy as np

from rfstream.fake import FakeStream
from rfstream.xarray import XArrayReader, block_to_dataset


def test_block_to_dataset_contract() -> None:
    stream = FakeStream(seed=1)
    stream.start()
    dataset = block_to_dataset(stream.read(1024))
    stream.stop()

    assert dataset.sizes["time"] == 1024
    assert set(dataset.data_vars) == {"i", "q"}
    assert dataset.attrs["sample_rate"] == 2.4e6
    assert dataset.attrs["center_frequency"] == 1_420_000_000.0
    assert dataset.attrs["format"] == "CU8"
    assert dataset["sample"].values[-1] == 1023
    assert dataset.time.attrs["units"] == "s from stream origin"
    assert dataset.i.dtype == np.uint8


def test_xarray_reader_wraps_a_stream() -> None:
    stream = FakeStream(seed=2)
    reader = XArrayReader(stream)
    stream.start()
    dataset = reader.read(512)
    stream.stop()

    assert dataset.sizes["time"] == 512
    assert reader.attributes()["sample_rate"] == stream.sample_rate


def test_dataset_time_matches_sample_index() -> None:
    stream = FakeStream(seed=3)
    stream.start()
    stream.read(256)
    block = stream.read(256)
    stream.stop()

    dataset = block_to_dataset(block)
    assert dataset.attrs["sample_index"] == 256
    assert dataset["time"].values[0] == pytest.approx(256 / 2.4e6)
