"""Tests for the Processor seam on RFClient.observe()."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest

from rfstream.client import RFClient
from rfstream.core import BUILTIN_PROCESSOR, Processor, StreamBlock

SAMPLE_RATE = 240_000.0
CENTER_FREQUENCY = 1_420_405_751.0


@pytest.fixture
def radio() -> RFClient:
    """A streaming fake client used by the processor tests."""
    client = RFClient.fake(seed=21, signal_frequency=CENTER_FREQUENCY)
    client.configure(
        center_frequency=CENTER_FREQUENCY,
        sample_rate=SAMPLE_RATE,
        gain=40,
    )
    client.start()
    try:
        yield client
    finally:
        client.stop()
        client.disconnect()


class CapturingProcessor:
    """Minimal processor that records the blocks it receives."""

    def __init__(self) -> None:
        self.blocks: list[StreamBlock] = []
        self.observation_id: str | None = None

    def process(
        self,
        source: Iterable[StreamBlock],
        *,
        observation_id: str | None = None,
        progress: Any = None,
    ) -> int:
        """Consume every block and return how many were seen."""
        for block in source:
            self.blocks.append(block)
            if progress is not None:
                progress(block.nsamples)
        self.observation_id = observation_id
        return len(self.blocks)


def test_spectrometer_satisfies_the_processor_protocol() -> None:
    pytest.importorskip("xarray")
    from rfstream.analysis import Spectrometer

    assert isinstance(Spectrometer(), Processor)


def test_built_in_processor_keeps_recording(radio: RFClient) -> None:
    observation = radio.observe(max_samples=4096, processor=BUILTIN_PROCESSOR)
    assert observation.samples is not None
    assert observation.sample_count >= 4096


def test_custom_processor_receives_bounded_blocks(radio: RFClient) -> None:
    processor = CapturingProcessor()
    seen = radio.observe(max_samples=4096, processor=processor, block_samples=1024)

    assert seen == 4
    assert processor.observation_id == "obs-001"
    assert sum(block.nsamples for block in processor.blocks) == 4096
    assert all(block.sample_rate == SAMPLE_RATE for block in processor.blocks)


def test_custom_processor_gets_the_observation_name(radio: RFClient) -> None:
    processor = CapturingProcessor()
    radio.observe(max_samples=2048, name="hi_scan", processor=processor)
    assert processor.observation_id == "hi_scan"


def test_custom_processor_rejects_disk_output(radio: RFClient, tmp_path: object) -> None:
    with pytest.raises(ValueError, match="responsible for its own output"):
        radio.observe(max_samples=2048, output=tmp_path, processor=CapturingProcessor())


def test_an_unknown_processor_name_is_rejected(radio: RFClient) -> None:
    """A misspelt string must fail loudly instead of raising ``AttributeError``."""
    with pytest.raises(ValueError, match="unknown processor 'builtin'"):
        radio.observe(max_samples=2048, processor="builtin")


def test_observe_with_spectrometer_processor(radio: RFClient) -> None:
    pytest.importorskip("xarray")
    from rfstream.analysis import Spectrometer

    waterfall = radio.observe(
        max_samples=32_768,
        processor=Spectrometer(nfft=512, integration=None),
    )
    assert set(waterfall.dims) == {"time", "frequency"}
    assert waterfall["power"].shape[1] == 512
    assert waterfall.attrs["observation_id"] == "obs-001"
    assert waterfall.attrs["sample_rate"] == SAMPLE_RATE
    assert np.isfinite(waterfall["power"].values).all()
