"""Tests for the GNU Radio flow processor, using a stub flow module.

The processor is deliberately flow-agnostic, so these tests do not need GNU
Radio: they write a small flow module that follows the documented contract and
check that acquisition, draining, reading back and error handling all work.  The
real GNU Radio flow is exercised by ``examples/gnuflow_smoke.py``.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("xarray")
pytest.importorskip("h5py")

from rfstream.core import Processor, StreamBlock
from rfstream.hdf5 import FULLBAND_NAME
from rfstream.processors import FlowResult, GNURadioProcessor, load_flow

STUB_FLOW = '''
"""A stub flow: integrates CU8 into one channel and writes HDF5."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rfstream.analysis.cu8 import cu8_to_complex
from rfstream.hdf5 import FULLBAND_NAME, HDF5SpectrumWriter


class StubFlow:
    """Minimal flow object following the processor contract."""

    def __init__(self, output, *, fft_size=64, title=None, fail_drain=False, **options):
        self.writer = HDF5SpectrumWriter(output, title=title or "stub")
        self.options = options
        self.channel = self.writer.add_channel(
            FULLBAND_NAME,
            frequency=np.linspace(1.42e9, 1.421e9, fft_size),
            fullband=True,
            sample_rate=2.4e6,
            center_frequency=1.4205e9,
        )
        self.fft_size = fft_size
        self.pending = np.empty(0, dtype=np.complex64)
        self.seen = 0
        self.pushed = 0
        self.closed = False
        self.started = False
        self.fail_drain = fail_drain
        self.rows = 0

    def start(self):
        self.started = True

    def push(self, samples):
        data = cu8_to_complex(samples)
        self.pushed += int(data.size)
        block = np.concatenate((self.pending, data))
        frames = (block.size - self.fft_size) // self.fft_size
        for index in range(frames):
            frame = block[index * self.fft_size : (index + 1) * self.fft_size]
            power = np.abs(np.fft.fftshift(np.fft.fft(frame))) ** 2 / self.fft_size ** 2
            self.channel.append(power, timestamp=1_800_000_000.0 + self.rows)
            self.rows += 1
        self.pending = block[frames * self.fft_size :].copy()
        self.seen += int(data.size)

    def close_input(self):
        self.closed = True

    def wait_processed(self, samples, *, timeout=10.0, poll_interval=0.01, slack=0):
        return not self.fail_drain and self.seen >= samples

    def report(self):
        return {"output": str(self.writer.path), "rows": {FULLBAND_NAME: self.rows}}

    def close(self):
        self.started = False
        self.writer.close()


def build_flow(output, **options):
    """Factory the processor looks for."""
    return StubFlow(output, **options)
'''


@pytest.fixture
def stub_flow(tmp_path: Path) -> Path:
    """Write the stub flow module and return its path."""
    path = tmp_path / "stub_flow.py"
    path.write_text(textwrap.dedent(STUB_FLOW), encoding="utf-8")
    return path


def blocks(count: int, *, samples: int = 4096, seed: int = 0) -> list[StreamBlock]:
    """Build a list of synthetic CU8 blocks."""
    generator = np.random.default_rng(seed)
    return [
        StreamBlock(
            samples=generator.integers(0, 256, size=(samples, 2), dtype=np.uint8),
            sample_index=index * samples,
            sample_rate=2.4e6,
            center_frequency=1.4205e9,
        )
        for index in range(count)
    ]


def test_processor_satisfies_the_processor_protocol(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(stub_flow, tmp_path / "out.h5")
    assert isinstance(processor, Processor)


def test_load_flow_reads_a_path_and_a_module(stub_flow: Path) -> None:
    module = load_flow(stub_flow)
    assert hasattr(module, "build_flow")
    with pytest.raises(FileNotFoundError, match="flow module not found"):
        load_flow(Path("does_not_exist.py"))
    with pytest.raises(ImportError, match="cannot load flow"):
        load_flow("not_a_real_module_xyz")


def test_missing_factory_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty_flow.py"
    path.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(TypeError, match="does not expose build_flow"):
        load_flow(path)


def test_process_pushes_blocks_and_reads_the_result(stub_flow: Path, tmp_path: Path) -> None:
    output = tmp_path / "spectra.h5"
    processor = GNURadioProcessor(stub_flow, output, options={"fft_size": 64}, load_data=True)
    seen: list[int] = []

    result = processor.process(blocks(4), observation_id="hi_scan", progress=seen.append)

    assert isinstance(result, FlowResult)
    assert result.output == output
    assert result.samples == 4 * 4096
    assert len(seen) == 4
    assert result.names == [FULLBAND_NAME]
    assert result[FULLBAND_NAME] is result.fullband
    assert result.fullband.power.dims == ("time", "frequency")
    assert result.fullband.power.shape[1] == 64
    assert result.fullband.power.shape[0] > 0
    assert result.report["rows"][FULLBAND_NAME] == result.fullband.power.shape[0]
    assert np.isfinite(result.fullband.power.values).all()
    assert result.fullband.timestamp.size == result.fullband.power.shape[0]
    with pytest.raises(KeyError, match="no channel"):
        result["ch9"]


def test_process_can_skip_loading_the_data(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(stub_flow, tmp_path / "out.h5", load_data=False)
    result = processor.process(blocks(1))
    assert result.channels == {}
    assert result.output.exists()
    assert result.samples == 4096


def test_timeout_when_the_flow_does_not_drain(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(
        stub_flow,
        tmp_path / "out.h5",
        options={"fail_drain": True},
        drain_timeout=0.05,
        load_data=False,
    )
    with pytest.raises(TimeoutError, match="did not drain"):
        processor.process(blocks(1))


def test_standalone_flow_needs_a_duration(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(stub_flow, tmp_path / "out.h5", load_data=False)
    with pytest.raises(ValueError, match="pass a source or set duration="):
        processor.process()


def test_zero_duration_owns_source_just_runs(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(stub_flow, tmp_path / "out.h5", duration=0.01, load_data=False)
    result = processor.process()
    assert result.samples == 0
    assert result.output.exists()


def test_processor_validates_its_configuration(stub_flow: Path) -> None:
    with pytest.raises(ValueError, match="needs a flow="):
        GNURadioProcessor("", "out.h5")
    with pytest.raises(ValueError, match="needs an output="):
        GNURadioProcessor(stub_flow, "")


def test_declared_sample_rate_must_match_the_stream(stub_flow: Path, tmp_path: Path) -> None:
    """A flow built for the wrong rate would give every frequency wrong."""
    processor = GNURadioProcessor(
        stub_flow, tmp_path / "out.h5", options={"samp_rate": 2.0e6}, load_data=False
    )
    with pytest.raises(ValueError, match="but the stream runs at"):
        processor.process(blocks(1))


def test_matching_geometry_is_accepted(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(
        stub_flow,
        tmp_path / "out.h5",
        options={"samp_rate": 2.4e6, "center_frequency": 1.4205e9},
        load_data=False,
    )
    assert processor.process(blocks(1)).samples == 4096


def test_declared_centre_must_match_the_stream(stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(
        stub_flow, tmp_path / "out.h5", options={"center_frequency": 1.0e9}, load_data=False
    )
    with pytest.raises(ValueError, match="centred at"):
        processor.process(blocks(1))


def test_observe_with_the_gnuradio_processor(radio_client, stub_flow: Path, tmp_path: Path) -> None:
    processor = GNURadioProcessor(stub_flow, tmp_path / "obs.h5", options={"fft_size": 128})
    result = radio_client.observe(max_samples=16_384, name="named", processor=processor)
    assert isinstance(result, FlowResult)
    assert result.samples == 16_384
    assert result.fullband.power.shape[1] == 128
    assert result.fullband.attrs["center_frequency"] == pytest.approx(1.4205e9)
