"""End-to-end test of the documented v1.0 definition of done.

It walks the whole chain with the networked fake daemon: configure, acquire,
record raw data, build a waterfall, integrate, remove the baseline and present
the result as an HI velocity spectrum - the same code path a real RTL-SDR uses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("xarray")

import numpy as np

from rfstream.analysis import Spectrometer, remove_baseline
from rfstream.astronomy import HISpectrum
from rfstream.client import RFClient
from rfstream.fakeserver import FakeServer
from rfstream.observation import Observation

LINE_FREQUENCY = 1_420_000_000.0 + 400_751.0


def remote_client(server: FakeServer) -> RFClient:
    """Client pointed at the running fake daemon."""
    return RFClient(
        "127.0.0.1",
        control_port=server.control_port,
        data_port=server.data_port,
        stream_timeout=5.0,
    )


def test_definition_of_done_pipeline(fake_server: FakeServer, tmp_path: Path) -> None:
    """Acquire -> record -> waterfall -> baseline -> HI velocity, over UDP."""
    raw = tmp_path / "galactic_hi_001"
    with remote_client(fake_server) as radio:
        radio.configure(
            center_frequency=LINE_FREQUENCY,
            sample_rate=2.4e6,
            gain=40,
        )
        radio.start()
        observation = radio.observe(duration=0.1, output=raw)

    assert isinstance(observation, Observation)
    assert observation.sample_count >= 240_000 - 1

    waterfall = Spectrometer(nfft=1024, window="hann", integration=0.05).process(observation)
    assert waterfall.power.dims == ("time", "frequency")
    assert waterfall.attrs["observation_id"] == "galactic_hi_001"
    assert waterfall.attrs["source"] == "udp"

    spectrum = waterfall.power.mean("time")
    result = remove_baseline(
        spectrum,
        method="polynomial",
        degree=3,
        mask=[(LINE_FREQUENCY - 100e3, LINE_FREQUENCY + 100e3)],
    )
    assert {"power_raw", "baseline", "power_corrected"} <= set(result.data_vars)

    hi = HISpectrum(result).to_velocity()
    velocity = hi.dataset["velocity"].values
    corrected = hi.dataset["power_corrected"].values
    peak = velocity[int(corrected.argmax())]
    assert abs(peak) < 5.0  # the fake line sits at the configured centre
    assert np.all(np.diff(velocity) < 0)

    sidecar = json.loads((tmp_path / "galactic_hi_001.json").read_text(encoding="utf-8"))
    assert sidecar["source"] == "udp"
    assert sidecar["sample_count"] == observation.sample_count
    assert sidecar["extra"]["observation_id"] == "galactic_hi_001"


def test_validation_script_runs_against_the_fake(tmp_path: Path) -> None:
    """The staged hardware validation script must pass in fake mode."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        from rtl_sdr_validation import main
    finally:
        sys.path.pop(0)

    exit_code = main(
        [
            "--fake",
            "--frequency",
            str(LINE_FREQUENCY),
            "--duration",
            "0.2",
            "--nfft",
            "1024",
            "--integration",
            "0.05",
            "--output-dir",
            str(tmp_path / "observations"),
        ]
    )
    assert exit_code == 0
