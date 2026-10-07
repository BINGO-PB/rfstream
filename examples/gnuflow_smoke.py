#!/usr/bin/env python3
"""Smoke-test the headless MiniCorneta flow without any hardware.

Runs four independent cases end to end and checks what landed on disk:

1. ``noise``     — the flow runs on its own for a fixed time;
2. ``feeder``    — a tone is pushed in as CU8 and must appear in the right channel;
3. ``file``      — a recorded CU8 file is streamed through the flow;
4. ``processor`` — the same flow is driven by
   :class:`rfstream.processors.gnuradio.GNURadioProcessor`, the path the
   application uses.

It reads the HDF5 output with h5py directly (no xarray), so it only needs
``gnuradio``, ``numpy`` and ``h5py``.  On a host whose GNU Radio Python bindings
were built against NumPy 1.x, run it from an environment that provides NumPy 1.x::

    python3 -m venv --system-site-packages /tmp/grvenv
    /tmp/grvenv/bin/pip install --force-reinstall --no-deps h5py 'numpy<2'
    PYTHONPATH=python /tmp/grvenv/bin/python examples/gnuflow_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import h5py
    from gnuradio import gr  # noqa: F401
except ImportError as exc:  # pragma: no cover - environment guard
    print(f"SKIP: gnuradio/h5py unavailable ({exc})")
    raise SystemExit(0) from None

from gnuflow.minicorneta import MiniCornetaFlow, build_flow

SAMPLE_RATE = 2.0e6
CENTER_FREQUENCY = 1_420_405_751.0
NUM_CHANS = 5
INTEGRATION = 0.05
CHANNEL_BW = SAMPLE_RATE / NUM_CHANS


def cu8_tone(offset: float, count: int, *, amplitude: float = 0.4) -> np.ndarray:
    """Encode a complex tone at ``offset`` hertz as CU8 samples."""
    time_axis = np.arange(count) / SAMPLE_RATE
    iq = amplitude * np.exp(2j * np.pi * offset * time_axis)
    in_phase = np.round(iq.real * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    quadrature = np.round(iq.imag * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    return np.stack([in_phase, quadrature], axis=1)


def check(condition: bool, message: str) -> None:
    """Raise ``AssertionError`` with a readable message when a check fails."""
    if not condition:
        raise AssertionError(message)
    print(f"  ok: {message}")


def read_groups(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read every spectrum group of an HDF5 file."""
    groups: dict[str, dict[str, np.ndarray]] = {}
    with h5py.File(path, "r") as handle:
        assert handle.attrs["schema"] == "rfstream.hdf5.spectra"
        for name in handle:
            if name == "channels":
                for channel in handle["channels"]:
                    groups[f"channels/{channel}"] = _read_group(handle[f"channels/{channel}"])
            else:
                groups[name] = _read_group(handle[name])
    return groups


def _read_group(group: h5py.Group) -> dict[str, np.ndarray]:
    """Read the datasets of one spectrum group."""
    return {
        "frequency": np.asarray(group["frequency"][...]),
        "power": np.asarray(group["power"][...]),
        "timestamps": np.asarray(group["timestamps"][...]),
        "n_spectra": np.asarray(group["n_spectra"][...]),
        "center_frequency": float(group.attrs["center_frequency"]),
    }


def case_noise(directory: Path) -> None:
    """Run the flow on its internal noise source."""
    print("case: noise source")
    output = directory / "noise.h5"
    flow = build_flow(
        output,
        source="noise",
        integration=INTEGRATION,
        seed=1,
        num_chans=NUM_CHANS,
        samp_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
    )
    flow.start()
    try:
        time.sleep(1.0)
    finally:
        flow.close()

    groups = read_groups(output)
    check("fullband" in groups, "fullband spectrum written")
    check(len(groups) == 1 + NUM_CHANS, f"{NUM_CHANS} channel spectra written")
    fullband = groups["fullband"]
    check(fullband["power"].shape[1] == 4096, "fullband FFT size honoured")
    check(fullband["power"].shape[0] >= 5, "several rows integrated")
    check(
        np.all(np.diff(fullband["timestamps"]) > 0.0),
        "absolute timestamps increase",
    )
    check(
        abs(fullband["frequency"].mean() - CENTER_FREQUENCY) < SAMPLE_RATE / 10,
        "fullband frequency axis centred on the tuner",
    )
    channel = groups["channels/ch0"]
    check(abs(channel["center_frequency"] - CENTER_FREQUENCY) < 1.0, "DC channel centred")
    check(np.all(np.isfinite(channel["power"])), "channel power is finite")


def case_feeder(directory: Path) -> None:
    """Push a tone into the flow and check it lands in the right channel."""
    print("case: python feeder")
    output = directory / "feeder.h5"
    flow = MiniCornetaFlow(
        output,
        source="feeder",
        integration=INTEGRATION,
        num_chans=NUM_CHANS,
        samp_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
    )
    total = 400_000
    samples = cu8_tone(0.0, total)
    flow.start()
    try:
        for start in range(0, total, 65_536):
            flow.push(samples[start : start + 65_536])
        flow.close_input()
        check(flow.wait_processed(total, timeout=30.0), "flow consumed every pushed sample")
    finally:
        flow.close()

    groups = read_groups(output)
    fullband = groups["fullband"]
    peak = int(fullband["power"][-1].argmax())
    check(
        abs(fullband["frequency"][peak] - CENTER_FREQUENCY) < 2 * SAMPLE_RATE / 4096,
        f"fullband peak at the injected frequency ({fullband['frequency'][peak]:.0f} Hz)",
    )
    per_channel = {
        name: group["power"].max() for name, group in groups.items() if "channels" in name
    }
    strongest = max(per_channel, key=per_channel.__getitem__)
    check(strongest == "channels/ch0", f"DC tone concentrated in the DC channel ({strongest})")
    check(
        abs(groups["channels/ch0"]["center_frequency"] - CENTER_FREQUENCY) < 1.0,
        "ch0 is the DC channel",
    )
    check(
        abs(groups["channels/ch1"]["center_frequency"] - (CENTER_FREQUENCY + CHANNEL_BW)) < 1.0,
        "ch1 sits one channel above the centre",
    )


def case_file(directory: Path) -> None:
    """Stream a recorded CU8 file through the flow."""
    print("case: file source")
    capture = directory / "capture.cu8"
    samples = cu8_tone(CHANNEL_BW, 400_000)
    samples.tofile(capture)
    output = directory / "file.h5"

    flow = build_flow(
        output,
        source="file",
        input_file=capture,
        integration=INTEGRATION,
        realtime=False,
        num_chans=NUM_CHANS,
        samp_rate=SAMPLE_RATE,
        center_frequency=CENTER_FREQUENCY,
    )
    flow.start()
    try:
        deadline = time.monotonic() + 30.0
        while (
            time.monotonic() < deadline and flow.fullband_sink.samples_seen < samples.shape[0] // 2
        ):
            time.sleep(0.05)
    finally:
        flow.close()

    groups = read_groups(output)
    channel = groups["channels/ch1"]
    check(channel["power"].shape[0] >= 1, "file capture produced rows")
    check(
        abs(channel["center_frequency"] - (CENTER_FREQUENCY + CHANNEL_BW)) < 1.0,
        "ch1 sits one channel above the centre",
    )
    fullband = groups["fullband"]
    processed = fullband["n_spectra"].sum()
    check(processed > 0, f"file frames integrated ({processed} frames)")


def case_processor(directory: Path) -> None:
    """Drive the real flow through the application-side processor."""
    print("case: GNURadioProcessor")
    from rfstream.core import StreamBlock
    from rfstream.processors import GNURadioProcessor

    output = directory / "processor.h5"
    flow_path = Path(__file__).resolve().parents[1] / "python" / "gnuflow" / "minicorneta.py"
    processor = GNURadioProcessor(
        flow=flow_path,
        output=output,
        options={
            "source": "feeder",
            "integration": INTEGRATION,
            "num_chans": NUM_CHANS,
            "samp_rate": SAMPLE_RATE,
            "center_frequency": CENTER_FREQUENCY,
        },
        drain_timeout=30.0,
        load_data=False,
    )
    total = 400_000
    samples = cu8_tone(CHANNEL_BW, total)
    block_size = 65_536

    def blocks():
        for index, start in enumerate(range(0, total, block_size)):
            chunk = samples[start : start + block_size]
            yield StreamBlock(
                samples=chunk,
                sample_index=index * block_size,
                sample_rate=SAMPLE_RATE,
                center_frequency=CENTER_FREQUENCY,
            )

    result = processor.process(blocks(), observation_id="smoke")
    check(result.samples == total, "processor pushed every sample")
    check(result.report["rows"]["fullband"] >= 1, "processor report carries row counts")

    groups = read_groups(output)
    check(groups["channels/ch1"]["power"].shape[0] >= 1, "channelizer rows written")
    peak = {name: group["power"].max() for name, group in groups.items() if "channels" in name}
    strongest = max(peak, key=peak.__getitem__)
    check(strongest == "channels/ch1", f"tone in the expected channel ({strongest})")


def main() -> int:
    """Run every smoke case in a temporary directory."""
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    with tempfile.TemporaryDirectory(prefix="minicorneta-smoke-") as tmp:
        directory = Path(tmp)
        case_noise(directory)
        case_feeder(directory)
        case_file(directory)
        case_processor(directory)
    print("PASS: miniCorneta flow smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
