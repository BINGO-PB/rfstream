"""Determine the frequency ordering of the PFB channelizer outputs."""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np

from gnuflow.minicorneta import MiniCornetaFlow

SAMPLE_RATE = 2.0e6
NUM_CHANS = 5
CHANNEL_BW = SAMPLE_RATE / NUM_CHANS
CENTER = 1_420_405_751.0


def cu8_tone(offset: float, count: int, amplitude: float = 0.4) -> np.ndarray:
    """Encode a complex tone at ``offset`` hertz as CU8 samples."""
    axis = np.arange(count) / SAMPLE_RATE
    iq = amplitude * np.exp(2j * np.pi * offset * axis)
    return np.stack(
        [
            np.round(iq.real * 127.5 + 127.5).clip(0, 255).astype(np.uint8),
            np.round(iq.imag * 127.5 + 127.5).clip(0, 255).astype(np.uint8),
        ],
        axis=1,
    )


def strongest_channel(path: Path) -> tuple[str, float]:
    """Return the channel with the highest peak power, and the gap to the next."""
    powers: dict[str, float] = {}
    with h5py.File(path, "r") as handle:
        for name in handle["channels"]:
            powers[name] = float(np.asarray(handle[f"channels/{name}/power"][...]).max())
    ordered = sorted(powers.items(), key=lambda item: item[1], reverse=True)
    return ordered[0][0], ordered[0][1] / max(ordered[1][1], 1e-30)


def main() -> int:
    """Run one tone per candidate offset and print the winning channel."""
    total = 200_000
    with tempfile.TemporaryDirectory(prefix="chanmap-") as tmp:
        for offset in (-2 * CHANNEL_BW, -CHANNEL_BW, 0.0, CHANNEL_BW, 2 * CHANNEL_BW):
            output = Path(tmp) / f"tone_{int(offset)}.h5"
            flow = MiniCornetaFlow(
                output,
                source="feeder",
                integration=0.05,
                num_chans=NUM_CHANS,
                samp_rate=SAMPLE_RATE,
                center_frequency=CENTER,
            )
            samples = cu8_tone(offset, total)
            flow.start()
            try:
                flow.push(samples)
                flow.close_input()
                flow.wait_processed(total, timeout=30.0)
            finally:
                flow.close()
            winner, ratio = strongest_channel(output)
            print(
                f"offset {offset:+.0f} Hz ({offset / CHANNEL_BW:+.1f} bw)"
                f" -> {winner} (x{ratio:.1f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
