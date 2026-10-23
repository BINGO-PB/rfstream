#!/usr/bin/env python3
"""Real mode: acquire from the appliance and run the flow on the live samples.

This is the only place where the three layers meet end to end with hardware:
``rfstreamd`` on the Raspberry Pi sends CU8 over UDP, :class:`RFClient` receives
it, :class:`GNURadioProcessor` pushes the blocks into the headless PFB flow, and
the flow writes HDF5 with absolute UTC timestamps and frequency axes.

It must run on an interpreter that can import GNU Radio (see ``make gr-info``):
here that is the Python 3.10 conda env, not the project venv, because compiled
extensions are ABI-specific.  Reading the result back needs only h5py; for the
xarray view use :func:`rfstream.hdf5.read_spectra_hdf5` from the venv.

    make flow-live
    make flow-live FLOW_LIVE_ARGS="--duration 5 --integration 0.5 --gain 20"
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import h5py
    from gnuradio import gr  # noqa: F401
except ImportError as exc:  # pragma: no cover - environment guard
    print(f"SKIP: gnuradio/h5py unavailable ({exc})")
    print("      run with the interpreter that has GNU Radio, e.g.")
    print("      make flow-live GR_PY=/opt/miniforge3/envs/gnuradio310/bin/python")
    raise SystemExit(2) from None

from rfstream.astronomy import HI_REST_FREQUENCY
from rfstream.client import RFClient
from rfstream.processors import GNURadioProcessor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "192.168.10.2"
DEFAULT_OUTPUT = ROOT / "observations" / "gnuflow_live.h5"
DEFAULT_FLOW = ROOT / "python" / "gnuflow" / "minicorneta.py"

DC_SAFE_OFFSET = 500e3
"""How far to the right of the tuner centre the HI line is placed, in hertz.

The RTL-SDR emits a spurious spike at the tuner centre (DC offset, LO leakage and
1/f noise together).  Tuning the line *at* the centre puts the measurement on top
of the worst artefact the receiver has, so the tuner is set below the line and the
line sits to the right of it.  About one channelizer channel (500 kHz against
480 kHz per channel) is wide enough to clear the spike and still keeps the line
inside the best-placed output of the filter bank.
"""

PROGRESS_SECONDS = 5.0
"""How often to print a progress line, in seconds of acquisition."""


def parse_args(argv=None):
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST, help="rfstreamd host")
    parser.add_argument("--duration", type=float, default=2.0, help="acquisition seconds")
    parser.add_argument("--name", default="live_001", help="label stored in the flow output")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--flow", type=Path, default=DEFAULT_FLOW)
    parser.add_argument("--overwrite", action="store_true", help="replace the output file")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="start without the interactive confirmation prompt",
    )
    parser.add_argument(
        "--line-frequency",
        type=float,
        default=HI_REST_FREQUENCY,
        help="HI rest frequency, Hz",
    )
    parser.add_argument(
        "--line-offset",
        type=float,
        default=DC_SAFE_OFFSET,
        help="place the line this far right of the tuner centre, Hz",
    )
    parser.add_argument(
        "--center-frequency",
        type=float,
        default=None,
        help="tuner centre, Hz (default: line minus offset)",
    )
    parser.add_argument("--sample-rate", type=float, default=2.4e6)
    parser.add_argument("--gain", type=float, default=40.0)
    parser.add_argument("--block-samples", type=int, default=65_536)
    parser.add_argument("--num-chans", type=int, default=5)
    parser.add_argument("--fft-size", type=int, default=1024)
    parser.add_argument("--integration", type=float, default=0.25)
    parser.add_argument("--timeout", type=float, default=30.0, help="flow drain timeout")
    parser.add_argument(
        "--stream-timeout",
        type=float,
        default=5.0,
        help="seconds without a datagram before giving up",
    )
    return parser.parse_args(argv)


def summarise(path: Path) -> int:
    """Print what the flow wrote; return the number of problems found."""
    problems = 0
    with h5py.File(path, "r") as handle:
        print(f"\nHDF5 {path} ({path.stat().st_size / 1024:.0f} KB)")
        print(f"  attrs: {dict(handle.attrs)}")
        names = ["fullband", *(f"channels/{name}" for name in sorted(handle.get("channels", {})))]
        print(
            f"\n{'canal':<14} {'linhas':>6} {'n_espectros':>11} "
            f"{'f0 (MHz)':>10} {'f1 (MHz)':>10} {'início (UTC)':>21} {'pico (dB)':>10}"
        )
        for name in names:
            group = handle[name]
            rows = int(group["power"].shape[0])
            if rows == 0:
                print(f"{name:<14} {rows:>6}  -- nenhuma linha --")
                problems += 1
                continue
            frequency = np.asarray(group["frequency"][...])
            timestamps = np.asarray(group["timestamps"][...])
            power = np.asarray(group["power"][...])
            spectra = int(np.asarray(group["n_spectra"][...]).sum())
            peak = float(10.0 * np.log10(max(power.max(), 1e-30)))
            start = datetime.fromtimestamp(timestamps[0], tz=timezone.utc).isoformat()
            print(
                f"{name:<14} {rows:>6} {spectra:>11} "
                f"{frequency[0] / 1e6:>10.4f} {frequency[-1] / 1e6:>10.4f} "
                f"{start:>21} {peak:>10.2f}"
            )
            if rows < 2:
                print(f"  aviso: {name} tem uma única linha; aumente --duration")
                problems += 1
    return problems


def main(argv=None) -> int:
    """Acquire from the appliance, run the flow, verify the output."""
    args = parse_args(argv)
    if args.output.exists() and not args.overwrite:
        print(f"--output já existe: {args.output} (use --overwrite para substituir)")
        return 1

    radio = RFClient(args.host, timeout=5.0, stream_timeout=args.stream_timeout)
    center = (
        args.center_frequency
        if args.center_frequency is not None
        else args.line_frequency - args.line_offset
    )
    if not args.yes:
        print(
            "\nConfirme a captura:\n"
            f"  appliance: {args.host}\n"
            f"  duração: {args.duration:.0f} s\n"
            f"  ganho: {args.gain} dB\n"
            f"  saída: {args.output}\n"
            "  Confirme que a carga cold/terminação de 50 ohms está conectada."
        )
        try:
            confirmation = input("Digite SIM para iniciar (ou pressione Enter para cancelar): ")
        except (EOFError, KeyboardInterrupt):
            print("\nCaptura cancelada.")
            return 0
        if confirmation.strip().lower() not in {"sim", "s", "yes", "y"}:
            print("Captura cancelada.")
            return 0

    status = radio.configure(
        center_frequency=center,
        sample_rate=args.sample_rate,
        gain=args.gain,
    )
    print(f"appliance {args.host}: streaming={status.streaming} source={status.source}")
    print(
        f"configurado: tuner={center:.0f} Hz  fs={args.sample_rate:.0f} Sa/s  ganho={args.gain} dB"
    )
    print(
        f"linha HI  : {args.line_frequency:.0f} Hz, "
        f"{args.line_frequency - center:+.0f} Hz do centro (spike de DC em 0)"
    )

    processor = GNURadioProcessor(
        flow=args.flow,
        output=args.output,
        options={
            "source": "feeder",
            "num_chans": args.num_chans,
            "channel_fft_size": args.fft_size,
            "integration": args.integration,
            # The flow needs the real geometry: its frequency axis is built from the
            # sample rate, and a wrong rate silently produces wrong frequencies.
            "samp_rate": args.sample_rate,
            "center_frequency": center,
        },
        drain_timeout=args.timeout,
        load_data=False,
    )

    radio.start()
    state = {"samples": 0, "last": time.monotonic()}

    def report_progress(block):
        """Print a line roughly every ``PROGRESS_SECONDS`` of acquisition.

        The processor calls this with each pushed :class:`StreamBlock`, so the
        counter is kept here rather than taken from the processor.
        """
        state["samples"] += block.nsamples
        now = time.monotonic()
        if now - state["last"] >= PROGRESS_SECONDS:
            state["last"] = now
            print(f"  {state['samples'] / args.sample_rate:6.1f} s adquiridos", flush=True)

    try:
        result = radio.observe(
            duration=args.duration,
            name=args.name,
            processor=processor,
            block_samples=args.block_samples,
            progress=report_progress,
        )
    finally:
        radio.stop()

    final = radio.status()
    print(
        f"\naquirido: {result.samples} amostras ({result.samples / args.sample_rate:.3f} s), "
        f"perda de pacotes: {final.lost_packets}"
    )
    print(f"flow: {result.report}")

    problems = summarise(args.output)
    if final.lost_packets:
        print(f"aviso: {final.lost_packets} pacotes perdidos no caminho UDP")
    if problems:
        print(f"FALHOU: {problems} problema(s) no HDF5")
        return 1
    print("\nPASS: modo real — appliance -> UDP -> RFClient -> flow -> HDF5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
