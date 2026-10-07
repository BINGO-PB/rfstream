"""Sequential RTL-SDR validation of the whole rfstream stack.

The same script runs against the fake source (``--fake``) and against real
hardware (``--host raspberry.local``), so the hardware campaign is a validation
of a backend rather than the start of development.

Stages, in order:

1. control plane reachable;
2. configuration applied (fc, fs, gain);
3. streaming and packet-loss measurement;
4. raw recording to ``.cu8`` + ``.json``;
5. spectrogram, DC spike and RFI survey;
6. baseline removal on the integrated spectrum;
7. HI velocity axis (and LSRK when astropy and a pointing are available).

Usage::

    python examples/rtl_sdr_validation.py --fake
    python examples/rtl_sdr_validation.py --host 192.168.1.40 --duration 5 \
        --ra 266.4051 --dec -28.9362
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rfstream import RFClient, RFClientError, RFClientStateError


@dataclass
class StageResult:
    """Outcome of one validation stage."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class Report:
    """Collected validation results."""

    stages: list[StageResult] = field(default_factory=list)

    def record(self, name: str, passed: bool, detail: str = "") -> None:
        """Append a stage result and print it immediately."""
        marker = "PASS" if passed else "FAIL"
        self.stages.append(StageResult(name, passed, detail))
        print(f"[{marker}] {name}: {detail}")

    @property
    def ok(self) -> bool:
        """Whether every stage passed."""
        return all(stage.passed for stage in self.stages)

    def summary(self) -> str:
        """Return a one-line summary."""
        passed = sum(1 for stage in self.stages if stage.passed)
        return f"{passed}/{len(self.stages)} stages passed"


def measure_packet_loss(client: RFClient, blocks: int = 8) -> tuple[int, int]:
    """Read a few blocks and return ``(samples, lost_packets)``."""
    samples = 0
    lost = 0
    for _ in range(blocks):
        block = client.read(262_144)
        samples += block.nsamples
        lost += block.lost_packets
    return samples, lost


def main(argv: list[str] | None = None) -> int:
    """Run the staged validation.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code: zero when every stage passed.
    """
    parser = argparse.ArgumentParser(description="Validate the rfstream stack end to end")
    parser.add_argument("--host", default="raspberry.local", help="daemon host")
    parser.add_argument("--fake", action="store_true", help="validate against the fake source")
    parser.add_argument("--control-port", type=int, default=50_001)
    parser.add_argument("--data-port", type=int, default=50_000)
    parser.add_argument("--frequency", type=float, default=1_420_405_751.0, help="centre, Hz")
    parser.add_argument("--sample-rate", type=float, default=2.4e6, help="samples/s")
    parser.add_argument("--gain", default="40", help="gain in dB or 'auto'")
    parser.add_argument("--duration", type=float, default=3.0, help="recording seconds")
    parser.add_argument("--nfft", type=int, default=4096)
    parser.add_argument("--integration", type=float, default=0.5, help="integration seconds")
    parser.add_argument("--output-dir", type=Path, default=Path("observations"))
    parser.add_argument("--ra", type=float, default=None, help="pointing RA, degrees")
    parser.add_argument("--dec", type=float, default=None, help="pointing Dec, degrees")
    parser.add_argument("--longitude", type=float, default=None, help="site longitude, degrees")
    parser.add_argument("--latitude", type=float, default=None, help="site latitude, degrees")
    parser.add_argument("--height", type=float, default=0.0, help="site height, metres")
    arguments = parser.parse_args(argv)

    report = Report()
    gain: float | str = arguments.gain if arguments.gain == "auto" else float(arguments.gain)

    if arguments.fake:
        print("validating against the in-process fake source")
        client = RFClient.fake(seed=1, signal_frequency=arguments.frequency - 405_751.0)
    else:
        print(f"validating against {arguments.host}")
        client = RFClient(
            arguments.host,
            control_port=arguments.control_port,
            data_port=arguments.data_port,
            stream_timeout=5.0,
        )

    try:
        _stage_control(client, report)
        _stage_configure(client, report, arguments.frequency, arguments.sample_rate, gain)
        _stage_streaming(client, report)
        observation = _stage_recording(client, report, arguments)
        waterfall = _stage_spectrogram(observation, report, arguments)
        spectrum_result = _stage_baseline(waterfall, report)
        _stage_hi(spectrum_result, report, arguments)
    except (RFClientError, RFClientStateError, OSError) as error:
        report.record("unexpected failure", False, str(error))
    finally:
        client.disconnect()

    print(f"\n{report.summary()}")
    return 0 if report.ok else 1


def _stage_control(client: RFClient, report: Report) -> None:
    """Verify that the control plane answers with structured status."""
    status = client.connect()
    report.record(
        "control plane",
        status.sample_rate > 0 and status.center_frequency > 0,
        f"state={status.state} streaming={status.streaming} "
        f"fc={status.center_frequency:.0f} Hz fs={status.sample_rate:.0f} Sa/s "
        f"protocol={status.protocol_version}",
    )


def _stage_configure(
    client: RFClient,
    report: Report,
    frequency: float,
    sample_rate: float,
    gain: float | str,
) -> None:
    """Verify that the requested configuration is acknowledged."""
    status = client.configure(center_frequency=frequency, sample_rate=sample_rate, gain=gain)
    applied = (
        abs(status.center_frequency - frequency) < 1.0
        and abs(status.sample_rate - sample_rate) < 1.0
    )
    report.record(
        "configuration",
        applied,
        f"requested fc={frequency:.0f} fs={sample_rate:.0f} gain={gain}; "
        f"device reports fc={status.center_frequency:.0f} fs={status.sample_rate:.0f} "
        f"gain={status.gain}",
    )


def _stage_streaming(client: RFClient, report: Report) -> None:
    """Verify CU8 transport and quantify packet loss."""
    client.start()
    started = time.monotonic()
    samples, lost = measure_packet_loss(client)
    elapsed = time.monotonic() - started
    rate = samples / elapsed / 1e6
    status = client.status()
    expected = status.sample_rate / 1e6
    loss_ratio = lost / max(1, lost + samples / 700)

    # The in-process fake generates on demand and is therefore not paced: only a
    # real daemon can be validated against the wall-clock rate.
    paced = status.source == "udp"
    rate_ok = 0.7 * expected <= rate <= 1.2 * expected if paced else samples > 0
    rate_note = f"{rate:.2f} MS/s, expected ~{expected:.2f}" if paced else "not paced (fake)"
    report.record(
        "streaming",
        samples > 0 and loss_ratio < 0.01 and rate_ok,
        f"{samples} samples in {elapsed:.2f} s ({rate_note}), "
        f"lost packets={lost} ({loss_ratio:.3%})",
    )


def _stage_recording(client: RFClient, report: Report, arguments: argparse.Namespace) -> object:
    """Record raw data to disk and verify the sidecar."""
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    output = arguments.output_dir / "validation_001.cu8"
    observation = client.observe(
        duration=arguments.duration,
        output=output,
        overwrite=True,
        metadata={"pointing": {"ra": arguments.ra, "dec": arguments.dec}},
    )
    client.stop()

    recorded = output.stat().st_size
    expected = observation.sample_count * 2
    report.record(
        "recording",
        recorded == expected and observation.sample_count > 0,
        f"{observation.sample_count} samples, {recorded} bytes, "
        f"loss={observation.metadata.packet_loss}, file={output}",
    )
    return observation


def _stage_spectrogram(
    observation: object, report: Report, arguments: argparse.Namespace
) -> object:
    """Build a waterfall and survey the DC spike and strong RFI."""
    from rfstream.analysis import Spectrometer

    spectrometer = Spectrometer(
        nfft=arguments.nfft, window="hann", integration=arguments.integration
    )
    waterfall = spectrometer.process(observation)
    integrated = waterfall.power.mean("time").values
    frequency = waterfall.frequency.values
    centre = int(np.argmin(np.abs(frequency - waterfall.attrs["center_frequency"])))
    neighbourhood = integrated[max(0, centre - 3) : centre + 4]
    dc_ratio = float(neighbourhood.max() / np.median(integrated))
    strongest = float(np.max(integrated) / np.median(integrated))
    report.record(
        "spectrogram",
        waterfall.sizes["frequency"] == arguments.nfft and np.isfinite(integrated).all(),
        f"{waterfall.sizes['time']} rows x {waterfall.sizes['frequency']} channels, "
        f"integration={waterfall.attrs['integration_time_actual']:.3f} s, "
        f"DC/median={dc_ratio:.1f}, peak/median={strongest:.1f}",
    )
    return waterfall


def _stage_baseline(waterfall: object, report: Report) -> object:
    """Remove a polynomial baseline from the integrated spectrum."""
    from rfstream.analysis import remove_baseline

    spectrum = waterfall.power.mean("time")
    result = remove_baseline(spectrum, method="polynomial", degree=3)
    residual = result.power_corrected.values
    raw_spread = float(np.std(result.power_raw.values) / np.mean(result.power_raw.values))
    corrected_spread = float(np.std(residual) / np.mean(result.power_raw.values))
    report.record(
        "baseline",
        corrected_spread < raw_spread,
        f"method=polynomial degree=3, relative spread {raw_spread:.4f} -> {corrected_spread:.4f}",
    )
    return result


def _stage_hi(result: object, report: Report, arguments: argparse.Namespace) -> None:
    """Convert the spectrum to HI velocity and, when possible, to LSRK."""
    from rfstream.astronomy import HISpectrum

    hi = HISpectrum(result).to_velocity()
    velocity = hi.dataset["velocity"].values
    report.record(
        "HI velocity",
        np.all(np.diff(velocity) < 0) and "velocity" in hi.dataset.coords,
        f"velocity range {velocity.min():.1f} to {velocity.max():.1f} km/s",
    )

    if arguments.ra is None or arguments.dec is None:
        report.record("LSRK", True, "skipped: pass --ra/--dec to correct the frame")
        return
    if arguments.longitude is None or arguments.latitude is None:
        report.record("LSRK", True, "skipped: pass --longitude/--latitude for the site")
        return
    try:
        corrected = hi.to_lsrk(
            (arguments.longitude, arguments.latitude, arguments.height),
            (arguments.ra, arguments.dec),
        )
    except ImportError as error:
        report.record("LSRK", True, f"skipped: {error}")
        return
    shift = corrected.dataset["velocity"].values - velocity
    report.record(
        "LSRK",
        bool(np.allclose(shift, corrected.dataset.attrs["lsrk_correction_km_s"])),
        f"correction {corrected.dataset.attrs['lsrk_correction_km_s']:+.2f} km/s",
    )


if __name__ == "__main__":  # pragma: no cover - script entry point
    sys.exit(main())
