#!/usr/bin/env python3
"""Observação longa gravando **só o produto espectral** integrado (sem CU8).

O produto é um HDF5 de espectros integrados (``rfstream.hdf5``): uma linha por
integração, com 4096 canais e o instante UTC de cada linha.  Quatro horas de CU8
a 2,4 MS/s ocupariam ~69 GB; os mesmos quatro horas integradas de segundo em
segundo ocupam ~0,5 GB, com a informação que a análise usa.  A memória não cresce
com a duração porque tanto a integração (:class:`IQIntegrator`) quanto a escrita
(:class:`HDF5SpectrumWriter`) são streaming.

A aquisição usa o `RFClient` contra o ``rfstreamd`` da Raspberry Pi.  O dongle é
exclusivo: nada mais pode estar com a porta UDP 50000 enquanto a observação roda.

Exemplo::

    # 4 horas, 4096 canais, 1 s por linha
    .venv/bin/python examples/spectral_observation.py --yes

    # ensaio curto sem hardware (a deriva de aquecimento não existe no fake)
    .venv/bin/python examples/spectral_observation.py --fake --duration 60 --yes
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rfstream.analysis import IQIntegrator, cu8_to_complex
from rfstream.astronomy import HI_REST_FREQUENCY
from rfstream.client import RFClient, RFClientError
from rfstream.hdf5 import HDF5SpectrumWriter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "192.168.10.2"
DEFAULT_OUTPUT_DIR = ROOT / "observations"

DC_SAFE_OFFSET = 500e3
"""Distância à direita do centro do tuner onde fica a linha de 21 cm, em hertz.

O RTL-SDR tem um artefato coerente no centro exato do canal (DC offset + fuga do
oscilador local), então a linha é deslocada para que a medida não caia sobre ele.
Ver ``docs/HARDWARE.md``.
"""

DEFAULT_DURATION = 4 * 3600.0
"""Duração padrão da observação, em segundos (4 horas)."""

DEFAULT_PROGRESS_SECONDS = 60.0
"""Intervalo entre linhas de progresso, em segundos."""


def format_duration(seconds: float) -> str:
    """Render a duration in seconds as ``Xd HH:MM:SS``.

    Args:
        seconds: Duration in seconds.

    Returns:
        Compact, fixed-width representation.
    """
    total = int(max(0.0, seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    prefix = f"{days}d " if days else ""
    return f"{prefix}{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass(slots=True)
class SpectralResult:
    """Summary of a finished (or interrupted) spectral observation.

    Attributes:
        path: Product path.
        rows: Number of integrated rows written.
        samples: Complex samples consumed.
        lost_packets: Packets detected missing during the acquisition.
        elapsed: Wall-clock seconds spent acquiring.
        bytes: Size of the product on disk.
    """

    path: Path
    rows: int
    samples: int
    lost_packets: int
    elapsed: float
    bytes: int


class SpectralRecorder:
    """`RFClient` processor: CU8 blocks -> integrated spectra in HDF5.

    Satisfies the ``Processor`` protocol used by :meth:`RFClient.observe`.  The
    ``IQIntegrator`` integrates in streaming mode (one partial row in memory) and
    the ``HDF5SpectrumWriter`` appends one row per integration with its absolute
    UTC timestamp, so neither the memory nor the write cost grows with the
    observation length.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: float,
        center_frequency: float,
        fft_size: int = 4096,
        window: str = "hann",
        integration: float = 1.0,
        remove_dc: bool = False,
        title: str | None = None,
        duration: float | None = None,
        progress_seconds: float = DEFAULT_PROGRESS_SECONDS,
    ) -> None:
        """Configure the recorder.

        Args:
            path: Destination ``*.h5`` file.
            sample_rate: Complex sample rate in samples per second.
            center_frequency: Tuner centre frequency in hertz.
            fft_size: FFT length in samples; also the number of channels.
            window: Window function name (see ``rfstream.analysis``).
            integration: Integration time in seconds per row.
            remove_dc: Subtract the per-frame mean before windowing.
            title: Human-readable description stored in the file.
            duration: Requested duration in seconds, used for the progress ETA.
            progress_seconds: Interval between progress lines, in seconds.
        """
        self.path = Path(path)
        self.sample_rate = float(sample_rate)
        self.center_frequency = float(center_frequency)
        self.fft_size = int(fft_size)
        self.window = window
        self.integration = integration
        self.remove_dc = remove_dc
        self.title = title
        self.duration = duration
        self.progress_seconds = float(progress_seconds)
        self.rows = 0
        self.lost_packets = 0
        self.samples = 0
        self.elapsed = 0.0

    def process(self, blocks, *, observation_id=None, progress=None):  # noqa: ARG002
        """Consume the acquisition blocks and return the finished recorder.

        Args:
            blocks: Finite iterable of :class:`StreamBlock` produced by the client.
            observation_id: Label stored in the product title.
            progress: Unused; kept for the ``Processor`` protocol signature.

        Returns:
            ``self``, holding the row/sample/packet counters.
        """
        integrator = IQIntegrator(
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            fft_size=self.fft_size,
            window=self.window,
            integration=self.integration,
            remove_dc=self.remove_dc,
        )
        started = time.time()
        next_report = started + self.progress_seconds
        with HDF5SpectrumWriter(
            self.path,
            title=self.title or observation_id or "espectro integrado",
            attrs={
                "observation_id": str(observation_id) if observation_id else "",
                "center_frequency": self.center_frequency,
                "sample_rate": self.sample_rate,
                "gain": getattr(self, "gain", 0.0),
                "host": getattr(self, "host", ""),
            },
            overwrite=True,
        ) as writer:
            band = writer.add_channel(
                "fullband",
                frequency=integrator.frequency,
                fullband=True,
                center_frequency=self.center_frequency,
                sample_rate=self.sample_rate,
                attrs={"window": self.window, "integration": self.integration},
            )
            for block in blocks:
                self.lost_packets += block.lost_packets
                for row in integrator.push(cu8_to_complex(block.samples)):
                    band.append(row.power, timestamp=row.timestamp, n_spectra=row.n_spectra)
                    self.rows += 1
                self.samples = integrator.samples_seen
                now = time.time()
                if now >= next_report:
                    self._report(now - started, integrator)
                    next_report = now + self.progress_seconds
            # The final row is a partial integration; its n_spectra records it so
            # it is never confused with a complete one.
            last = integrator.flush()
            if last is not None:
                band.append(last.power, timestamp=last.timestamp, n_spectra=last.n_spectra)
                self.rows += 1
        self.elapsed = time.time() - started
        return self

    def _report(self, elapsed: float, integrator: IQIntegrator) -> None:
        """Print one progress line.

        Args:
            elapsed: Wall-clock seconds since the acquisition started.
            integrator: Running integrator, used for the sample counter.
        """
        if self.duration:
            fraction = min(1.0, elapsed / self.duration)
            clock = f"{format_duration(elapsed)} de {format_duration(self.duration)}"
            if fraction >= 1.0:
                eta = ""
            else:
                remaining = (1.0 - fraction) * elapsed / max(fraction, 1e-9)
                eta = f" ETA {format_duration(remaining)}"
        else:
            eta = ""
            clock = format_duration(elapsed)
        rate = integrator.samples_seen / max(elapsed, 1e-9) / 1e6
        size_mb = self.path.stat().st_size / 1e6 if self.path.exists() else 0.0
        print(
            f"[{clock}] {self.rows:6d} linhas | {rate:4.2f} MS/s | "
            f"perdas {self.lost_packets} | {size_mb:6.1f} MB{eta}",
            flush=True,
        )


def resolve_output(args: argparse.Namespace) -> Path:
    """Return the destination path, stamping the UTC start time when unset.

    Args:
        args: Parsed command line.

    Returns:
        Absolute destination ``*.h5`` path.
    """
    if args.output is not None:
        return args.output
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M")
    return args.output_dir / f"spectral_{stamp}.h5"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Optional argument list.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="host do rfstreamd")
    parser.add_argument("--fake", action="store_true", help="ensaio sem hardware (fonte fake)")
    parser.add_argument("--control-port", type=int, default=50_001)
    parser.add_argument("--data-port", type=int, default=50_000)
    parser.add_argument("--bind-host", default="0.0.0.0", help="interface local do plano de dados")
    parser.add_argument("--stream-timeout", type=float, default=10.0, help="s sem datagrama")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="segundos")
    parser.add_argument("--output", type=Path, default=None, help="arquivo .h5 de destino")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name", default=None, help="rótulo da observação (observation_id)")

    parser.add_argument("--line-frequency", type=float, default=HI_REST_FREQUENCY, help="Hz")
    parser.add_argument("--line-offset", type=float, default=DC_SAFE_OFFSET, help="Hz")
    parser.add_argument(
        "--center-frequency", type=float, default=None, help="Hz (padrão: linha - offset)"
    )
    parser.add_argument("--sample-rate", type=float, default=2.4e6, help="Sa/s complexos")
    parser.add_argument("--gain", type=float, default=40.0, help="ganho fixo em dB")

    parser.add_argument("--fft-size", type=int, default=4096, help="canais (= FFT)")
    parser.add_argument("--window", default="hann", help="janela espectral")
    parser.add_argument("--integration", type=float, default=1.0, help="s por linha")
    parser.add_argument("--remove-dc", action="store_true", help="subtrair a média por quadro")
    parser.add_argument(
        "--progress-seconds", type=float, default=DEFAULT_PROGRESS_SECONDS, help="s entre linhas"
    )
    parser.add_argument("--yes", action="store_true", help="começar sem confirmação interativa")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one spectral observation and print its summary.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    center = args.center_frequency
    if center is None:
        center = args.line_frequency - args.line_offset
    output = resolve_output(args)

    # Geometry of the product, so the operator sees the cost before starting.
    expected_rows = int(args.duration / args.integration)
    expected_bytes = expected_rows * args.fft_size * 8
    free = shutil.disk_usage(output.parent).free if output.parent.exists() else 0

    print("Observação espectral (só o produto integrado, sem CU8)")
    print(f"  alvo       : {'fake://' if args.fake else args.host}")
    print(f"  tunagem    : {center / 1e6:.6f} MHz (linha a {args.line_offset / 1e3:+.0f} kHz)")
    print(
        f"  aquisição  : {format_duration(args.duration)} a {args.sample_rate / 1e6:.1f} MS/s, "
        f"ganho {args.gain} dB"
    )
    print(
        f"  produto    : {args.fft_size} canais | {args.integration:.1f} s por linha | "
        f"~{expected_rows} linhas (~{expected_bytes / 1e6:.0f} MB)"
    )
    print(f"  destino    : {output}")
    if free:
        print(f"  espaço     : {free / 1e9:.0f} GB livres em {output.parent}")
    print(
        f"  CU8 cru    : NÃO será gravado (~"
        f"{args.duration * args.sample_rate * 2 / 1e9:.0f} GB economizados)"
    )

    if not args.yes:
        try:
            answer = input("Começar a aquisição? [s/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"s", "y", "sim", "yes"}:
            print("Abortado.")
            return 1

    target = "fake://" if args.fake else args.host
    radio = RFClient(
        target,
        control_port=args.control_port,
        data_port=args.data_port,
        bind_host=args.bind_host,
        stream_timeout=args.stream_timeout,
    )
    recorder = SpectralRecorder(
        output,
        sample_rate=args.sample_rate,
        center_frequency=center,
        fft_size=args.fft_size,
        window=args.window,
        integration=args.integration,
        remove_dc=args.remove_dc,
        title=args.name or f"observação espectral em {center / 1e6:.6f} MHz",
        duration=args.duration,
        progress_seconds=args.progress_seconds,
    )
    recorder.host = target  # type: ignore[attr-defined]
    recorder.gain = args.gain  # type: ignore[attr-defined]

    started = time.time()
    try:
        radio.configure(center_frequency=center, sample_rate=args.sample_rate, gain=args.gain)
        radio.start()
        print("aquisição iniciada\n", flush=True)
        radio.observe(duration=args.duration, processor=recorder)
    except KeyboardInterrupt:
        print("\ninterrompido pelo operador", flush=True)
    except RFClientError as exc:
        print(f"\nerro de cliente: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"\nerro de rede/socket: {exc}", file=sys.stderr)
        return 3
    finally:
        try:
            if radio.state.value == "streaming":
                radio.stop()
        except RFClientError:
            pass
        radio.disconnect()

    elapsed = time.time() - started
    status = radio.status()
    result = SpectralResult(
        path=output,
        rows=recorder.rows,
        samples=recorder.samples,
        lost_packets=recorder.lost_packets,
        elapsed=elapsed,
        bytes=output.stat().st_size if output.exists() else 0,
    )

    print("\nResumo")
    per_row = result.elapsed / max(result.rows, 1)
    print(
        f"  duração real   : {format_duration(result.elapsed)} "
        f"(pedido {format_duration(args.duration)})"
    )
    print(f"  linhas gravadas: {result.rows} ({per_row:.3f} s por linha)")
    print(f"  amostras       : {result.samples / 1e6:.1f} M complexas")
    print(f"  pacotes perdidos: {result.lost_packets}")
    print(f"  arquivo        : {result.path} ({result.bytes / 1e6:.1f} MB)")
    if status.samples_received:
        print(
            f"  status do cliente: {status.samples_received / 1e6:.1f} M amostras, "
            f"{status.lost_packets} perdas"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
