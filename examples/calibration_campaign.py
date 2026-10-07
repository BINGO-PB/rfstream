#!/usr/bin/env python3
"""Campanha de calibração do RTL-SDR: aquecimento, cargas hot/cold e céu.

Cada etapa é medida com o mesmo ganho fixo e a mesma sintonia, e o produto é um
HDF5 de espectros integrados com timestamps UTC (o fluxo headless do GNU Radio).
O par hot/cold dá o ganho e a temperatura de sistema por canal; o céu é o que
esses números depois calibram.

A campanha é sequencial: as duas cadeias (polarizações) são medidas uma após a
outra, trocando fisicamente a cadeia no receptor entre elas.  O índice de tudo o
que já foi medido fica em ``<output-dir>/<campanha>/campaign.json``.

A campanha tem **nome**: por padrão ``<data UTC>_<host>`` (ou o que ``--campaign``
disser).  O nome vira subpasta de ``--output-dir`` e prefixo do título de cada
produto, então cada campanha fica identificada sem abrir o manifesto::

    observations/campaign/2026_09_29_192.168.10.2/v_hot.h5

O fluxo roda no interpretador que tem GNU Radio (ver ``make gr-info``); o cliente
e a leitura do produto não precisam dele.  Exemplo de uso::

    make campaign CAMPAIGN_ARGS="--chain v --chain h --dry-run"
    make campaign CAMPAIGN_ARGS="--chain v --chain h --yes"
    make campaign CAMPAIGN_ARGS="--chain v --skip-existing"

    # sem GNU Radio, gravando CU8 cru (só o venv do projeto)
    .venv/bin/python examples/calibration_campaign.py --chain v --raw --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rfstream.astronomy import HI_REST_FREQUENCY
from rfstream.campaign import (
    CalibrationCampaign,
    CampaignReport,
    CampaignStage,
    StageProgress,
    StageResult,
    default_campaign_name,
    default_stages,
)
from rfstream.client import RFClient, RFClientError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "192.168.10.2"
DEFAULT_OUTPUT_DIR = ROOT / "observations" / "campaign"
DEFAULT_FLOW = ROOT / "python" / "gnuflow" / "minicorneta.py"

DC_SAFE_OFFSET = 500e3
"""How far right of the tuner centre the HI line is placed, in hertz.

The RTL-SDR has a coherent spur at the tuner centre; displacing the line by about
one channelizer channel keeps the measurement off it.  See ``docs/HARDWARE.md``.
"""

INSTRUCTIONS = {
    "warmup": (
        "Ligue o receptor na sintonia e no ganho finais e deixe transmitindo; "
        "não mexa em nada até o fim do aquecimento."
    ),
    "hot": "Insira a CARGA HOT (temperatura medida) na entrada do receptor.",
    "cold": "Troque a carga: insira a CARGA COLD (temperatura medida) na entrada do receptor.",
    "sky": "Conecte a antena apontando para o céu na direção combinada e mantenha a apontagem.",
}

PROGRESS_WIDTH = 30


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
    parser.add_argument("--fake", action="store_true", help="ensaiar sem hardware (fonte fake)")
    parser.add_argument("--control-port", type=int, default=50_001)
    parser.add_argument("--data-port", type=int, default=50_000)
    parser.add_argument("--stream-timeout", type=float, default=5.0, help="s sem datagrama")
    parser.add_argument(
        "--chain",
        action="append",
        default=None,
        metavar="LABEL",
        help="rótulo da cadeia; repita para medir mais de uma (padrão: v e h)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--campaign",
        default=None,
        help="nome da campanha; é a subpasta de --output-dir (padrão: data + host em UTC)",
    )
    parser.add_argument("--flow", type=Path, default=DEFAULT_FLOW, help="fluxo GNU Radio")
    parser.add_argument("--raw", action="store_true", help="gravar CU8 cru em vez de espectros")

    parser.add_argument("--line-frequency", type=float, default=HI_REST_FREQUENCY, help="Hz")
    parser.add_argument("--line-offset", type=float, default=DC_SAFE_OFFSET, help="Hz")
    parser.add_argument(
        "--center-frequency", type=float, default=None, help="Hz (padrão: linha - offset)"
    )
    parser.add_argument("--sample-rate", type=float, default=2.4e6, help="Sa/s")
    parser.add_argument("--gain", type=float, default=40.0, help="ganho fixo em dB (sem AGC)")

    parser.add_argument("--num-chans", type=int, default=5, help="canais do canalizador")
    parser.add_argument("--fft-size", type=int, default=1024, help="FFT de cada canal")
    parser.add_argument("--integration", type=float, default=1.0, help="s por linha")
    parser.add_argument("--block-samples", type=int, default=65_536)
    parser.add_argument("--drain-timeout", type=float, default=300.0, help="s de dreno do fluxo")
    parser.add_argument("--progress", type=float, default=30.0, help="s entre linhas de progresso")

    parser.add_argument("--warmup", type=float, default=600.0, help="s de aquecimento")
    parser.add_argument("--hot", type=float, default=600.0, help="s na carga hot")
    parser.add_argument("--cold", type=float, default=600.0, help="s na carga cold")
    parser.add_argument("--sky", type=float, default=1800.0, help="s de céu")

    parser.add_argument("--t-hot", type=float, default=None, help="temperatura da carga hot, K")
    parser.add_argument("--t-cold", type=float, default=None, help="temperatura da carga cold, K")
    parser.add_argument("--ambient", type=float, default=None, help="temperatura ambiente, K")
    parser.add_argument("--ra", type=float, default=None, help="apontamento, graus")
    parser.add_argument("--dec", type=float, default=None, help="apontamento, graus")
    parser.add_argument("--notes", default=None, help="anotação livre para o manifesto")

    parser.add_argument("--overwrite", action="store_true", help="substituir produtos existentes")
    parser.add_argument("--skip-existing", action="store_true", help="manter produtos já medidos")
    parser.add_argument("--yes", action="store_true", help="não esperar Enter entre as etapas")
    parser.add_argument("--dry-run", action="store_true", help="só mostrar o plano")
    return parser.parse_args(argv)


def check_dependencies(raw: bool) -> None:
    """Fail early when an interpreter cannot run the campaign.

    Args:
        raw: Whether the campaign records raw CU8 instead of running the flow.
    """
    try:
        import h5py  # noqa: F401
    except ImportError as error:  # pragma: no cover - environment guard
        print(f"ERRO: falta h5py ({error})")
        print("      use o venv do projeto: .venv/bin/python")
        raise SystemExit(2) from None
    if raw:
        return
    try:
        from gnuradio import gr  # noqa: F401
    except ImportError as error:  # pragma: no cover - environment guard
        print(f"ERRO: o fluxo precisa de GNU Radio ({error})")
        print("      rode com o interpretador do GNU Radio (`make gr-info`) ou use --raw")
        raise SystemExit(2) from None


def metadata_from(args: argparse.Namespace) -> dict[str, object]:
    """Collect the operator annotations that go into the manifest.

    Args:
        args: Parsed arguments.

    Returns:
        Mapping with the annotations that were actually supplied.
    """
    notes: dict[str, object] = {}
    for key, value in (
        ("t_hot", args.t_hot),
        ("t_cold", args.t_cold),
        ("ambient", args.ambient),
        ("notes", args.notes),
    ):
        if value is not None:
            notes[key] = value
    if args.ra is not None or args.dec is not None:
        notes["pointing"] = {"ra": args.ra, "dec": args.dec}
    return notes


def minutes(seconds: float) -> str:
    """Render a duration in seconds as ``H:MM`` or ``M:SS``.

    Args:
        seconds: Duration in seconds.

    Returns:
        A short human-readable duration.
    """
    total = round(seconds)
    if total >= 3600:
        return f"{total / 3600:.2f} h"
    return f"{total // 60}:{total % 60:02d} min"


def print_plan(
    chains: list[str],
    stages: list[CampaignStage],
    campaign: CalibrationCampaign,
    *,
    start: datetime,
) -> datetime:
    """Print the sequence with its wall-clock schedule.

    Args:
        chains: Chain labels, in execution order.
        stages: Stages of every chain.
        campaign: Campaign, used to resolve the product paths.
        start: Moment the first stage would start.

    Returns:
        The instant the last stage would end.
    """
    moment = start
    print(f"\n{'cadeia':<8} {'etapa':<8} {'início':>8} {'fim':>8} {'duração':>10}  produto")
    for chain in chains:
        for stage in stages:
            end = moment + timedelta(seconds=stage.duration)
            product = "-" if not stage.records else str(campaign.product_path(chain, stage))
            print(
                f"{chain:<8} {stage.name:<8} "
                f"{moment.astimezone().strftime('%H:%M:%S'):>8} "
                f"{end.astimezone().strftime('%H:%M:%S'):>8} "
                f"{minutes(stage.duration):>10}  {product}"
            )
            moment = end
        if chain != chains[-1]:
            print(
                f"{'':<8} {'troca':<8} {'':>8} {'':>8} {'~5:00 min':>10}  "
                "trocar a cadeia física no receptor"
            )
    print(f"\ntérmino previsto: {moment.astimezone().strftime('%d/%m %H:%M:%S')}")
    return moment


def main(argv: list[str] | None = None) -> int:
    """Run the campaign from the command line.

    Args:
        argv: Optional argument list.

    Returns:
        Process exit code: zero when every stage finished.
    """
    args = parse_args(argv)
    if not args.dry_run:
        check_dependencies(args.raw)

    chains = args.chain or ["v", "h"]
    center = (
        args.center_frequency
        if args.center_frequency is not None
        else args.line_frequency - args.line_offset
    )
    stages = list(
        default_stages(
            warmup=args.warmup,
            hot=args.hot,
            cold=args.cold,
            sky=args.sky,
            instructions=INSTRUCTIONS,
        )
    )
    metadata = metadata_from(args)
    label = args.campaign or default_campaign_name(args.host, fake=args.fake)

    campaign = CalibrationCampaign(
        output_dir=Path(args.output_dir) / label,
        flow=None if args.raw else args.flow,
        options={
            "num_chans": args.num_chans,
            "channel_fft_size": args.fft_size,
            "integration": args.integration,
        },
        stages=stages,
        block_samples=args.block_samples,
        progress_seconds=args.progress,
        drain_timeout=args.drain_timeout,
        overwrite=args.overwrite,
        skip_existing=args.skip_existing,
        campaign=label,
        metadata=metadata,
        on_progress=progress_printer(),
    )

    print("campanha de calibração hot/cold/céu")
    print(f"  campanha  : {label}")
    print(f"  alvo      : {'fake:// (ensaio)' if args.fake else args.host}")
    print(f"  cadeias   : {', '.join(chains)} (medidas em sequência)")
    print(f"  tuner     : {center / 1e6:.4f} MHz  (linha HI {args.line_frequency / 1e6:.4f} MHz)")
    print(f"  amostragem: {args.sample_rate / 1e6:.1f} MS/s   ganho fixo: {args.gain:.1f} dB")
    print(f"  produto   : {'HDF5 (fluxo GNU Radio)' if not args.raw else 'CU8 cru'}")
    print(f"  manifesto : {campaign.output_dir / 'campaign.json'}")
    if metadata:
        print(f"  anotações : {metadata}")

    print_plan(chains, stages, campaign, start=datetime.now(tz=timezone.utc))
    if args.dry_run:
        print("\n--dry-run: nada foi adquirido.")
        return 0

    total = sum(stage.duration for stage in stages) * len(chains)
    per_chain = total / len(chains)
    print(
        f"\ntempo de aquisição: {minutes(per_chain)} por cadeia, "
        f"{minutes(total)} nas {len(chains)} cadeias"
    )

    radio = (
        RFClient.fake(seed=1, signal_frequency=args.line_frequency - 405_751.0)
        if args.fake
        else RFClient(
            args.host,
            control_port=args.control_port,
            data_port=args.data_port,
            stream_timeout=args.stream_timeout,
        )
    )
    campaign.client = radio

    try:
        status = radio.configure(
            center_frequency=center,
            sample_rate=args.sample_rate,
            gain=args.gain,
        )
        print(
            f"\nreceptor configurado: fc={status.center_frequency:.0f} Hz "
            f"fs={status.sample_rate:.0f} Sa/s ganho={status.gain} fonte={status.source}"
        )
        radio.start()
        report = campaign.run(
            chains,
            before_chain=_chain_prompt(args),
            before_stage=_stage_prompt(args, campaign),
            after_stage=_outcome,
        )
    except (RFClientError, ValueError, OSError, TimeoutError) as error:
        print(f"\nFALHOU: {error}")
        return 1
    finally:
        with contextlib.suppress(RFClientError):
            radio.stop()
        radio.disconnect()

    print()
    print(report.summary())
    print(f"\nmanifesto: {report.path}")
    problems = verify(report, spectra=not args.raw)
    if problems:
        print("\nproblemas:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\ncampanha completa.")
    return 0


def verify(report: CampaignReport, *, spectra: bool) -> list[str]:
    """Check that every recorded stage produced a usable product.

    Args:
        report: Finished campaign.
        spectra: Whether the products are HDF5 spectra (rows are expected) or
            raw CU8 recordings (samples are expected).

    Returns:
        A list of problems; empty when the campaign looks complete.
    """
    problems: list[str] = []
    for record in report:
        if record.path is None:
            if record.samples <= 0:
                problems.append(f"{record.chain}/{record.stage}: nada foi lido no aquecimento")
            continue
        if not record.path.exists():
            problems.append(f"{record.chain}/{record.stage}: produto ausente {record.path}")
            continue
        if spectra and record.rows < 2:
            problems.append(
                f"{record.chain}/{record.stage}: apenas {record.rows} linha(s) em {record.path}"
            )
        if spectra and record.lost_packets > 0:
            problems.append(
                f"{record.chain}/{record.stage}: {record.lost_packets} pacotes perdidos"
            )
    return problems


def _outcome(result: StageResult) -> None:
    """Print a one-line outcome right after a stage ends.

    Args:
        result: Finished stage.
    """
    rows = "-" if result.path is None else f"{result.rows} linhas"
    print(
        f"  ok: {result.chain}/{result.stage} em {minutes(result.elapsed)}, "
        f"{result.samples} amostras, {result.lost_packets} pacotes perdidos, {rows}"
    )


def _chain_prompt(args: argparse.Namespace) -> Callable[[str, int, int], None]:
    """Build the callback that announces a chain and waits for the operator.

    Args:
        args: Parsed arguments.

    Returns:
        A callable taking ``(chain, index, total)``.
    """

    def announce(chain: str, index: int, total: int) -> None:
        print(f"\n=== cadeia {chain!r} ({index + 1}/{total}) ===")
        if index:
            print("  troque fisicamente a cadeia no receptor (mesmo dongle, mesmo ganho).")
        if not args.yes:
            input("  [Enter] para começar a cadeia...")

    return announce


def _stage_prompt(
    args: argparse.Namespace,
    campaign: CalibrationCampaign,
) -> Callable[[str, CampaignStage, int, int], None]:
    """Build the callback that announces a stage and waits for the operator.

    Args:
        args: Parsed arguments.
        campaign: Campaign in progress, used for the product path.

    Returns:
        A callable taking ``(chain, stage, index, total)``.
    """

    def announce(chain: str, stage: CampaignStage, index: int, total: int) -> None:
        print(f"\n--- {chain}/{stage.name} ({index + 1}/{total}) — {minutes(stage.duration)} ---")
        print(f"  {stage.instruction}")
        if stage.records:
            print(f"  produto: {campaign.product_path(chain, stage)}")
        if not args.yes:
            input("  [Enter] para iniciar a aquisição...")

    return announce


def progress_printer() -> Callable[[StageProgress], None]:
    """Build a progress callback that draws one line per stage.

    Returns:
        A callable accepting :class:`StageProgress`.
    """

    def show(state: StageProgress) -> None:
        filled = int(PROGRESS_WIDTH * state.fraction)
        bar = "#" * filled + "." * (PROGRESS_WIDTH - filled)
        end = "\n" if state.fraction >= 1.0 else ""
        print(
            f"\r  {state.stage:<6} [{bar}] {state.elapsed:6.0f}s / {state.duration:.0f}s",
            end=end,
            flush=True,
        )

    return show


if __name__ == "__main__":
    sys.exit(main())
