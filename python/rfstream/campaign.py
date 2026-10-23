"""Calibration campaign: a scripted hot/cold/sky acquisition sequence.

A *campaign* is the acquisition half of a receiver calibration.  The receiver is
left to stabilise, then it is presented with a hot load, a cold load and the sky,
each for a known time, and every stage is written to its own product.  Because the
two loads have known physical temperatures, that pair yields the gain and the
system temperature of every channel
(:func:`rfstream.analysis.baseline.hot_cold_calibration`), and the sky measurement
is what those numbers are then applied to.

The orchestration is deliberately independent of both the hardware and the DSP:
:class:`CalibrationCampaign` drives an :class:`~rfstream.client.RFClient` and, when
a ``flow`` is given, a :class:`~rfstream.processors.GNURadioProcessor`.  The same
sequence therefore runs against the in-process fake source with a stub flow in
tests and against the RTL-SDR with the real GNU Radio flow in the field.

The client must already be **streaming with a fixed gain**: an AGC would follow the
load change and destroy the relation between the two loads, so the campaign refuses
to run without one.  Stages are executed one after the other by the same client —
swapping the physical chain between polarisations is an operator action between two
runs of :meth:`CalibrationCampaign.run`.

Example:
    >>> from rfstream import RFClient
    >>> from rfstream.campaign import CalibrationCampaign
    >>> radio = RFClient("192.168.10.2")
    >>> radio.configure(center_frequency=1_420_405_751.0 - 500e3, sample_rate=2.4e6,
    ...                 gain=40)
    >>> radio.start()
    >>> campaign = CalibrationCampaign(
    ...     radio,
    ...     output_dir="observations/campaign",
    ...     flow="python/gnuflow/minicorneta.py",
    ...     options={"num_chans": 5, "integration": 1.0},
    ... )
    >>> report = campaign.run(["v", "h"])  # polarisation chains, one after the other
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from .catalog import validate_name
from .client import RFClient, RFClientStateError, RFStatus
from .domain.observations import (
    DEFAULT_BLOCK_SAMPLES,
    ObservationMetadata,
    data_path_for,
    metadata_path_for,
    utc_now,
)
from .infrastructure.storage.hdf5 import (
    FREQUENCY_DATASET,
    FULLBAND_NAME,
    N_SPECTRA_DATASET,
    POWER_DATASET,
    TIMESTAMP_DATASET,
    require_h5py,
)
from .processors import GNURadioProcessor
from .types import GainSetting, Hertz, SampleCount, SampleRate, Seconds

CAMPAIGN_SCHEMA: Final[str] = "rfstream.campaign"
"""Identifier stored in the campaign manifest."""

CAMPAIGN_SCHEMA_VERSION: Final[int] = 1
"""Version of the campaign manifest schema."""

MANIFEST_NAME: Final[str] = "campaign.json"
"""File name of the campaign index, inside the output directory."""

SPECTRA_SUFFIX: Final[str] = ".h5"
"""Product suffix when the stages are processed by a GNU Radio flow."""

WARMUP_STAGE: Final[str] = "warmup"
"""Name of the stage that only stabilises the receiver."""

DEFAULT_WARMUP: Final[Seconds] = 600.0
"""Default warm-up time in seconds (10 min)."""

DEFAULT_LOAD: Final[Seconds] = 600.0
"""Default time on each calibration load in seconds (10 min)."""

DEFAULT_SKY: Final[Seconds] = 1800.0
"""Default time on the sky in seconds (30 min)."""

DEFAULT_PROGRESS_SECONDS: Final[Seconds] = 10.0
"""How often a running stage reports progress."""

DEFAULT_DRAIN_TIMEOUT: Final[Seconds] = 300.0
"""Seconds allowed for a flow to consume everything that was pushed."""

DEFAULT_LINE_OFFSET: Final[Hertz] = 500e3
"""Default distance between the tuner centre and the HI line, in hertz.

The RTL-SDR emits a coherent spur at the tuner centre, so the line is placed to
its right and the spur stays visible as a reference instead of sitting on the
measurement.  See ``docs/HARDWARE.md``.
"""

_LOAD_INSTRUCTION: Final[str] = (
    "present the {load} load at the receiver input, keeping the same gain and tuning"
)

_UNSAFE_IN_NAME: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")
"""Characters that cannot appear in a campaign label or in a file name."""


def default_campaign_name(
    target: str,
    *,
    fake: bool = False,
    moment: datetime | None = None,
) -> str:
    """Return the default campaign label: the UTC date plus the target.

    The label names the campaign directory and prefixes the product titles, so a
    campaign stays identifiable after the fact — even for a file copied out of the
    directory — without opening its manifest.

    Args:
        target: Client target, or any short label for the receiver.
        fake: Whether the campaign rehearses against the in-process fake source,
            in which case the label says so instead of naming a host.
        moment: Instant the campaign is dated with; defaults to now (UTC).

    Returns:
        ``<YYYY_MM_DD>_<target>``, safe to use as a file name.

    Example:
        >>> default_campaign_name("192.168.10.2", moment=datetime(2026, 9, 29))
        '2026_09_29_192.168.10.2'
    """
    instant = (moment or utc_now()).astimezone(timezone.utc)
    host = "fake" if fake else _UNSAFE_IN_NAME.sub("-", str(target)).strip("-")
    return f"{instant:%Y_%m_%d}_{host or 'local'}"


@dataclass(frozen=True, slots=True)
class CampaignStage:
    """One step of a calibration campaign.

    Attributes:
        name: Short identifier; it is part of the product file name.
        duration: Requested duration in seconds.
        instruction: What the operator does before the stage starts.
        records: Whether the stage writes a product.  The warm-up does not: it
            only keeps the receiver powered, tuned and streaming, which is what
            brings it to thermal equilibrium.
    """

    name: str
    duration: Seconds
    instruction: str = ""
    records: bool = True

    def __post_init__(self) -> None:
        """Validate the name and the duration."""
        validate_name(self.name)
        if self.duration <= 0:
            raise ValueError(f"stage {self.name!r} needs a positive duration, got {self.duration}")
        if not self.records and self.name != WARMUP_STAGE:
            raise ValueError(f"only the {WARMUP_STAGE!r} stage may skip its product")

    def as_dict(self) -> dict[str, Any]:
        """Return the stage as a JSON-serialisable mapping."""
        return {
            "name": self.name,
            "duration_seconds": float(self.duration),
            "instruction": self.instruction,
            "records": bool(self.records),
        }


def default_stages(
    *,
    warmup: Seconds = DEFAULT_WARMUP,
    hot: Seconds = DEFAULT_LOAD,
    cold: Seconds = DEFAULT_LOAD,
    sky: Seconds = DEFAULT_SKY,
    instructions: Mapping[str, str] | None = None,
) -> tuple[CampaignStage, ...]:
    """Return the standard calibration sequence.

    Args:
        warmup: Warm-up duration in seconds.
        hot: Time on the hot load in seconds.
        cold: Time on the cold load in seconds.
        sky: Time on the sky in seconds.
        instructions: Optional operator instructions per stage name, replacing
            the English defaults (the CLI supplies them in the operator's
            language).

    Returns:
        ``(warmup, hot, cold, sky)`` in execution order.
    """
    text = dict(instructions or {})
    order = (WARMUP_STAGE, "hot", "cold", "sky")
    default_text = {
        WARMUP_STAGE: (
            "power the receiver on the final tuning and gain and leave it streaming; "
            "do not touch it until the warm-up ends"
        ),
        "hot": _LOAD_INSTRUCTION.format(load="hot"),
        "cold": _LOAD_INSTRUCTION.format(load="cold"),
        "sky": "connect the antenna with the intended pointing and hold it",
    }
    durations = {WARMUP_STAGE: warmup, "hot": hot, "cold": cold, "sky": sky}
    return tuple(
        CampaignStage(
            name=name,
            duration=float(durations[name]),
            instruction=text.get(name, default_text[name]),
            records=name != WARMUP_STAGE,
        )
        for name in order
    )


@dataclass(frozen=True, slots=True)
class StageProgress:
    """Progress of a running stage.

    Attributes:
        chain: Chain label.
        stage: Stage name.
        elapsed: Seconds elapsed since the stage started.
        duration: Requested duration in seconds.
        samples: Complex samples read so far.
    """

    chain: str
    stage: str
    elapsed: Seconds
    duration: Seconds
    samples: SampleCount

    @property
    def fraction(self) -> float:
        """Elapsed fraction of the requested duration, clamped to ``[0, 1]``."""
        if self.duration <= 0:
            return 1.0
        return min(1.0, max(0.0, self.elapsed / self.duration))


@dataclass(frozen=True, slots=True)
class ChannelProduct:
    """One spectrum found inside an HDF5 stage product.

    Attributes:
        name: Group name inside the file, for example ``fullband`` or
            ``channels/ch0``.
        rows: Number of integrated rows.
        f0: Lowest frequency of the channel in hertz.
        f1: Highest frequency of the channel in hertz.
        start: UTC timestamp of the first row, ``None`` when there is none.
        stop: UTC timestamp of the last row, ``None`` when there is none.
        spectra: Number of FFT frames integrated into all rows.
    """

    name: str
    rows: int
    f0: Hertz
    f1: Hertz
    start: datetime | None = None
    stop: datetime | None = None
    spectra: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return the product as a JSON-serialisable mapping."""
        return {
            "name": self.name,
            "rows": int(self.rows),
            "f0": float(self.f0),
            "f1": float(self.f1),
            "start": None if self.start is None else _iso(self.start),
            "stop": None if self.stop is None else _iso(self.stop),
            "spectra": int(self.spectra),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ChannelProduct:
        """Rebuild a product from its manifest mapping."""
        return cls(
            name=str(raw["name"]),
            rows=int(raw["rows"]),
            f0=float(raw["f0"]),
            f1=float(raw["f1"]),
            start=_parse_iso(raw.get("start")),
            stop=_parse_iso(raw.get("stop")),
            spectra=int(raw.get("spectra", 0)),
        )


def inspect_product(path: str | Path) -> dict[str, ChannelProduct]:
    """Describe every spectrum stored in an HDF5 product.

    Args:
        path: HDF5 file written by a flow.

    Returns:
        Channel name to :class:`ChannelProduct`, empty when the file holds no
        spectrum.

    Raises:
        ImportError: If h5py is not installed.
        FileNotFoundError: If the file does not exist.
    """
    h5py = require_h5py()
    target = Path(path)
    found: dict[str, ChannelProduct] = {}

    def visit(name: str, node: Any) -> None:
        """Collect the ``power`` dataset of every group in the file."""
        if not isinstance(node, h5py.Dataset) or name.rsplit("/", 1)[-1] != POWER_DATASET:
            return
        label = node.parent.name.lstrip("/")
        found[label] = _channel_product(label, node.parent)

    with h5py.File(target, "r") as handle:
        handle.visititems(visit)
    return found


def _channel_product(name: str, group: Any) -> ChannelProduct:
    """Build the description of one spectrum group."""
    rows = int(group[POWER_DATASET].shape[0])
    center = group.attrs.get("center_frequency")
    rate = group.attrs.get("sample_rate")
    if center is not None and rate is not None:
        f0 = float(center) - float(rate) / 2.0
        f1 = float(center) + float(rate) / 2.0
    elif FREQUENCY_DATASET in group and rows >= 0:
        axis = group[FREQUENCY_DATASET]
        f0, f1 = float(axis[0]), float(axis[-1])
    else:
        f0 = f1 = 0.0
    start = stop = None
    if rows and TIMESTAMP_DATASET in group:
        stamps = group[TIMESTAMP_DATASET]
        start = datetime.fromtimestamp(float(stamps[0]), tz=timezone.utc)
        stop = datetime.fromtimestamp(float(stamps[rows - 1]), tz=timezone.utc)
    spectra = int(group[N_SPECTRA_DATASET][...].sum()) if N_SPECTRA_DATASET in group else 0
    return ChannelProduct(
        name=name, rows=rows, f0=f0, f1=f1, start=start, stop=stop, spectra=spectra
    )


@dataclass(frozen=True, slots=True)
class StageResult:
    """What one executed stage produced.

    Attributes:
        chain: Chain label the stage belongs to.
        stage: Stage name.
        title: Identifier stored in the product and in the manifest.
        path: Product path; ``None`` for a stage that records nothing.
        start: UTC timestamp at which acquisition started.
        stop: UTC timestamp at which acquisition stopped.
        requested: Requested duration in seconds.
        elapsed: Actual duration in seconds.
        samples: Complex samples acquired.
        lost_packets: Datagrams detected missing during the stage.
        target: Client target the data came from.
        center_frequency: Tuner centre frequency in hertz.
        sample_rate: Complex sample rate in samples per second.
        gain: Gain used for the stage; never ``"auto"`` in a campaign.
        channels: Spectra found in the product, when it is HDF5.
        notes: Extra annotations (load temperatures, pointing, resumed, ...).
    """

    chain: str
    stage: str
    title: str
    path: Path | None
    start: datetime
    stop: datetime
    requested: Seconds
    elapsed: Seconds
    samples: SampleCount
    lost_packets: int
    target: str
    center_frequency: Hertz
    sample_rate: SampleRate
    gain: GainSetting | None = None
    channels: Mapping[str, ChannelProduct] = field(default_factory=dict)
    notes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        """Rows of the full-band spectrum, or zero when there is no spectrum."""
        product = self.channels.get(FULLBAND_NAME)
        return 0 if product is None else product.rows

    def as_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-serialisable mapping."""
        return {
            "chain": self.chain,
            "stage": self.stage,
            "title": self.title,
            "product": None if self.path is None else str(self.path),
            "start": _iso(self.start),
            "stop": _iso(self.stop),
            "requested_seconds": float(self.requested),
            "elapsed_seconds": float(self.elapsed),
            "samples": int(self.samples),
            "lost_packets": int(self.lost_packets),
            "target": self.target,
            "center_frequency": float(self.center_frequency),
            "sample_rate": float(self.sample_rate),
            "gain": self.gain,
            "channels": {name: product.as_dict() for name, product in self.channels.items()},
            "notes": dict(self.notes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StageResult:
        """Rebuild a result from its manifest mapping."""
        return cls(
            chain=str(raw["chain"]),
            stage=str(raw["stage"]),
            title=str(raw["title"]),
            path=None if raw.get("product") is None else Path(str(raw["product"])),
            start=_parse_iso(raw["start"]) or utc_now(),
            stop=_parse_iso(raw["stop"]) or utc_now(),
            requested=float(raw["requested_seconds"]),
            elapsed=float(raw["elapsed_seconds"]),
            samples=int(raw["samples"]),
            lost_packets=int(raw["lost_packets"]),
            target=str(raw.get("target", "")),
            center_frequency=float(raw.get("center_frequency", 0.0)),
            sample_rate=float(raw.get("sample_rate", 0.0)),
            gain=raw.get("gain"),
            channels={
                name: ChannelProduct.from_dict(value)
                for name, value in (raw.get("channels") or {}).items()
            },
            notes=dict(raw.get("notes") or {}),
        )


@dataclass(slots=True)
class CampaignReport:
    """The campaign index: the plan, and every stage that was executed.

    The manifest is rewritten atomically after every stage, so an interrupted
    campaign still says exactly how far it got and what is already on disk.

    Attributes:
        output_dir: Directory holding the products and the manifest.
        target: Client target the campaign ran against.
        created: UTC timestamp of the first save.
        plan: Requested steps, as mappings (see :meth:`plan_entry`).
        records: Executed stages, one per ``(chain, stage)``.
    """

    output_dir: Path
    target: str = ""
    campaign: str = ""
    created: datetime | None = None
    plan: list[Mapping[str, Any]] = field(default_factory=list)
    records: list[StageResult] = field(default_factory=list)

    @property
    def path(self) -> Path:
        """Path of the manifest file."""
        return self.output_dir / MANIFEST_NAME

    def __len__(self) -> int:
        """Number of executed stages."""
        return len(self.records)

    def __iter__(self) -> Iterator[StageResult]:
        """Iterate over the executed stages, in execution order."""
        return iter(self.records)

    def chains(self) -> list[str]:
        """Return the chain labels, in first-seen order."""
        seen: list[str] = []
        for record in self.records:
            if record.chain not in seen:
                seen.append(record.chain)
        return seen

    def find(self, chain: str, stage: str) -> StageResult | None:
        """Return the record of one stage, or ``None`` when it was not executed."""
        for record in self.records:
            if record.chain == chain and record.stage == stage:
                return record
        return None

    def record(self, result: StageResult) -> None:
        """Add or replace the record of one stage."""
        replaced = [index for index, item in enumerate(self.records) if _key(item) == _key(result)]
        for index in reversed(replaced):
            del self.records[index]
        self.records.append(result)

    def as_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON-serialisable mapping."""
        return {
            "schema": CAMPAIGN_SCHEMA,
            "schema_version": CAMPAIGN_SCHEMA_VERSION,
            "created": _iso(self.created or utc_now()),
            "updated": _iso(utc_now()),
            "campaign": self.campaign,
            "target": self.target,
            "plan": [dict(entry) for entry in self.plan],
            "stages": [record.as_dict() for record in self.records],
        }

    def save(self) -> Path:
        """Rewrite the manifest atomically and return its path."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.created = self.created or utc_now()
        temporary = self.path.parent / (self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)
        return self.path

    @classmethod
    def load(cls, output_dir: str | Path) -> CampaignReport:
        """Load the manifest of a directory, or start an empty one.

        Args:
            output_dir: Directory holding the products.

        Returns:
            The existing report, or an empty report rooted at ``output_dir``.

        Raises:
            ValueError: If the manifest exists but describes another schema.
        """
        root = Path(output_dir)
        manifest = root / MANIFEST_NAME
        if not manifest.exists():
            return cls(output_dir=root)
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        if raw.get("schema") != CAMPAIGN_SCHEMA:
            raise ValueError(f"{manifest} is not an rfstream campaign manifest")
        if int(raw.get("schema_version", 0)) != CAMPAIGN_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported campaign schema version {raw.get('schema_version')} "
                f"(expected {CAMPAIGN_SCHEMA_VERSION})"
            )
        return cls(
            output_dir=root,
            target=str(raw.get("target", "")),
            campaign=str(raw.get("campaign", "")),
            created=_parse_iso(raw.get("created")),
            plan=[dict(entry) for entry in (raw.get("plan") or [])],
            records=[StageResult.from_dict(item) for item in (raw.get("stages") or [])],
        )

    def summary(self) -> str:
        """Return an aligned table of the executed stages."""
        header = (
            f"{'chain':<7} {'stage':<7} {'asked':>7} {'took':>7} {'samples':>10} "
            f"{'lost':>7} {'rows':>7} {'start (UTC)':>14}  product"
        )
        lines = [header, "-" * len(header)]
        for record in self.records:
            product = "-" if record.path is None else record.path.name
            started = record.start.astimezone().strftime("%d/%m %H:%M:%S")
            lines.append(
                f"{record.chain:<7} {record.stage:<7} {_minutes(record.requested):>7} "
                f"{_minutes(record.elapsed):>7} {record.samples:>10} "
                f"{record.lost_packets:>7} {record.rows:>7} {started:>14}  {product}"
            )
        return "\n".join(lines)


@dataclass(slots=True)
class CalibrationCampaign:
    """Run a hot/cold/sky sequence over one or more antenna chains.

    The campaign owns no hardware and no device state: the client must be
    configured and streaming when :meth:`run` is called, and swapping the physical
    chain between polarisations is an operator action between calls.

    Args:
        client: Configured, streaming client.  It may be left out to build a plan
            (``--dry-run``), in which case only the planning methods are usable.
        output_dir: Directory for the products and the manifest.
        flow: Flow module used for every recording stage, for example
            ``"python/gnuflow/minicorneta.py"``.  When ``None`` the stages are
            recorded as raw ``*.cu8`` plus sidecar instead.
        options: Extra options forwarded to the flow's ``build_flow``; the
            geometry (``samp_rate``, ``center_frequency``) is always taken from
            the live stream and cannot be overridden.
        stages: Sequence of stages to execute; defaults to
            :func:`default_stages`.
        block_samples: Samples requested per read.
        progress_seconds: Minimum interval between progress callbacks.
        drain_timeout: Seconds allowed for the flow to drain at the end of a stage.
        overwrite: Replace existing products.
        skip_existing: Keep existing products and their manifest records instead
            of measuring them again.
        campaign: Optional label prefixed to every product title.
        metadata: Operator annotations stored with the raw products and in the
            manifest (load temperatures, pointing, weather, ...).
        on_progress: Optional callback invoked while a stage runs.

    Raises:
        ValueError: If ``overwrite`` and ``skip_existing`` are both set, or two
            stages share a name.
    """

    client: RFClient | None = None
    output_dir: Path = Path(".")
    flow: str | Path | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    stages: Sequence[CampaignStage] = field(default_factory=default_stages)
    block_samples: SampleCount = DEFAULT_BLOCK_SAMPLES
    progress_seconds: Seconds = DEFAULT_PROGRESS_SECONDS
    drain_timeout: Seconds = DEFAULT_DRAIN_TIMEOUT
    overwrite: bool = False
    skip_existing: bool = False
    campaign: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    on_progress: Callable[[StageProgress], None] | None = None

    def __post_init__(self) -> None:
        """Validate the configuration and normalise the paths."""
        self.output_dir = Path(self.output_dir)
        if self.overwrite and self.skip_existing:
            raise ValueError("overwrite and skip_existing are mutually exclusive")
        seen: set[str] = set()
        for stage in self.stages:
            if stage.name in seen:
                raise ValueError(f"duplicate stage name {stage.name!r} in the campaign")
            seen.add(stage.name)
        if WARMUP_STAGE in seen and not any(stage.records for stage in self.stages):
            raise ValueError("a campaign with only the warm-up stage records nothing")
        if self.campaign is not None:
            validate_name(self.campaign)

    @property
    def radio(self) -> RFClient:
        """Return the client, refusing to acquire without one.

        Returns:
            The client given at construction.

        Raises:
            RFClientStateError: If the campaign was built as a plan only.
        """
        if self.client is None:
            raise RFClientStateError(
                "this campaign has no client: pass client= to acquire, or use it as a plan"
            )
        return self.client

    @property
    def records_spectra(self) -> bool:
        """Whether the recording stages write HDF5 spectra instead of raw CU8."""
        return self.flow is not None

    def title_for(self, chain: str, stage: CampaignStage) -> str:
        """Return the product title and observation id of one stage."""
        parts = [part for part in (self.campaign, chain, stage.name) if part]
        return validate_name("-".join(parts))

    def product_path(self, chain: str, stage: CampaignStage) -> Path:
        """Return the path a stage product is written to."""
        stem = f"{validate_name(chain)}_{validate_name(stage.name)}"
        if self.records_spectra:
            return self.output_dir / (stem + SPECTRA_SUFFIX)
        return data_path_for(self.output_dir / stem)

    def plan_entry(self, chain: str, stage: CampaignStage) -> dict[str, Any]:
        """Return one requested step as a mapping for the manifest."""
        return {
            "chain": validate_name(chain),
            "stage": stage.name,
            "title": self.title_for(chain, stage),
            "product": None if not stage.records else str(self.product_path(chain, stage)),
            "requested_seconds": float(stage.duration),
            "instruction": stage.instruction,
            "records": bool(stage.records),
        }

    def plan(self, chains: Sequence[str]) -> list[dict[str, Any]]:
        """Return the full requested plan, in execution order."""
        return [self.plan_entry(chain, stage) for chain in chains for stage in self.stages]

    def preflight(self, chains: Sequence[str]) -> list[tuple[str, CampaignStage]]:
        """Check that the campaign can run and return the steps, in order.

        Args:
            chains: Chain labels, in the order they will be measured.

        Returns:
            ``(chain, stage)`` pairs, in execution order.

        Raises:
            ValueError: If a chain label is invalid, the gain is not fixed, or a
                product exists and neither ``overwrite`` nor ``skip_existing``
                was requested.
            RFClientStateError: If the client is not streaming.
        """
        labels = [validate_name(chain) for chain in chains]
        if not labels:
            raise ValueError("a campaign needs at least one chain label")
        self._ready()
        steps = [(chain, stage) for chain in labels for stage in self.stages]
        for chain, stage in steps:
            if not stage.records or self.overwrite or self.skip_existing:
                continue
            target = self.product_path(chain, stage)
            if target.exists():
                raise ValueError(
                    f"{target} already exists; pass overwrite=True to replace it or "
                    "skip_existing=True to keep it"
                )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return steps

    def run(
        self,
        chains: Sequence[str],
        *,
        before_chain: Callable[[str, int, int], None] | None = None,
        before_stage: Callable[[str, CampaignStage, int, int], None] | None = None,
        after_stage: Callable[[StageResult], None] | None = None,
        manifest: bool = True,
    ) -> CampaignReport:
        """Execute the whole campaign, chain after chain.

        Args:
            chains: Chain labels, in the order they will be measured.  The
                operator swaps the physical chain between them.
            before_chain: Called as ``(chain, index, total)`` before a chain
                starts, typically to ask the operator to swap it.
            before_stage: Called as ``(chain, stage, index, total)`` before every
                stage, typically to announce the instruction and wait.
            after_stage: Called with the finished :class:`StageResult` of every
                stage, typically to print its outcome while the campaign runs.
            manifest: Write the manifest after every stage.

        Returns:
            The campaign report, also written to ``<output_dir>/campaign.json``.
        """
        labels = [validate_name(chain) for chain in chains]
        self.preflight(labels)
        report = (
            CampaignReport.load(self.output_dir) if manifest else CampaignReport(self.output_dir)
        )
        report.target = self.radio.target
        report.campaign = self.campaign or report.campaign
        report.plan = _merge_plan(report.plan, self.plan(labels))

        total_stages = len(self.stages)
        for index, chain in enumerate(labels):
            if before_chain is not None:
                before_chain(chain, index, len(labels))
            self._ready()
            for position, stage in enumerate(self.stages):
                if before_stage is not None:
                    before_stage(chain, stage, position, total_stages)
                result = self._execute_or_resume(chain, stage, report)
                report.record(result)
                if after_stage is not None:
                    after_stage(result)
                if manifest:
                    report.save()
        return report

    def execute(self, chain: str, stage: CampaignStage) -> StageResult:
        """Acquire one stage, without announcing or resuming anything.

        The warm-up reads and discards; a recording stage writes its product and
        is described from what is actually on disk.

        Args:
            chain: Chain label.
            stage: Stage to acquire.

        Returns:
            The stage result.

        Raises:
            RFClientStateError: If the client is not streaming.
            ValueError: If the gain is not fixed or a product already exists.
            OSError: If the product cannot be written.
        """
        label = validate_name(chain)
        status = self._ready()
        started = utc_now()
        lost_before = status.lost_packets
        watchdog = self._watchdog(label, stage)

        channels: Mapping[str, ChannelProduct] = {}
        if not stage.records:
            samples = self._warm_up(stage, status, watchdog)
            target_path: Path | None = None
        else:
            target_path = self.product_path(label, stage)
            samples, channels = self._record(label, stage, status, target_path, watchdog)
        lost = self.radio.status().lost_packets - lost_before
        stopped = utc_now()
        return StageResult(
            chain=label,
            stage=stage.name,
            title=self.title_for(label, stage),
            path=target_path,
            start=started,
            stop=stopped,
            requested=float(stage.duration),
            elapsed=(stopped - started).total_seconds(),
            samples=int(samples),
            lost_packets=int(lost),
            target=self.radio.target,
            center_frequency=status.center_frequency,
            sample_rate=status.sample_rate,
            gain=status.gain,
            channels=channels,
            notes=dict(self.metadata),
        )

    def _execute_or_resume(
        self,
        chain: str,
        stage: CampaignStage,
        report: CampaignReport,
    ) -> StageResult:
        """Run a stage, or reuse what an earlier run of the campaign produced.

        With ``skip_existing`` a stage that already has a manifest record keeps it
        as it is, product and all — so the warm-up of a chain that was measured
        before is not repeated either (the receiver is still at temperature) — and
        a recording stage whose product is on disk without a record is described
        from the file instead of measured again.
        """
        if not self.skip_existing:
            return self.execute(chain, stage)
        known = report.find(chain, stage.name)
        if known is not None:
            return known
        if not stage.records:
            return self.execute(chain, stage)
        target = self.product_path(chain, stage)
        if not target.exists():
            return self.execute(chain, stage)
        return self._resume_result(chain, stage, target)

    def _resume_result(self, chain: str, stage: CampaignStage, target: Path) -> StageResult:
        """Describe a product that was left behind by an earlier campaign."""
        status = self.radio.status()
        notes = {**dict(self.metadata), "resumed": True}
        channels: Mapping[str, ChannelProduct] = {}
        samples = 0
        lost = 0
        start = stop = utc_now()
        gain = status.gain
        if self.records_spectra:
            channels = inspect_product(target)
            window = _product_window(channels)
            if window is not None:
                start, stop = window
        else:
            metadata = ObservationMetadata.from_path(metadata_path_for(target))
            samples = int(metadata.sample_count)
            lost = int(metadata.packet_loss)
            gain = metadata.gain
            start = metadata.start
            stop = metadata.stop or metadata.start
        return StageResult(
            chain=chain,
            stage=stage.name,
            title=self.title_for(chain, stage),
            path=target,
            start=start,
            stop=stop,
            requested=float(stage.duration),
            elapsed=(stop - start).total_seconds(),
            samples=samples,
            lost_packets=lost,
            target=self.radio.target,
            center_frequency=status.center_frequency,
            sample_rate=status.sample_rate,
            gain=gain,
            channels=channels,
            notes=notes,
        )

    def _warm_up(
        self,
        stage: CampaignStage,
        status: RFStatus,
        watchdog: _Watchdog,
    ) -> SampleCount:
        """Read and discard for the whole stage, to stabilise the receiver."""
        target = max(1, round(stage.duration * status.sample_rate))
        received = 0
        while received < target:
            request = int(min(self.block_samples, target - received))
            block = self.radio.read(request)
            received += block.nsamples
            watchdog.tick(received, fraction=received / target)
        return received

    def _record(
        self,
        chain: str,
        stage: CampaignStage,
        status: RFStatus,
        target: Path,
        watchdog: _Watchdog,
    ) -> tuple[SampleCount, Mapping[str, ChannelProduct]]:
        """Acquire one recording stage and describe its product."""
        title = self.title_for(chain, stage)
        if self.flow is None:
            observation = self.radio.observe(
                duration=stage.duration,
                output=target,
                name=title,
                block_samples=self.block_samples,
                metadata={
                    **dict(self.metadata),
                    "chain": chain,
                    "campaign_stage": stage.name,
                },
                overwrite=self.overwrite,
                progress=watchdog.observation_tick,
            )
            return int(observation.metadata.sample_count), {}
        processor = GNURadioProcessor(
            flow=self.flow,
            output=target,
            options=self.flow_options(status),
            drain_timeout=self.drain_timeout,
            load_data=False,
        )
        result = self.radio.observe(
            duration=stage.duration,
            name=title,
            block_samples=self.block_samples,
            processor=processor,
            progress=watchdog.block_tick,
        )
        return int(result.samples), inspect_product(target)

    def flow_options(self, status: RFStatus) -> dict[str, Any]:
        """Return the flow options for a stage, geometry taken from the stream."""
        options = dict(self.options)
        options.setdefault("source", "feeder")
        options["samp_rate"] = status.sample_rate
        options["center_frequency"] = status.center_frequency
        options["overwrite"] = self.overwrite
        return options

    def _watchdog(self, chain: str, stage: CampaignStage) -> _Watchdog:
        """Build the progress reporter of one stage."""
        return _Watchdog(
            chain=chain,
            stage=stage.name,
            duration=stage.duration,
            interval=self.progress_seconds,
            samples_per_second=self.radio.status().sample_rate,
            callback=self.on_progress,
        )

    def _ready(self) -> RFStatus:
        """Return the status of a streaming client with a fixed gain.

        Returns:
            The current client status.

        Raises:
            RFClientStateError: If the client is not streaming.
            ValueError: If the gain is unknown or ``"auto"``.
        """
        status = self.radio.status()
        if not status.streaming:
            raise RFClientStateError(
                "a campaign needs a streaming client: configure() and start() it first"
            )
        gain = status.gain
        if gain is None or (isinstance(gain, str) and gain == "auto"):
            raise ValueError(
                "a calibration campaign needs a fixed gain: an AGC would track the load "
                f"change and destroy the relation between the two loads (reported {gain!r})"
            )
        return status


@dataclass(slots=True)
class _Watchdog:
    """Throttled progress reporting shared by all stage kinds.

    Attributes:
        chain: Chain label.
        stage: Stage name.
        duration: Requested duration in seconds.
        interval: Minimum seconds between callbacks.
        samples_per_second: Sample rate used to estimate elapsed time from a
            block counter.
        callback: Receiver of :class:`StageProgress`, or ``None``.
    """

    chain: str
    stage: str
    duration: Seconds
    interval: Seconds
    samples_per_second: SampleRate
    callback: Callable[[StageProgress], None] | None = None
    _samples: SampleCount = 0
    _started: float = field(default_factory=time.monotonic)
    _last: float = field(default_factory=lambda: 0.0)

    def tick(self, samples: SampleCount, *, fraction: float, elapsed: float | None = None) -> None:
        """Report progress when the interval has elapsed."""
        self._samples = int(samples)
        if self.callback is None:
            return
        now = time.monotonic()
        if now - self._last < self.interval and fraction < 1.0:
            return
        self._last = now
        measured = now - self._started if elapsed is None else elapsed
        self.callback(
            StageProgress(
                chain=self.chain,
                stage=self.stage,
                elapsed=float(measured),
                duration=self.duration,
                samples=self._samples,
            )
        )

    def observation_tick(self, progress: Any) -> None:
        """Adapter for ``observe(progress=...)`` on the raw recorder path."""
        elapsed = float(getattr(progress, "elapsed", 0.0))
        samples = int(getattr(progress, "samples", 0))
        fraction = samples / max(1, round(self.duration * self.samples_per_second))
        self.tick(samples, fraction=fraction, elapsed=elapsed)

    def block_tick(self, block: Any) -> None:
        """Adapter for ``observe(progress=...)`` on the processor path."""
        self._samples += int(getattr(block, "nsamples", 0))
        fraction = self._samples / max(1, round(self.duration * self.samples_per_second))
        self.tick(self._samples, fraction=fraction)


def _key(result: StageResult) -> tuple[str, str]:
    """Return the identity of a stage result in the manifest."""
    return (result.chain, result.stage)


def _merge_plan(
    existing: Sequence[Mapping[str, Any]],
    fresh: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Merge a new plan into the one already recorded in the manifest.

    A campaign is normally run one chain at a time (the chain is a physical
    swap), so the second invocation must keep the plan of the first.

    Args:
        existing: Plan already stored in the manifest.
        fresh: Plan of this invocation.

    Returns:
        The union, in first-seen order, with ``(chain, stage)`` replaced.
    """
    merged: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(entry["chain"]), str(entry["stage"])): entry for entry in existing
    }
    for entry in fresh:
        merged[(str(entry["chain"]), str(entry["stage"]))] = entry
    return list(merged.values())


def _product_window(channels: Mapping[str, ChannelProduct]) -> tuple[datetime, datetime] | None:
    """Return the first and last timestamp across all products."""
    starts = [item.start for item in channels.values() if item.start is not None]
    stops = [item.stop for item in channels.values() if item.stop is not None]
    if not starts or not stops:
        return None
    return min(starts), max(stops)


def _iso(moment: datetime) -> str:
    """Render a datetime as ISO 8601 in UTC."""
    return moment.astimezone(timezone.utc).isoformat()


def _parse_iso(raw: object) -> datetime | None:
    """Parse an ISO 8601 timestamp from the manifest."""
    if not isinstance(raw, str) or not raw:
        return None
    return datetime.fromisoformat(raw)


def _minutes(seconds: Seconds) -> str:
    """Render a duration as ``M:SS`` for the summary table."""
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"
