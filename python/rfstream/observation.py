"""Reproducible observations: metadata plus streaming raw recording.

Raw data stays raw.  An observation is either a pair of files (``*.cu8`` plus a
``*.json`` sidecar) or a block of samples held in memory, and it always carries
the acquisition metadata required to interpret it later.

Design notes:
    * Recording is streaming: memory use is independent of the observation
      length.
    * The JSON sidecar is rewritten atomically during recording and finalised on
      close, so a crashed process still leaves a usable description.
    * No DSP, decimation or calibration is applied to recorded samples.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from ._version import __version__
from .core import CU8, CU8_SAMPLE_BYTES, StreamBlock
from .logs import get_logger
from .types import (
    ByteCount,
    Fraction,
    GainSetting,
    Hertz,
    ProtocolVersion,
    SampleCount,
    SampleRate,
    Seconds,
)

logger = get_logger(__name__)

OBSERVATION_SCHEMA: Final[str] = "rfstream.observation"
"""Identifier stored in every observation sidecar."""

OBSERVATION_SCHEMA_VERSION: Final[int] = 1
"""Version of the observation sidecar schema."""

DATA_SUFFIX: Final[str] = ".cu8"
"""File suffix used for raw CU8 payloads."""

METADATA_SUFFIX: Final[str] = ".json"
"""File suffix used for observation sidecars."""

DEFAULT_BLOCK_SAMPLES: Final[SampleCount] = 262_144
"""Default number of complex samples read per iteration."""

_METADATA_FLUSH_SAMPLES: Final[SampleCount] = 16_777_216
"""Rewrite the sidecar after roughly this many samples (16 MiB of payload)."""


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(tz=timezone.utc)


def _isoformat(moment: datetime | None) -> str | None:
    """Render a datetime as an ISO 8601 string, normalising to UTC."""
    return None if moment is None else moment.astimezone(timezone.utc).isoformat()


def _parse_datetime(raw: object) -> datetime | None:
    """Parse an ISO 8601 timestamp produced by :func:`_isoformat`."""
    if not isinstance(raw, str) or not raw:
        return None
    return datetime.fromisoformat(raw)


@dataclass(frozen=True, slots=True)
class ObservationMetadata:
    """Everything needed to interpret a recorded observation.

    Attributes:
        source: Human readable origin of the data (``fake``, ``udp``, ``file``).
        sample_format: On-the-wire sample format, always ``CU8`` for now.
        start: UTC timestamp of the first recorded sample.
        stop: UTC timestamp of the end of recording, ``None`` while running.
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        gain: Tuner gain in dB, ``"auto"``, or ``None`` when unknown.
        sample_count: Number of complex samples recorded.
        packet_loss: Total number of packets detected missing.
        blocks: Number of blocks written.
        data_file: Sidecar-relative name of the raw payload file.
        data_bytes: Size of the raw payload in bytes.
        protocol_version: Wire protocol version reported by the device.
        software_version: Version of the recording software.
        extra: Additional, source-specific annotations.
    """

    source: str
    sample_rate: SampleRate
    center_frequency: Hertz
    start: datetime
    stop: datetime | None = None
    sample_format: str = CU8
    gain: GainSetting | None = None
    sample_count: SampleCount = 0
    packet_loss: int = 0
    blocks: int = 0
    data_file: str | None = None
    data_bytes: ByteCount = 0
    protocol_version: ProtocolVersion | None = None
    software_version: str = __version__
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> Seconds:
        """Recorded duration in seconds."""
        return self.sample_count / self.sample_rate

    @property
    def name(self) -> str | None:
        """Name the observation is known by, when it has one.

        The name is the ``observation_id`` stored in ``extra``; it is what an
        :class:`~rfstream.catalog.ObservationCatalog` keys the recording under.
        """
        value = self.extra.get("observation_id") or self.extra.get("name")
        return None if value is None else str(value)

    @property
    def running(self) -> bool:
        """Whether the observation is still being recorded."""
        return self.stop is None

    def as_dict(self) -> dict[str, Any]:
        """Serialise the metadata to a JSON-compatible mapping."""
        return {
            "schema": OBSERVATION_SCHEMA,
            "schema_version": OBSERVATION_SCHEMA_VERSION,
            "software_version": self.software_version,
            "protocol_version": self.protocol_version,
            "source": self.source,
            "format": self.sample_format,
            "start": _isoformat(self.start),
            "stop": _isoformat(self.stop),
            "sample_rate": self.sample_rate,
            "center_frequency": self.center_frequency,
            "gain": self.gain,
            "sample_count": self.sample_count,
            "packet_loss": self.packet_loss,
            "blocks": self.blocks,
            "data": {"file": self.data_file, "bytes": self.data_bytes},
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ObservationMetadata:
        """Rebuild metadata from a sidecar mapping.

        Args:
            raw: Mapping loaded from an observation ``*.json`` file.

        Returns:
            The parsed metadata.

        Raises:
            ValueError: If the mapping is not a supported observation sidecar.
        """
        if raw.get("schema") != OBSERVATION_SCHEMA:
            raise ValueError(f"not an rfstream observation: schema={raw.get('schema')!r}")
        version = int(raw.get("schema_version", 0))
        if version != OBSERVATION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported observation schema version {version} "
                f"(expected {OBSERVATION_SCHEMA_VERSION})"
            )
        start = _parse_datetime(raw.get("start"))
        if start is None:
            raise ValueError("observation sidecar is missing a valid 'start' timestamp")
        data = raw.get("data") or {}
        return cls(
            source=str(raw.get("source", "unknown")),
            sample_rate=float(raw["sample_rate"]),
            center_frequency=float(raw["center_frequency"]),
            start=start,
            stop=_parse_datetime(raw.get("stop")),
            sample_format=str(raw.get("format", CU8)),
            gain=raw.get("gain"),
            sample_count=int(raw.get("sample_count", 0)),
            packet_loss=int(raw.get("packet_loss", 0)),
            blocks=int(raw.get("blocks", 0)),
            data_file=data.get("file"),
            data_bytes=int(data.get("bytes", 0)),
            protocol_version=raw.get("protocol_version"),
            software_version=str(raw.get("software_version", "unknown")),
            extra=dict(raw.get("extra") or {}),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> ObservationMetadata:
        """Read metadata from a sidecar file.

        Args:
            path: Path to a ``*.json`` sidecar (or to the ``*.cu8`` payload).

        Returns:
            The parsed metadata.
        """
        meta_path = metadata_path_for(path)
        with meta_path.open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def data_path_for(path: str | Path) -> Path:
    """Return the raw payload path for a user supplied observation path."""
    resolved = Path(path)
    if resolved.suffix == METADATA_SUFFIX:
        return resolved.with_suffix(DATA_SUFFIX)
    if resolved.suffix != DATA_SUFFIX:
        return resolved.with_suffix(DATA_SUFFIX)
    return resolved


def metadata_path_for(path: str | Path) -> Path:
    """Return the sidecar path for a user supplied observation path."""
    resolved = Path(path)
    if resolved.suffix == METADATA_SUFFIX:
        return resolved
    return resolved.with_suffix(METADATA_SUFFIX)


@dataclass(frozen=True, slots=True)
class ObservationProgress:
    """Progress report emitted while an observation is being recorded.

    Attributes:
        samples: Complex samples acquired so far.
        target_samples: Requested sample count, or ``None`` for open ended runs.
        elapsed: Wall-clock seconds elapsed since recording started.
        fraction: Completed fraction in ``[0, 1]``, or ``None`` when open ended.
    """

    samples: SampleCount
    target_samples: SampleCount | None
    elapsed: Seconds
    fraction: Fraction | None


@dataclass(slots=True)
class Observation:
    """A recorded acquisition, in memory or on disk.

    Attributes:
        metadata: Description of the acquisition.
        path: Raw payload path for disk observations, ``None`` for RAM ones.
        samples: In-memory samples of shape ``(N, 2)``, ``None`` for disk ones.
    """

    metadata: ObservationMetadata
    path: Path | None = None
    samples: NDArray[np.uint8] | None = None
    _cursor: SampleCount = 0
    _handle: Any = None

    @classmethod
    def from_memory(
        cls,
        metadata: ObservationMetadata,
        samples: NDArray[np.uint8],
    ) -> Observation:
        """Create an in-memory observation.

        Args:
            metadata: Description of the acquisition.
            samples: Array of shape ``(N, 2)`` and dtype ``uint8``.

        Returns:
            The in-memory observation.
        """
        return cls(metadata=metadata, path=None, samples=samples, _cursor=0)

    @classmethod
    def from_path(cls, path: str | Path, *, strict: bool = True) -> Observation:
        """Open a disk observation, loading its sidecar metadata.

        Args:
            path: Path to the sidecar, to the payload, or to either one without
                suffix.
            strict: When true, verify that the payload size matches the
                recorded sample count.

        Returns:
            The disk-backed observation.

        Raises:
            FileNotFoundError: If the payload or sidecar is missing.
            ValueError: If ``strict`` and the payload size does not match.
        """
        data_path = data_path_for(path)
        if not data_path.exists():
            raise FileNotFoundError(f"observation payload not found: {data_path}")
        metadata = ObservationMetadata.from_path(path)
        if strict:
            expected = metadata.sample_count * CU8_SAMPLE_BYTES
            actual = data_path.stat().st_size
            if metadata.sample_count and actual != expected:
                raise ValueError(
                    f"payload size mismatch for {data_path}: {actual} bytes on disk, "
                    f"{expected} bytes recorded"
                )
        return cls(metadata=metadata, path=data_path, samples=None, _cursor=0)

    @property
    def source(self) -> str:
        """Origin of the recorded data."""
        return self.metadata.source

    @property
    def name(self) -> str | None:
        """Name of the observation, when it was given one."""
        return self.metadata.name

    @property
    def sample_rate(self) -> SampleRate:
        """Complex sample rate in samples per second."""
        return self.metadata.sample_rate

    @property
    def center_frequency(self) -> Hertz:
        """Tuner centre frequency in hertz."""
        return self.metadata.center_frequency

    @property
    def gain(self) -> GainSetting | None:
        """Gain used for the acquisition, when known."""
        return self.metadata.gain

    @property
    def start(self) -> datetime:
        """UTC timestamp of the first recorded sample."""
        return self.metadata.start

    @property
    def stop(self) -> datetime | None:
        """UTC timestamp of the end of the acquisition."""
        return self.metadata.stop

    @property
    def sample_count(self) -> SampleCount:
        """Number of complex samples in the observation."""
        return self.metadata.sample_count

    @property
    def packet_loss(self) -> int:
        """Total number of packets detected missing during acquisition."""
        return self.metadata.packet_loss

    @property
    def duration(self) -> Seconds:
        """Duration of the observation in seconds."""
        return self.metadata.duration

    @property
    def is_disk_backed(self) -> bool:
        """Whether samples are streamed from a file instead of RAM."""
        return self.samples is None

    def rewind(self) -> None:
        """Reset the read cursor to the first sample."""
        self._cursor = 0
        if self._handle is not None:
            self._handle.seek(0)

    def close(self) -> None:
        """Release any file handle held by a disk observation."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _file_handle(self) -> Any:
        """Return an open binary handle positioned at the cursor."""
        if self._handle is None:
            if self.path is None:  # pragma: no cover - defensive
                raise RuntimeError("disk observation without a payload path")
            self._handle = self.path.open("rb")
            self._handle.seek(self._cursor * CU8_SAMPLE_BYTES)
        return self._handle

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read the next block of samples.

        Args:
            nsamples: Nominal number of complex samples to return.

        Returns:
            A block starting at the current cursor; it can contain fewer samples
            than requested at the end of a disk observation.

        Raises:
            EOFError: If the cursor is already at the end of the observation.
            ValueError: If ``nsamples`` is not positive.
        """
        if nsamples <= 0:
            raise ValueError(f"nsamples must be positive, got {nsamples}")
        if self.samples is not None:
            start = self._cursor
            end = min(start + nsamples, int(self.samples.shape[0]))
            if start >= end:
                raise EOFError
            payload = self.samples[start:end]
            self._cursor = end
            return self._block(payload, start)

        handle = self._file_handle()
        raw = handle.read(nsamples * CU8_SAMPLE_BYTES)
        if not raw:
            raise EOFError
        if len(raw) % CU8_SAMPLE_BYTES:
            raw = raw[: len(raw) - (len(raw) % CU8_SAMPLE_BYTES)]
        payload = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2)
        start = self._cursor
        self._cursor = start + int(payload.shape[0])
        return self._block(payload, start)

    def _block(self, payload: NDArray[np.uint8], start: SampleCount) -> StreamBlock:
        """Wrap a payload slice in a :class:`StreamBlock`."""
        return StreamBlock(
            samples=payload,
            sample_index=start,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            metadata={
                "source": self.source,
                "format": self.metadata.sample_format,
                "observation": self.metadata.extra.get("observation_id"),
            },
        )

    def iter_blocks(
        self,
        block_samples: SampleCount = DEFAULT_BLOCK_SAMPLES,
        *,
        rewind: bool = True,
    ) -> Iterator[StreamBlock]:
        """Iterate over the observation in blocks.

        Args:
            block_samples: Nominal number of complex samples per block.
            rewind: Rewind the cursor before iterating.

        Yields:
            Consecutive blocks covering the whole observation.
        """
        if rewind:
            self.rewind()
        while True:
            try:
                yield self.read(block_samples)
            except EOFError:
                return

    def __enter__(self) -> Observation:
        """Return the observation, rewound to the first sample."""
        self.rewind()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the file handle of a disk observation."""
        self.close()


class Recorder:
    """Append-only writer for raw CU8 payloads plus JSON sidecars.

    The recorder never buffers more than the block currently being written, so
    observation length is limited by storage rather than by memory.

    Example:
        >>> with Recorder("hi_001", source="fake", sample_rate=2.4e6) as rec:
        ...     rec.write(block)
        ...     observation = rec.observation
    """

    def __init__(
        self,
        path: str | Path,
        *,
        source: str,
        sample_rate: SampleRate,
        center_frequency: Hertz,
        gain: GainSetting | None = None,
        protocol_version: ProtocolVersion | None = None,
        start: datetime | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        resume: bool = False,
        flush_interval_samples: SampleCount = _METADATA_FLUSH_SAMPLES,
    ) -> None:
        """Open a recorder.

        Args:
            path: Destination path; the ``.cu8`` and ``.json`` suffixes are
                applied automatically.
            source: Origin of the data (``fake``, ``udp``, ``file``).
            sample_rate: Complex sample rate in samples per second.
            center_frequency: Tuner centre frequency in hertz.
            gain: Gain used for the acquisition, when known.
            protocol_version: Wire protocol version reported by the device.
            start: UTC timestamp of the first sample; defaults to now.
            metadata: Extra, source-specific annotations.
            overwrite: Allow replacing an existing observation.
            resume: Continue an interrupted recording instead of refusing it:
                the payload is opened for append and the counts, start time and
                extra metadata come from the existing sidecar.  This is what
                makes a crash recoverable without losing the samples already on
                disk.
            flush_interval_samples: Rewrite the sidecar after this many samples.

        Raises:
            FileExistsError: If the destination exists and neither ``overwrite``
                nor ``resume`` is set.
            FileNotFoundError: If ``resume`` is set and the recording is missing
                either the payload or the sidecar.
            ValueError: If ``overwrite`` and ``resume`` are both set.
        """
        self.data_path = data_path_for(path)
        self.metadata_path = metadata_path_for(path)
        self.flush_interval_samples = int(flush_interval_samples)
        if overwrite and resume:
            raise ValueError("overwrite and resume are mutually exclusive")
        exists = self.data_path.exists() or self.metadata_path.exists()
        if resume:
            if not (self.data_path.is_file() and self.metadata_path.is_file()):
                raise FileNotFoundError(f"cannot resume, recording is incomplete: {self.data_path}")
            self._metadata = ObservationMetadata.from_path(path)
            # The payload is the truth: the sidecar is rewritten only every
            # `flush_interval_samples`, so after a crash it may lag behind.
            written = self.data_path.stat().st_size
            samples_on_disk = written // CU8_SAMPLE_BYTES
            self._metadata = replace(
                self._metadata,
                stop=None,
                sample_count=samples_on_disk,
                data_bytes=written - (written % CU8_SAMPLE_BYTES),
                data_file=self.data_path.name,
                extra={**dict(self._metadata.extra), **dict(metadata or {})},
            )
            self.data_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.data_path.open("ab")
            self._closed = False
            self._samples_since_flush = 0
            logger.info(
                "observation resumed",
                extra={"path": str(self.data_path), "samples": self._metadata.sample_count},
            )
            self._flush_sidecar()
            return
        if not overwrite and exists:
            raise FileExistsError(f"observation already exists: {self.data_path}")
        self.data_path.parent.mkdir(parents=True, exist_ok=True)

        self._metadata = ObservationMetadata(
            source=source,
            sample_rate=float(sample_rate),
            center_frequency=float(center_frequency),
            start=start or utc_now(),
            gain=gain,
            protocol_version=protocol_version,
            data_file=self.data_path.name,
            extra=dict(metadata or {}),
        )
        self._handle = self.data_path.open("wb")
        self._closed = False
        self._samples_since_flush = 0
        self._flush_sidecar()

    @property
    def metadata(self) -> ObservationMetadata:
        """Metadata describing the recording so far."""
        return self._metadata

    @property
    def sample_count(self) -> SampleCount:
        """Complex samples written so far."""
        return self._metadata.sample_count

    @property
    def packet_loss(self) -> int:
        """Packets detected missing so far."""
        return self._metadata.packet_loss

    @property
    def blocks(self) -> int:
        """Blocks written so far."""
        return self._metadata.blocks

    @property
    def bytes_written(self) -> ByteCount:
        """Raw payload bytes written so far."""
        return self._metadata.data_bytes

    @property
    def duration(self) -> Seconds:
        """Recorded duration in seconds."""
        return self._metadata.duration

    @property
    def observation(self) -> Observation:
        """Snapshot of the recording in its current state."""
        return Observation(metadata=self._metadata, path=self.data_path, samples=None)

    def write(self, block: StreamBlock) -> None:
        """Append a block to the recording.

        Args:
            block: Block to append; it must match the recording configuration.

        Raises:
            RuntimeError: If the recorder was already closed.
            ValueError: If the block sample rate or centre frequency differs
                from the recording configuration.
        """
        if self._closed:
            raise RuntimeError("recorder is closed")
        if block.sample_rate != self._metadata.sample_rate:
            raise ValueError(
                f"block sample_rate {block.sample_rate} does not match recording "
                f"sample_rate {self._metadata.sample_rate}"
            )
        if block.center_frequency != self._metadata.center_frequency:
            raise ValueError(
                f"block center_frequency {block.center_frequency} does not match "
                f"recording center_frequency {self._metadata.center_frequency}"
            )
        payload = block.samples.tobytes()
        self._handle.write(payload)
        self._metadata = replace(
            self._metadata,
            sample_count=self._metadata.sample_count + block.nsamples,
            packet_loss=self._metadata.packet_loss + block.lost_packets,
            blocks=self._metadata.blocks + 1,
            data_bytes=self._metadata.data_bytes + len(payload),
        )
        self._samples_since_flush += block.nsamples
        if self._samples_since_flush >= self.flush_interval_samples:
            self._flush_sidecar()

    def _flush_sidecar(self) -> None:
        """Write the sidecar atomically."""
        payload = json.dumps(self._metadata.as_dict(), indent=2, sort_keys=False)
        temporary = self.metadata_path.parent / (self.metadata_path.name + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        os.replace(temporary, self.metadata_path)
        self._samples_since_flush = 0

    def close(self, *, stop: datetime | None = None) -> Observation:
        """Flush, close the payload and finalise the sidecar.

        Args:
            stop: UTC timestamp of the end of recording; defaults to now.

        Returns:
            The finished observation, readable from disk.
        """
        if not self._closed:
            self._handle.flush()
            self._handle.close()
            self._closed = True
            self._metadata = replace(self._metadata, stop=stop or utc_now())
            self._flush_sidecar()
            logger.info(
                "observation recorded",
                extra={
                    "path": str(self.data_path),
                    "samples": self._metadata.sample_count,
                    "bytes": self._metadata.data_bytes,
                    "packet_loss": self._metadata.packet_loss,
                },
            )
        return Observation(metadata=self._metadata, path=self.data_path, samples=None)

    def __enter__(self) -> Recorder:
        """Return the recorder itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Finalise the recording on scope exit."""
        self.close()
