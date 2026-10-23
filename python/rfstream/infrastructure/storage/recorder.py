"""Raw CU8 recording: append-only payload plus an atomically rewritten sidecar.

This is the storage side of an observation.  The model it fills in
(:class:`~rfstream.domain.observations.Observation`) knows nothing about files,
which is what lets the science layer and the tests work with in-memory
observations without touching a disk.

The recorder never buffers more than the block currently being written, so
observation length is limited by storage rather than by memory.  Nothing
overwrites silently: an existing destination raises unless ``overwrite`` is
explicit, and an interrupted recording is continued with ``resume=True``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from ...core import CU8_SAMPLE_BYTES, StreamBlock
from ...domain.observations import (
    Observation,
    ObservationMetadata,
    data_path_for,
    metadata_path_for,
    utc_now,
)
from ...logs import get_logger
from ...types import (
    ByteCount,
    GainSetting,
    Hertz,
    ProtocolVersion,
    SampleCount,
    SampleRate,
    Seconds,
)

logger = get_logger(__name__)

_METADATA_FLUSH_SAMPLES: SampleCount = 16_777_216
"""Rewrite the sidecar after roughly this many samples (16 MiB of payload)."""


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
