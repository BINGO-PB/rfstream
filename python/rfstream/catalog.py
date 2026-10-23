"""Named observations: a directory-backed catalogue of acquisitions.

An :class:`Observation` is identified by its files; a *name* is what an operator
or a script uses to refer to it later ("hot_load", "cold_load", "hi_2026_09_27").
The catalogue maps names to the observations on disk and keeps a small index so
that a measurement can be retrieved, listed and reused by name — which is what
turns a raw recording into a *named measurement* that a calibration step (for
example the ``cold`` baseline method) can reference.

The index is a single JSON file (``catalog.json``) rewritten atomically, exactly
like the observation sidecars, so an interrupted process never leaves a
half-written index behind.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from .domain.observations import (
    Observation,
    ObservationMetadata,
    data_path_for,
    metadata_path_for,
    utc_now,
)
from .logs import get_logger
from .types import Hertz, SampleCount, SampleRate, Seconds

logger = get_logger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

CATALOG_SCHEMA: Final[str] = "rfstream.catalog"
"""Identifier stored in the catalogue index."""

CATALOG_SCHEMA_VERSION: Final[int] = 1
"""Version of the catalogue index schema."""

DEFAULT_CATALOG_ROOT: Final[str] = "observations"
"""Default directory holding named observations."""

DEFAULT_INDEX_NAME: Final[str] = "catalog.json"
"""Default file name of the catalogue index."""

_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
"""Accepted measurement names: no separators, no leading dot."""


class CatalogError(RuntimeError):
    """Base class for catalogue failures."""


class UnknownObservationError(CatalogError, KeyError):
    """Raised when a name is not present in the catalogue."""

    def __init__(self, name: str, catalog: str | Path) -> None:
        """Record which name was missing, and where it was looked for."""
        super().__init__(name)
        self.name = name
        self.catalog = str(catalog)

    def __str__(self) -> str:
        """Return a readable message."""
        return f"no observation named {self.name!r} in catalogue {self.catalog}"


class DuplicateObservationError(CatalogError):
    """Raised when a name is already registered and ``overwrite`` is false."""


def validate_name(name: str) -> str:
    """Validate and normalise a measurement name.

    Args:
        name: Candidate name.

    Returns:
        The name unchanged, when valid.

    Raises:
        ValueError: If the name is empty or contains path separators.
    """
    text = str(name)
    if not _NAME_PATTERN.match(text) or text in {".", ".."}:
        raise ValueError(f"invalid observation name {name!r}: use letters, digits, '.', '_' or '-'")
    return text


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """The catalogue's record of one named observation.

    Attributes:
        name: Name the observation is registered under.
        data_file: Payload name relative to the catalogue root.
        source: Origin of the data (``fake``, ``udp``, ``file``).
        sample_rate: Complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        start: UTC timestamp of the first recorded sample.
        stop: UTC timestamp of the end of recording, ``None`` while running.
        sample_count: Number of complex samples recorded.
        extra: Additional annotations carried over from the sidecar.
    """

    name: str
    data_file: str
    source: str = "unknown"
    sample_rate: SampleRate = 0.0
    center_frequency: Hertz = 0.0
    start: datetime | None = None
    stop: datetime | None = None
    sample_count: SampleCount = 0
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> Seconds:
        """Recorded duration in seconds."""
        if self.sample_rate <= 0:
            return 0.0
        return self.sample_count / self.sample_rate

    def as_dict(self) -> dict[str, Any]:
        """Serialise the entry to a JSON-compatible mapping."""
        return {
            "data_file": self.data_file,
            "source": self.source,
            "sample_rate": self.sample_rate,
            "center_frequency": self.center_frequency,
            "start": _format_datetime(self.start),
            "stop": _format_datetime(self.stop),
            "sample_count": self.sample_count,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, name: str, raw: Mapping[str, Any]) -> CatalogEntry:
        """Rebuild an entry from its index mapping.

        Args:
            name: Name the entry was stored under.
            raw: Mapping loaded from the catalogue index.

        Returns:
            The parsed entry.
        """
        return cls(
            name=name,
            data_file=str(raw["data_file"]),
            source=str(raw.get("source", "unknown")),
            sample_rate=float(raw.get("sample_rate", 0.0)),
            center_frequency=float(raw.get("center_frequency", 0.0)),
            start=_parse_datetime(raw.get("start")),
            stop=_parse_datetime(raw.get("stop")),
            sample_count=int(raw.get("sample_count", 0)),
            extra=dict(raw.get("extra") or {}),
        )


def _parse_datetime(raw: object) -> datetime | None:
    """Parse an ISO 8601 timestamp from the index."""
    if not isinstance(raw, str) or not raw:
        return None
    return datetime.fromisoformat(raw)


def _format_datetime(moment: datetime | None) -> str | None:
    """Render a datetime as an ISO 8601 string, normalising to UTC."""
    return None if moment is None else moment.astimezone(timezone.utc).isoformat()


class ObservationCatalog:
    """A directory of named observations with a JSON index.

    Args:
        root: Directory holding the observations and the index; created on
            first write.
        index_name: Name of the index file inside ``root``.

    Example:
        >>> catalog = ObservationCatalog("observations")
        >>> catalog.register("cold_load", Observation.from_path("cold.cu8"))
        >>> catalog.names()
        ['cold_load']
        >>> spectrum = catalog.spectrum("cold_load")
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_CATALOG_ROOT,
        *,
        index_name: str = DEFAULT_INDEX_NAME,
    ) -> None:
        """Initialise the catalogue without touching the filesystem."""
        self.root = Path(root)
        self.index_path = self.root / index_name
        self._entries: dict[str, CatalogEntry] = {}
        self._loaded = False

    def __repr__(self) -> str:
        """Return a readable representation."""
        return f"ObservationCatalog({str(self.root)!r}, names={len(self)})"

    def path_for(self, name: str) -> Path:
        """Return the payload path a name maps to under the root.

        Args:
            name: Measurement name.

        Returns:
            ``root/<name>.cu8``.
        """
        return data_path_for(self.root / validate_name(name))

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is registered."""
        return isinstance(name, str) and validate_name(name) in self._load()

    def __len__(self) -> int:
        """Number of registered names."""
        return len(self._load())

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered names, in insertion order."""
        return iter(self._load())

    def __getitem__(self, name: str) -> CatalogEntry:
        """Return the entry registered under ``name``."""
        return self.entry(name)

    def names(self) -> list[str]:
        """Return the registered names, in insertion order.

        Returns:
            A new list of names.
        """
        return list(self._load())

    def entries(self) -> list[CatalogEntry]:
        """Return the registered entries, in insertion order."""
        return list(self._load().values())

    def entry(self, name: str) -> CatalogEntry:
        """Return the entry registered under ``name``.

        Args:
            name: Measurement name.

        Returns:
            The stored entry.

        Raises:
            UnknownObservationError: If the name is not registered.
        """
        key = validate_name(name)
        try:
            return self._load()[key]
        except KeyError as exc:
            raise UnknownObservationError(key, self.root) from exc

    def data_path(self, name: str) -> Path:
        """Return the on-disk payload path of a registered observation.

        Args:
            name: Measurement name.

        Returns:
            Absolute or root-relative path to the ``*.cu8`` payload.
        """
        entry = self.entry(name)
        path = Path(entry.data_file)
        return path if path.is_absolute() else self.root / path

    def get(self, name: str, *, strict: bool = True) -> Observation:
        """Open the observation registered under ``name``.

        Args:
            name: Measurement name.
            strict: Forwarded to :meth:`Observation.from_path`.

        Returns:
            The disk-backed observation.

        Raises:
            UnknownObservationError: If the name is not registered.
            FileNotFoundError: If the payload disappeared from disk.
        """
        return Observation.from_path(self.data_path(name), strict=strict)

    def metadata(self, name: str) -> ObservationMetadata:
        """Return the sidecar metadata of a named observation."""
        return ObservationMetadata.from_path(metadata_path_for(self.data_path(name)))

    def register(
        self,
        name: str,
        observation: Observation | str | Path,
        *,
        overwrite: bool = False,
        extra: Mapping[str, Any] | None = None,
    ) -> CatalogEntry:
        """Add or replace a named observation in the index.

        The payload is not copied: the entry records where it already lives.
        Registering an observation whose files are under ``root`` is the common
        case; any other location is stored as an absolute path.

        Args:
            name: Measurement name.
            observation: Observation object, payload path, sidecar path or a
                bare stem accepted by :func:`rfstream.observation.data_path_for`.
            overwrite: Allow replacing an existing registration.
            extra: Additional annotations merged into the entry.

        Returns:
            The stored entry.

        Raises:
            DuplicateObservationError: If the name exists and ``overwrite`` is
                false.
            FileNotFoundError: If the payload does not exist.
        """
        key = validate_name(name)
        entries = self._load()
        if key in entries and not overwrite:
            raise DuplicateObservationError(f"{key!r} is already registered in {self.root}")

        data_path = _payload_path(observation)
        if not data_path.exists():
            raise FileNotFoundError(f"observation payload not found: {data_path}")
        metadata = ObservationMetadata.from_path(metadata_path_for(data_path))

        try:
            stored = str(data_path.relative_to(self.root))
        except ValueError:
            stored = str(data_path.resolve())
        entry = CatalogEntry(
            name=key,
            data_file=stored,
            source=metadata.source,
            sample_rate=metadata.sample_rate,
            center_frequency=metadata.center_frequency,
            start=metadata.start,
            stop=metadata.stop,
            sample_count=metadata.sample_count,
            extra={**dict(metadata.extra), **dict(extra or {})},
        )
        entries[key] = entry
        self._entries = entries
        self._save()
        logger.info(
            "observation registered",
            extra={"observation": key, "catalog": str(self.root), "data_file": stored},
        )
        return entry

    def unregister(self, name: str) -> None:
        """Remove a name from the index without deleting any files.

        Args:
            name: Measurement name.

        Raises:
            UnknownObservationError: If the name is not registered.
        """
        key = validate_name(name)
        entries = self._load()
        if key not in entries:
            raise UnknownObservationError(key, self.root)
        del entries[key]
        self._entries = entries
        self._save()
        logger.info(
            "observation unregistered", extra={"observation": key, "catalog": str(self.root)}
        )

    def sync(self, *, overwrite: bool = False) -> list[str]:
        """Index sidecars found under the root, without a prior registration.

        Useful for adopting recordings made before the catalogue existed, for
        example ``observations/galactic_hi_001``.

        Args:
            overwrite: Also re-read sidecars already registered.

        Returns:
            The names added or refreshed.
        """
        entries = self._load()
        added: list[str] = []
        for sidecar in sorted(self.root.glob("*" + ".json")):
            if sidecar == self.index_path:
                continue
            name = validate_name(sidecar.stem)
            if name in entries and not overwrite:
                continue
            try:
                metadata = ObservationMetadata.from_path(sidecar)
            except (ValueError, OSError):
                continue
            payload = data_path_for(sidecar)
            if not payload.exists():
                continue
            entries[name] = CatalogEntry(
                name=name,
                data_file=payload.name,
                source=metadata.source,
                sample_rate=metadata.sample_rate,
                center_frequency=metadata.center_frequency,
                start=metadata.start,
                stop=metadata.stop,
                sample_count=metadata.sample_count,
                extra=dict(metadata.extra),
            )
            added.append(name)
        if added:
            self._entries = entries
            self._save()
        return added

    def spectrum(
        self,
        name: str,
        *,
        spectrometer: Any = None,
        integrate: bool = True,
        **process_kwargs: Any,
    ) -> xr.Dataset:
        """Process a named observation into a spectrum.

        Args:
            name: Measurement name.
            spectrometer: Configured
                :class:`~rfstream.analysis.spectrometer.Spectrometer`; a default
                one is built when omitted.
            integrate: Average the waterfall over time to obtain the
                one-dimensional spectrum used by calibration.
            **process_kwargs: Extra keyword arguments forwarded to
                :meth:`Spectrometer.process`.

        Returns:
            The spectrogram dataset, or the integrated ``spectrum`` dataset when
            ``integrate`` is true.

        Raises:
            UnknownObservationError: If the name is not registered.
        """
        from .analysis.schema import spectrum_dataset
        from .analysis.spectrometer import Spectrometer

        observation = self.get(name)
        engine = spectrometer if spectrometer is not None else Spectrometer()
        waterfall = engine.process(observation, observation_id=name, **process_kwargs)
        if not integrate:
            return waterfall
        power = waterfall["power"].mean(dim="time")
        return spectrum_dataset(
            power.values,
            frequency=waterfall["frequency"].values,
            attrs={**dict(waterfall.attrs), "integrated": True, "observation_id": name},
        )

    def _load(self) -> dict[str, CatalogEntry]:
        """Return the in-memory index, reading it once from disk."""
        if not self._loaded:
            self._entries = self._read_index()
            self._loaded = True
        return self._entries

    def _read_index(self) -> dict[str, CatalogEntry]:
        """Read the index file, tolerating its absence."""
        if not self.index_path.exists():
            return {}
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CatalogError(f"cannot read catalogue index {self.index_path}: {exc}") from exc
        if raw.get("schema") != CATALOG_SCHEMA:
            raise CatalogError(f"not an rfstream catalogue: schema={raw.get('schema')!r}")
        version = int(raw.get("schema_version", 0))
        if version != CATALOG_SCHEMA_VERSION:
            raise CatalogError(
                f"unsupported catalogue schema version {version} "
                f"(expected {CATALOG_SCHEMA_VERSION})"
            )
        return {
            name: CatalogEntry.from_dict(name, value)
            for name, value in (raw.get("observations") or {}).items()
        }

    def _save(self) -> None:
        """Rewrite the index atomically."""
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": CATALOG_SCHEMA,
            "schema_version": CATALOG_SCHEMA_VERSION,
            "updated": utc_now().astimezone(timezone.utc).isoformat(),
            "observations": {name: entry.as_dict() for name, entry in self._entries.items()},
        }
        temporary = self.index_path.parent / (self.index_path.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.index_path)


def _payload_path(observation: Observation | str | Path) -> Path:
    """Return the ``*.cu8`` payload path for any accepted observation handle."""
    if isinstance(observation, Observation):
        if observation.path is None:
            raise ValueError(
                "an in-memory observation has no payload to register; record it with "
                "output=... or name=... and a catalogue"
            )
        return observation.path
    return data_path_for(observation)
