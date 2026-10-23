"""Runtime configuration: where data goes, how it is named, how it is logged.

The point of this module is that nothing in the package needs to know the
directory layout.  Paths, the file naming template and the logging setup come
from one immutable object built by :meth:`RuntimeConfig.load`, which reads, in
order of precedence:

1. an explicit mapping or config file;
2. environment variables (``RFSTREAM_DATA_ROOT``, ``RFSTREAM_LOG_LEVEL``, ...);
3. the config file named by ``RFSTREAM_CONFIG``, or ``$XDG_CONFIG_HOME/rfstream``
   or ``~/.config/rfstream``;
4. the defaults below.

A config file is TOML (``tomllib`` on 3.11+, ``tomli`` on 3.10) or JSON, decided
by the suffix::

    [paths]
    data_root = "/data/rf"
    log_dir = "/var/log/rfstream"

    [logging]
    level = "INFO"
    format = "json"

    [naming]
    template = "{name}_{timestamp}"

Two safety rules are enforced here rather than left to each caller:

* **Nothing is overwritten by accident.**  :meth:`RuntimeConfig.destination`
  never returns an existing path: it appends ``-1``, ``-2``, ... instead.  A
  recording that silently truncated the previous one would be unrecoverable.
* **Names carry a UTC timestamp** (``20261023T150400Z``), so files sort
  chronologically and two runs of the same name cannot collide.

Example:
    >>> config = RuntimeConfig.load(environ={})
    >>> config.destination("hi_scan")
    PosixPath('observations/hi_scan_20261023T150400Z')
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

CONFIG_ENV: Final[str] = "RFSTREAM_CONFIG"
"""Environment variable holding the path of the config file to read."""

ENV_PREFIX: Final[str] = "RFSTREAM_"
"""Prefix of every configuration environment variable."""

CONFIG_FILENAME: Final[str] = "config.toml"
"""Name looked up under ``$XDG_CONFIG_HOME/rfstream`` and ``~/.config/rfstream``."""

TIMESTAMP_FORMAT: Final[str] = "%Y%m%dT%H%M%SZ"
"""``strftime`` format of the UTC timestamp embedded in file names."""

DEFAULT_DATA_ROOT: Final[Path] = Path("observations")
"""Directory used when nothing else is configured."""

DEFAULT_NAME_TEMPLATE: Final[str] = "{name}_{timestamp}"
"""Template of a generated file name; supports ``{name}`` and ``{timestamp}``."""

LOG_FORMATS: Final[tuple[str, ...]] = ("text", "json")
"""Supported logging formats."""

LOG_LEVELS: Final[tuple[str, ...]] = (
    "CRITICAL",
    "ERROR",
    "WARNING",
    "INFO",
    "DEBUG",
    "NOTSET",
)
"""Accepted logging levels."""

_SECTIONS: Final[dict[str, str]] = {
    "data_root": "paths",
    "catalog_root": "paths",
    "log_dir": "paths",
    "log_level": "logging",
    "log_format": "logging",
    "name_template": "naming",
    "uhd_args": "uhd",
    "uhd_antenna": "uhd",
    "uhd_subdev": "uhd",
    "uhd_clock_rate": "uhd",
}
"""Config-file section holding each setting, keyed by field name."""

_ENV_NAMES: Final[dict[str, str]] = {
    "data_root": "RFSTREAM_DATA_ROOT",
    "catalog_root": "RFSTREAM_CATALOG_ROOT",
    "log_dir": "RFSTREAM_LOG_DIR",
    "log_level": "RFSTREAM_LOG_LEVEL",
    "log_format": "RFSTREAM_LOG_FORMAT",
    "name_template": "RFSTREAM_NAME_TEMPLATE",
    "uhd_args": "RFSTREAM_UHD_ARGS",
    "uhd_antenna": "RFSTREAM_UHD_ANTENNA",
    "uhd_subdev": "RFSTREAM_UHD_SUBDEV",
    "uhd_clock_rate": "RFSTREAM_UHD_CLOCK_RATE",
}
"""Environment variable overriding each setting."""

_FILE_KEYS: Final[dict[str, str]] = {
    "data_root": "data_root",
    "catalog_root": "catalog_root",
    "log_dir": "log_dir",
    "log_level": "level",
    "log_format": "format",
    "name_template": "template",
    "uhd_args": "args",
    "uhd_antenna": "antenna",
    "uhd_subdev": "subdev",
    "uhd_clock_rate": "clock_rate",
}
"""Config-file key for each setting."""

_PLACEHOLDERS: Final[set[str]] = {"name", "timestamp"}
"""Fields accepted by a name template."""

_FIELD_FOR_KEY: Final[dict[str, str]] = {value: key for key, value in _FILE_KEYS.items()}
"""Config-file key back to the field name used by :class:`RuntimeConfig`."""

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")
"""Characters that never reach a file name."""


class ConfigError(ValueError):
    """Raised when the configuration is malformed."""


def timestamp_slug(moment: datetime | None = None) -> str:
    """Return a UTC timestamp suitable for a file name.

    Args:
        moment: Time to format; defaults to now.  Naive values are taken as UTC.

    Returns:
        The timestamp as ``YYYYMMDDTHHMMSSZ``.
    """
    current = moment or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc).strftime(TIMESTAMP_FORMAT)


def slugify(value: str, *, fallback: str = "observation") -> str:
    """Return ``value`` reduced to characters that are safe in a file name.

    Args:
        value: Free-form text, typically a user supplied observation name.
        fallback: Used when nothing survives the reduction.

    Returns:
        The reduced text, with runs of unsafe characters collapsed to ``_``.
    """
    reduced = _SLUG_RE.sub("_", value.strip()).strip("._-")
    return reduced or fallback


def unique_path(path: Path) -> Path:
    """Return ``path`` or the first free ``stem-N`` variant that does not exist.

    The suffix of ``path`` is preserved and the counter goes before it:
    ``hi.cu8`` -> ``hi-1.cu8`` -> ``hi-2.cu8``.

    Args:
        path: Desired destination.

    Returns:
        A path that does not exist on disk.
    """
    if not path.exists():
        return path
    for index in range(1, 1_000):
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise ConfigError(f"no free name for {path} after 999 attempts")


def _read_config_file(path: Path) -> dict[str, Any]:
    """Load a TOML or JSON config file.

    Args:
        path: File to read; ``.json`` selects JSON, anything else TOML.

    Returns:
        The parsed mapping.

    Raises:
        ConfigError: If the file is unreadable, malformed or TOML is unavailable.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    if path.suffix.lower() == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            try:
                import tomli as tomllib
            except ModuleNotFoundError as exc:
                raise ConfigError(
                    f"reading {path} needs tomllib (Python 3.11+) or tomli; "
                    f"install tomli or use a .json config file"
                ) from exc
        try:
            parsed = tomllib.loads(text)
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"{path} must contain a table at the top level")
    return parsed


def _search_default_path() -> Path | None:
    """Return the first config file found in the standard locations, if any."""
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        candidates.append(Path(xdg) / "rfstream" / CONFIG_FILENAME)
    candidates.append(Path.home() / ".config" / "rfstream" / CONFIG_FILENAME)
    return next((path for path in candidates if path.is_file()), None)


def _flatten_file(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten ``{"paths": {...}, "logging": {...}}`` into the setting names.

    Args:
        mapping: Parsed config file contents.

    Returns:
        One entry per setting, using this module's field names.

    Raises:
        ConfigError: If a section or key is unknown.
    """
    flat: dict[str, Any] = {}
    known_sections = set(_SECTIONS.values())
    for section, values in mapping.items():
        if not isinstance(values, Mapping):
            raise ConfigError(
                f"config file expects tables, got a scalar for {section!r}; "
                f"known sections are {sorted(known_sections)}"
            )
        if section not in known_sections:
            raise ConfigError(
                f"unknown config section {section!r}; known sections are {sorted(known_sections)}"
            )
        allowed = sorted(_FILE_KEYS[name] for name in _FILE_KEYS if _SECTIONS[name] == section)
        for key, value in values.items():
            target = _FIELD_FOR_KEY.get(key)
            if target is None or _SECTIONS[target] != section:
                raise ConfigError(
                    f"unknown key {key!r} in section {section!r}; known keys are {allowed}"
                )
            flat[target] = value
    return flat


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Where the products go, how they are named and how logging is set up.

    Attributes:
        data_root: Directory receiving acquisitions and products.
        catalog_root: Index directory of named observations; ``data_root`` when
            unset.
        log_dir: Directory of log files; ``None`` logs to the stream only.
        log_level: Logging level name (``INFO``, ``DEBUG``, ...).
        log_format: ``"text"`` for humans, ``"json"`` for machines.
        name_template: Template of generated names; supports ``{name}`` and
            ``{timestamp}``.
        uhd_args: UHD device arguments, e.g. ``type=b200,addr=192.168.10.50``.
        uhd_antenna: RX antenna port of a USRP.
        uhd_subdev: Daughterboard slot, e.g. ``A:0``.
        uhd_clock_rate: Master clock rate of a USRP, in hertz.

    Raises:
        ConfigError: If any value is outside the supported set.
    """

    data_root: Path = DEFAULT_DATA_ROOT
    catalog_root: Path | None = None
    log_dir: Path | None = None
    log_level: str = "INFO"
    log_format: str = "text"
    name_template: str = DEFAULT_NAME_TEMPLATE
    uhd_args: str = ""
    uhd_antenna: str = "RX2"
    uhd_subdev: str | None = None
    uhd_clock_rate: float | None = None
    source: Path | None = field(default=None, compare=False)
    """Config file the values came from, when any."""

    def __post_init__(self) -> None:
        """Validate the values and normalise paths."""
        object.__setattr__(self, "data_root", Path(self.data_root).expanduser())
        if self.catalog_root is not None:
            object.__setattr__(self, "catalog_root", Path(self.catalog_root).expanduser())
        if self.log_dir is not None:
            object.__setattr__(self, "log_dir", Path(self.log_dir).expanduser())
        level = str(self.log_level).upper()
        if level not in LOG_LEVELS:
            raise ConfigError(
                f"unknown log level {self.log_level!r}; use one of {list(LOG_LEVELS)}"
            )
        object.__setattr__(self, "log_level", level)
        log_format = str(self.log_format).lower()
        if log_format not in LOG_FORMATS:
            raise ConfigError(
                f"unknown log format {self.log_format!r}; use one of {list(LOG_FORMATS)}"
            )
        object.__setattr__(self, "log_format", log_format)
        try:
            template = str(self.name_template).format(name="x", timestamp="x")
        except (KeyError, IndexError, ValueError) as exc:
            raise ConfigError(
                f"name template {self.name_template!r} is not usable: {exc}; "
                f"allowed fields are {sorted(_PLACEHOLDERS)}"
            ) from exc
        if not template:
            raise ConfigError("name template renders an empty name")
        if self.uhd_clock_rate is not None:
            rate = float(self.uhd_clock_rate)
            if rate <= 0:
                raise ConfigError(f"uhd_clock_rate must be positive, got {rate}")
            object.__setattr__(self, "uhd_clock_rate", rate)

    @property
    def catalog_path(self) -> Path:
        """Directory of the observation catalogue."""
        return self.data_root if self.catalog_root is None else self.catalog_root

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> RuntimeConfig:
        """Build the configuration from a file and the environment.

        Args:
            path: Config file to read.  When ``None``, ``RFSTREAM_CONFIG`` is
                consulted and then the standard locations.
            environ: Environment mapping; defaults to ``os.environ``.  Pass an
                empty mapping to ignore the environment (handy in tests).

        Returns:
            The configuration.

        Raises:
            ConfigError: If the file or an override is malformed.
        """
        env = os.environ if environ is None else environ
        chosen = Path(path) if path is not None else _chosen_file(env)
        values: dict[str, Any] = {}
        if chosen is not None:
            values = _flatten_file(_read_config_file(chosen))
        for attribute, variable in _ENV_NAMES.items():
            raw = env.get(variable)
            if raw is not None and raw.strip():
                values[attribute] = raw.strip()
        return cls(source=chosen, **values)

    def replace(self, **changes: Any) -> RuntimeConfig:
        """Return a copy with some fields replaced.

        Args:
            **changes: Field names to override.

        Returns:
            The new configuration.
        """
        known = set(_ENV_NAMES)
        unknown = set(changes) - known - {"source"}
        if unknown:
            raise ConfigError(f"unknown configuration field(s): {sorted(unknown)}")
        return RuntimeConfig(**{**_as_mapping(self), **changes})

    def destination(
        self,
        name: str,
        *,
        suffix: str = "",
        moment: datetime | None = None,
        directory: str | Path | None = None,
        unique: bool = True,
    ) -> Path:
        """Return a free, timestamped path under ``data_root``.

        Args:
            name: Observation or product name; slugified before use.
            suffix: File suffix including the dot, e.g. ``".h5"``.
            moment: Timestamp to embed; defaults to now.
            directory: Override the destination directory.
            unique: Append ``-N`` rather than return a path that already exists.

        Returns:
            The destination path.  Nothing is created.

        Raises:
            ConfigError: If ``suffix`` is not empty and does not start with a dot.
        """
        if suffix and not suffix.startswith("."):
            raise ConfigError(f"suffix must start with a dot, got {suffix!r}")
        stem = self.name_template.format(name=slugify(name), timestamp=timestamp_slug(moment))
        base = Path(directory).expanduser() if directory is not None else self.data_root
        path = base / f"{stem}{suffix}"
        return unique_path(path) if unique else path

    def ensure_directories(self) -> None:
        """Create ``data_root``, ``catalog_root`` and ``log_dir`` when missing."""
        for directory in (self.data_root, self.catalog_root, self.log_dir):
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, Any]:
        """Return a JSON-friendly view of the configuration, for logs and reports."""
        view = _as_mapping(self)
        view["catalog_path"] = str(self.catalog_path)
        view["source"] = None if self.source is None else str(self.source)
        view["data_root"] = str(self.data_root)
        view["catalog_root"] = None if self.catalog_root is None else str(self.catalog_root)
        view["log_dir"] = None if self.log_dir is None else str(self.log_dir)
        return view


def _chosen_file(env: Mapping[str, str]) -> Path | None:
    """Return the config file to read, honouring ``RFSTREAM_CONFIG``."""
    explicit = env.get(CONFIG_ENV)
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_file():
            raise ConfigError(f"{CONFIG_ENV} points at a missing file: {candidate}")
        return candidate
    return _search_default_path()


def _as_mapping(config: RuntimeConfig) -> dict[str, Any]:
    """Return the settings of ``config`` as a plain mapping."""
    return {name: getattr(config, name) for name in _ENV_NAMES}
