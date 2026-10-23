"""HDF5 storage for integrated spectra: absolute time and frequency on disk.

The acquisition stack keeps raw CU8 on disk (``*.cu8`` + JSON sidecar) and that
stays the source of truth for reprocessing.  Processed spectra, however, are
small, naturally two-dimensional and need *absolute* time, so they are written to
HDF5 instead:

.. code-block:: text

    /                      attrs: schema, software_version, created, ...
    /fullband/             frequency, power, timestamps, n_spectra
    /channels/<name>/      frequency, power, timestamps, n_spectra

``power`` grows along time; ``frequency`` is fixed when the channel is created;
``timestamps`` holds UTC seconds since the UNIX epoch, which is what makes a live
GNU Radio acquisition placeable in absolute time.  The relative ``time`` axis used
by the rest of the analysis package is derived on read.

The writer is safe to use from several threads (a GNU Radio flow runs every block
in its own thread) because every write is serialised by a single lock.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from ..._version import __version__
from ...logs import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import h5py
    import xarray as xr

HDF5_SCHEMA: Final[str] = "rfstream.hdf5.spectra"
"""Identifier stored in the root attributes of a spectra file."""

HDF5_SCHEMA_VERSION: Final[int] = 1
"""Version of the on-disk spectra schema."""

FULLBAND_NAME: Final[str] = "fullband"
"""Name of the group holding the full-band spectrum."""

CHANNELS_GROUP: Final[str] = "channels"
"""Name of the group holding the per-channel spectra."""

FREQUENCY_DATASET: Final[str] = "frequency"
"""Name of the fixed frequency-axis dataset, in hertz."""

POWER_DATASET: Final[str] = "power"
"""Name of the growable integrated-power dataset."""

TIMESTAMP_DATASET: Final[str] = "timestamps"
"""Name of the growable absolute-UTC dataset, in seconds since the epoch."""

N_SPECTRA_DATASET: Final[str] = "n_spectra"
"""Name of the growable per-row frame-count dataset."""

DATASETS: Final[tuple[str, ...]] = (POWER_DATASET, TIMESTAMP_DATASET, N_SPECTRA_DATASET)
"""Growable datasets present in every spectrum group."""


def require_h5py() -> Any:
    """Import h5py lazily with an actionable error message.

    Returns:
        The ``h5py`` module.

    Raises:
        ImportError: If h5py is not installed.
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError("rfstream HDF5 support requires: pip install rfstream[hdf5]") from exc
    return h5py


def _utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(tz=timezone.utc)


class ChannelWriter:
    """Append-only writer for one spectrum of an HDF5 file.

    A "channel" is any spectrum group: the full band, or one output of a
    channelizer.  Rows are appended along the time axis, so memory use does not
    depend on the observation length.
    """

    def __init__(
        self,
        group: h5py.Group,
        *,
        frequency: NDArray[np.floating],
        lock: threading.Lock,
        center_frequency: float = 0.0,
        sample_rate: float = 0.0,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        """Create the datasets of one spectrum group.

        Args:
            group: Open HDF5 group to fill.
            frequency: Absolute channel frequencies in hertz.
            lock: Lock serialising access to the HDF5 file.
            center_frequency: Reference frequency of the spectrum in hertz.
            sample_rate: Sample rate behind the spectrum, in samples per second.
            attrs: Extra attributes stored on the group.
        """
        values = np.asarray(frequency, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError(
                f"frequency must be a non-empty one-dimensional array, got {values.shape}"
            )
        self.name = group.name.rsplit("/", 1)[-1]
        self._group = group
        self._lock = lock
        self._rows = 0

        group.attrs["center_frequency"] = float(center_frequency)
        group.attrs["sample_rate"] = float(sample_rate)
        group.attrs["n_channels"] = int(values.size)
        for key, value in (attrs or {}).items():
            group.attrs[key] = value

        group.create_dataset(FREQUENCY_DATASET, data=values)
        group[FREQUENCY_DATASET].attrs["units"] = "Hz"
        group[FREQUENCY_DATASET].attrs["long_name"] = "sky frequency"

        n_channels = int(values.size)
        group.create_dataset(
            POWER_DATASET,
            shape=(0, n_channels),
            maxshape=(None, n_channels),
            dtype=np.float64,
            chunks=(1, n_channels),
        )
        group.create_dataset(
            TIMESTAMP_DATASET,
            shape=(0,),
            maxshape=(None,),
            dtype=np.float64,
            chunks=(64,),
        )
        group[TIMESTAMP_DATASET].attrs["units"] = "s since 1970-01-01T00:00:00Z"
        group[TIMESTAMP_DATASET].attrs["long_name"] = "absolute UTC time"
        group.create_dataset(
            N_SPECTRA_DATASET,
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(64,),
        )

    @property
    def n_channels(self) -> int:
        """Number of frequency channels."""
        return int(self._group[FREQUENCY_DATASET].shape[0])

    @property
    def rows(self) -> int:
        """Number of rows written so far."""
        return self._rows

    @property
    def frequency(self) -> NDArray[np.float64]:
        """Absolute channel frequencies in hertz."""
        return np.asarray(self._group[FREQUENCY_DATASET][...], dtype=np.float64)

    def finalize(self) -> None:
        """Record the final row count on the group."""
        with self._lock:
            self._group.attrs["rows"] = int(self._rows)

    def append(
        self,
        power: NDArray[np.floating],
        *,
        timestamp: float | None = None,
        n_spectra: int = 1,
    ) -> float:
        """Append one integrated spectrum.

        Args:
            power: Power for every channel; must match the frequency axis.
            timestamp: Absolute UTC time in seconds since the epoch; defaults to
                now.  Use it to place the row in absolute time.
            n_spectra: Number of FFT frames averaged into the row.

        Returns:
            The timestamp stored for the row.

        Raises:
            ValueError: If the row shape does not match the frequency axis.
        """
        values = np.asarray(power, dtype=np.float64)
        if values.shape != (self.n_channels,):
            raise ValueError(
                f"power shape {values.shape} does not match {self.n_channels} channels"
            )
        moment = float(_utc_now().timestamp()) if timestamp is None else float(timestamp)
        with self._lock:
            row = self._rows
            for name in DATASETS:
                self._group[name].resize((row + 1, *self._group[name].shape[1:]))
            self._group[POWER_DATASET][row, :] = values
            self._group[TIMESTAMP_DATASET][row] = moment
            self._group[N_SPECTRA_DATASET][row] = int(n_spectra)
            self._rows = row + 1
            self._group.file.flush()
        return moment


class HDF5SpectrumWriter:
    """Create and fill an HDF5 file of integrated spectra.

    Args:
        path: Destination ``*.h5`` path.
        title: Human-readable description stored in the root attributes.
        attrs: Extra root attributes.
        overwrite: Replace an existing file.  When false (the default) an
            existing path raises :class:`FileExistsError` instead of being
            truncated; a recording is never destroyed by a re-run.

    Raises:
        FileExistsError: If the file exists and ``overwrite`` is false.

    Example:
        >>> with HDF5SpectrumWriter("spectra.h5") as writer:
        ...     band = writer.add_channel("fullband", frequency=np.arange(8) + 1e9)
        ...     band.append(np.zeros(8))
    """

    def __init__(
        self,
        path: str | Path,
        *,
        title: str | None = None,
        attrs: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Open the file and write the root attributes."""
        h5py = require_h5py()
        self.path = Path(path)
        if not overwrite and self.path.exists():
            raise FileExistsError(f"spectra file already exists: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._file = h5py.File(self.path, "w")
        logger.debug("spectra file opened", extra={"path": str(self.path)})
        self._file.attrs["schema"] = HDF5_SCHEMA
        self._file.attrs["schema_version"] = HDF5_SCHEMA_VERSION
        self._file.attrs["software_version"] = __version__
        self._file.attrs["created"] = _utc_now().astimezone(timezone.utc).isoformat()
        if title is not None:
            self._file.attrs["title"] = str(title)
        for key, value in (attrs or {}).items():
            self._file.attrs[key] = value
        self._channels: dict[str, ChannelWriter] = {}

    def __repr__(self) -> str:
        """Return a readable representation."""
        return f"HDF5SpectrumWriter({str(self.path)!r}, channels={sorted(self._channels)})"

    @property
    def channels(self) -> Mapping[str, ChannelWriter]:
        """The channel writers created so far."""
        return dict(self._channels)

    def add_channel(
        self,
        name: str,
        *,
        frequency: NDArray[np.floating],
        fullband: bool = False,
        center_frequency: float = 0.0,
        sample_rate: float = 0.0,
        attrs: Mapping[str, Any] | None = None,
    ) -> ChannelWriter:
        """Create a spectrum group and return its writer.

        Args:
            name: Channel name (``fullband`` or an arbitrary channel label).
            frequency: Absolute channel frequencies in hertz.
            fullband: Store the group at ``/fullband`` instead of
                ``/channels/<name>``.
            center_frequency: Reference frequency of the spectrum in hertz.
            sample_rate: Sample rate behind the spectrum, in samples per second.
            attrs: Extra attributes stored on the group.

        Returns:
            The writer for the new group.

        Raises:
            ValueError: If the channel already exists.
        """
        if name in self._channels:
            raise ValueError(f"channel {name!r} already exists in {self.path}")
        path = FULLBAND_NAME if fullband else f"{CHANNELS_GROUP}/{name}"
        group = self._file.require_group(path)
        group.attrs["kind"] = FULLBAND_NAME if fullband else "channel"
        group.attrs["name"] = name
        writer = ChannelWriter(
            group,
            frequency=frequency,
            lock=self._lock,
            center_frequency=center_frequency,
            sample_rate=sample_rate,
            attrs=attrs,
        )
        self._channels[name] = writer
        return writer

    def channel(self, name: str) -> ChannelWriter:
        """Return an existing channel writer.

        Args:
            name: Channel name.

        Returns:
            The writer.

        Raises:
            KeyError: If the channel does not exist.
        """
        try:
            return self._channels[name]
        except KeyError as exc:
            raise KeyError(f"no channel {name!r} in {self.path}") from exc

    def flush(self) -> None:
        """Flush pending writes to disk."""
        if not self._closed:
            with self._lock:
                self._file.flush()

    def close(self) -> None:
        """Flush and close the file; idempotent."""
        if self._closed:
            return
        for writer in self._channels.values():
            writer.finalize()
        self.flush()
        self._file.close()
        self._closed = True

    def __enter__(self) -> HDF5SpectrumWriter:
        """Return the writer itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the file on scope exit."""
        self.close()


def read_spectra_hdf5(
    path: str | Path,
    *,
    channels: Mapping[str, str] | None = None,
) -> dict[str, xr.Dataset]:
    """Load an HDF5 spectra file into xarray datasets.

    Args:
        path: HDF5 file written by :class:`HDF5SpectrumWriter`.
        channels: Optional mapping from a key in the returned dictionary to the
            group name to read (``"fullband"`` or a channel label); by default
            every group is read.

    Returns:
        Mapping from channel name to a ``power(time, frequency)`` dataset with
        ``time`` in seconds from the first row and an absolute ``timestamp``
        coordinate.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not an rfstream spectra file.
    """
    from ...analysis.schema import acquisition_attrs, spectrogram_dataset

    h5py = require_h5py()
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"spectra file not found: {resolved}")

    result: dict[str, xr.Dataset] = {}
    with h5py.File(resolved, "r") as handle:
        if handle.attrs.get("schema") != HDF5_SCHEMA:
            raise ValueError(f"not an rfstream spectra file: {resolved}")
        available = _group_paths(handle)
        requested = dict(channels) if channels else dict(available)
        for key, group_name in requested.items():
            if group_name not in handle:
                raise KeyError(f"no group {group_name!r} in {resolved}")
            result[key] = _group_to_dataset(
                handle[group_name], spectrogram_dataset, acquisition_attrs
            )
    return result


def _group_paths(handle: h5py.File) -> dict[str, str]:
    """Return a mapping of channel name to group path, full band first."""
    names: dict[str, str] = {}
    if FULLBAND_NAME in handle:
        names[FULLBAND_NAME] = FULLBAND_NAME
    if CHANNELS_GROUP in handle:
        for channel in sorted(handle[CHANNELS_GROUP]):
            names[channel] = f"{CHANNELS_GROUP}/{channel}"
    return names


def _group_to_dataset(
    group: h5py.Group,
    builder: Any,
    attrs_builder: Any,
) -> xr.Dataset:
    """Convert one HDF5 spectrum group into an xarray dataset."""
    frequency = np.asarray(group[FREQUENCY_DATASET][...], dtype=np.float64)
    power = np.asarray(group[POWER_DATASET][...], dtype=np.float64)
    timestamps = np.asarray(group[TIMESTAMP_DATASET][...], dtype=np.float64)
    n_spectra = np.asarray(group[N_SPECTRA_DATASET][...], dtype=np.int64)
    time = timestamps - timestamps[0] if timestamps.size else np.zeros(0, dtype=np.float64)
    attrs = attrs_builder(
        sample_rate=float(group.attrs.get("sample_rate", 0.0)),
        center_frequency=float(group.attrs.get("center_frequency", 0.0)),
        extra={
            key: _attr_to_python(group.attrs[key])
            for key in group.attrs
            if key not in {"center_frequency", "sample_rate"}
        },
    )
    return builder(
        power,
        time=time,
        frequency=frequency,
        n_spectra=n_spectra if n_spectra.size else None,
        timestamp=timestamps if timestamps.size else None,
        attrs=attrs,
    )


def _attr_to_python(value: Any) -> Any:
    """Convert an HDF5 attribute value to a plain Python object."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
