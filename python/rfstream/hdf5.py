"""Compatibility shim: HDF5 spectra moved to ``infrastructure.storage``.

``from rfstream.hdf5 import HDF5SpectrumWriter, read_spectra_hdf5`` keeps working;
new code should import from :mod:`rfstream.infrastructure.storage.hdf5`.
"""

from __future__ import annotations

from .infrastructure.storage.hdf5 import (
    CHANNELS_GROUP,
    DATASETS,
    FREQUENCY_DATASET,
    FULLBAND_NAME,
    HDF5_SCHEMA,
    HDF5_SCHEMA_VERSION,
    N_SPECTRA_DATASET,
    POWER_DATASET,
    TIMESTAMP_DATASET,
    ChannelWriter,
    HDF5SpectrumWriter,
    read_spectra_hdf5,
    require_h5py,
)

__all__ = [
    "CHANNELS_GROUP",
    "DATASETS",
    "FREQUENCY_DATASET",
    "FULLBAND_NAME",
    "HDF5_SCHEMA",
    "HDF5_SCHEMA_VERSION",
    "N_SPECTRA_DATASET",
    "POWER_DATASET",
    "TIMESTAMP_DATASET",
    "ChannelWriter",
    "HDF5SpectrumWriter",
    "read_spectra_hdf5",
    "require_h5py",
]
