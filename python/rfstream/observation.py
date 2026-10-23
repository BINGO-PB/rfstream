"""Compatibility shim: the observation model and the recorder moved.

* model  -> :mod:`rfstream.domain.observations`
* writer -> :mod:`rfstream.infrastructure.storage.recorder`

``from rfstream.observation import Observation, Recorder`` keeps working.
"""

from __future__ import annotations

from .domain.observations import (
    DATA_SUFFIX,
    DEFAULT_BLOCK_SAMPLES,
    METADATA_SUFFIX,
    OBSERVATION_SCHEMA,
    OBSERVATION_SCHEMA_VERSION,
    Observation,
    ObservationMetadata,
    ObservationProgress,
    data_path_for,
    metadata_path_for,
    utc_now,
)
from .infrastructure.storage.recorder import Recorder

__all__ = [
    "DATA_SUFFIX",
    "DEFAULT_BLOCK_SAMPLES",
    "METADATA_SUFFIX",
    "OBSERVATION_SCHEMA",
    "OBSERVATION_SCHEMA_VERSION",
    "Observation",
    "ObservationMetadata",
    "ObservationProgress",
    "Recorder",
    "data_path_for",
    "metadata_path_for",
    "utc_now",
]
