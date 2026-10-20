"""rfstream: minimal CU8 RF acquisition, recording and HI analysis stack.

The package is layered so that each stage only knows the contract of the one
below it::

    interaction      Jupyter / HoloViews / applications
    science          analysis + astronomy (xarray in, xarray out)
    client           RFClient / RFStream / Observation + Recorder
    acquisition      rfstreamd / FakeServer (CU8 over UDP)

Importing this package only requires numpy.  xarray, HoloViews and astropy live
behind the ``xarray``, ``viz`` and ``astro`` extras and are imported lazily.
"""

from __future__ import annotations

from ._version import __version__
from .campaign import (
    CalibrationCampaign,
    CampaignReport,
    CampaignStage,
    ChannelProduct,
    StageProgress,
    StageResult,
    default_campaign_name,
    default_stages,
    inspect_product,
)
from .catalog import (
    CatalogEntry,
    CatalogError,
    DuplicateObservationError,
    ObservationCatalog,
    UnknownObservationError,
    validate_name,
)
from .client import ClientState, RFClient, RFClientError, RFClientStateError, RFStatus
from .config import ConfigError, RuntimeConfig, timestamp_slug, unique_path
from .control import RFControlClient, RFControlError
from .core import BUILTIN_PROCESSOR, CU8, Processor, RFStream, StreamBlock
from .device import RFDevice
from .domain.observations import (
    Observation,
    ObservationMetadata,
    ObservationProgress,
    utc_now,
)
from .fakeserver import FakeServer
from .infrastructure.backends.fake import FakeStream
from .infrastructure.backends.file import FileStream
from .infrastructure.backends.udp import UDPStream
from .infrastructure.storage.hdf5 import HDF5SpectrumWriter, read_spectra_hdf5
from .infrastructure.storage.recorder import Recorder
from .logs import JsonFormatter, configure_logging, get_logger
from .processors import FlowResult, GNURadioProcessor, load_flow
from .protocol import HEADER_SIZE, PacketHeader
from .recovery import (
    RecoveryError,
    RestartPolicy,
    SessionInspection,
    SessionJournal,
    inspect_session,
    retry,
)
from .service import (
    ObservationEvent,
    ObservationService,
    ObservationSettings,
)
from .xarray import XArrayReader

__all__ = [
    "BUILTIN_PROCESSOR",
    "CU8",
    "HEADER_SIZE",
    "CalibrationCampaign",
    "CampaignReport",
    "CampaignStage",
    "CatalogEntry",
    "CatalogError",
    "ChannelProduct",
    "ClientState",
    "ConfigError",
    "DuplicateObservationError",
    "FakeServer",
    "FakeStream",
    "FileStream",
    "FlowResult",
    "GNURadioProcessor",
    "HDF5SpectrumWriter",
    "JsonFormatter",
    "Observation",
    "ObservationCatalog",
    "ObservationEvent",
    "ObservationMetadata",
    "ObservationProgress",
    "ObservationService",
    "ObservationSettings",
    "PacketHeader",
    "Processor",
    "RFClient",
    "RFClientError",
    "RFClientStateError",
    "RFControlClient",
    "RFControlError",
    "RFDevice",
    "RFStatus",
    "RFStream",
    "Recorder",
    "RecoveryError",
    "RestartPolicy",
    "RuntimeConfig",
    "SessionInspection",
    "SessionJournal",
    "StageProgress",
    "StageResult",
    "StreamBlock",
    "UDPStream",
    "UnknownObservationError",
    "XArrayReader",
    "__version__",
    "configure_logging",
    "default_campaign_name",
    "default_stages",
    "get_logger",
    "inspect_product",
    "inspect_session",
    "load_flow",
    "read_spectra_hdf5",
    "retry",
    "timestamp_slug",
    "unique_path",
    "utc_now",
    "validate_name",
]
