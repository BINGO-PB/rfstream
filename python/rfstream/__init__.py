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
from .core import (
    BUILTIN_PROCESSOR,
    CI16,
    CU8,
    Processor,
    RFStream,
    StreamBlock,
)
from .device import RFDevice
from .discovery import (
    Credentials,
    DiscoveredSource,
    DiscoveryConfig,
    DiscoveryError,
    HostInspection,
    HostProbe,
    UhdDevice,
    clear_cache,
    describe,
    discover_sources,
    discover_uhd,
    inspect_host,
    iter_hosts,
    local_ipv4_addresses,
    local_subnets,
    parse_inspection,
    parse_uhd_output,
    probe_control_plane,
    scan_hosts,
    sweep,
)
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
    "CI16",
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
    "Credentials",
    "DiscoveredSource",
    "DiscoveryConfig",
    "DiscoveryError",
    "DuplicateObservationError",
    "FakeServer",
    "FakeStream",
    "FileStream",
    "FlowResult",
    "GNURadioProcessor",
    "HDF5SpectrumWriter",
    "HostInspection",
    "HostProbe",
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
    "UhdDevice",
    "UnknownObservationError",
    "XArrayReader",
    "__version__",
    "clear_cache",
    "configure_logging",
    "default_campaign_name",
    "default_stages",
    "describe",
    "discover_sources",
    "discover_uhd",
    "get_logger",
    "inspect_host",
    "inspect_product",
    "inspect_session",
    "iter_hosts",
    "load_flow",
    "local_ipv4_addresses",
    "local_subnets",
    "parse_inspection",
    "parse_uhd_output",
    "probe_control_plane",
    "read_spectra_hdf5",
    "retry",
    "scan_hosts",
    "sweep",
    "timestamp_slug",
    "unique_path",
    "utc_now",
    "validate_name",
]
