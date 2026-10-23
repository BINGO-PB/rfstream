"""Acquisition backends: one module per transport.

Each module exposes the sample source (a :class:`~rfstream.core.RFStream`) and,
where the backend has one, the ``RFClient`` adapter that drives it.
"""

from __future__ import annotations

from .fake import FakeBackend, FakeStream
from .file import FileStream
from .remote import RemoteBackend
from .udp import UDPStream
from .uhd import UHDBackend, UHDError, UHDStream, find_usrps

__all__ = [
    "FakeBackend",
    "FakeStream",
    "FileStream",
    "RemoteBackend",
    "UDPStream",
    "UHDBackend",
    "UHDError",
    "UHDStream",
    "find_usrps",
]
