"""Compatibility shim: :class:`UDPStream` moved to ``infrastructure.backends``.

Kept so existing imports (``from rfstream.udp import UDPStream``) keep working;
new code should import from :mod:`rfstream.infrastructure.backends.udp`.
"""

from __future__ import annotations

from .infrastructure.backends.udp import (
    DEFAULT_DATA_PORT,
    DEFAULT_RCVBUF,
    MAX_DATAGRAM_BYTES,
    UDPStream,
)

__all__ = ["DEFAULT_DATA_PORT", "DEFAULT_RCVBUF", "MAX_DATAGRAM_BYTES", "UDPStream"]
