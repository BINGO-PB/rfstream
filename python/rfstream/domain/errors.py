"""Errors of the client domain.

They live here rather than in :mod:`rfstream.client` because the backends raise
them: an adapter that imported the use case to get its exception class would
invert the dependency direction.
"""

from __future__ import annotations


class RFClientError(RuntimeError):
    """Base class for client failures."""


class RFClientStateError(RFClientError):
    """Raised when a call is not allowed in the current lifecycle state."""
