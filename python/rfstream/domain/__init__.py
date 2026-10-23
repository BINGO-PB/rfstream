"""Domain contracts: the vocabulary the rest of the package agrees on.

Modules here describe *what* the stack does — the sample block, the stream, the
observation, the backend contract, the retry policy — and never *how* it is
transported or stored.  The dependency rule is one-way::

    domain          <- infrastructure        (adapters implement domain contracts)
    domain          <- application           (use cases orchestrate both)

Nothing in this package may import :mod:`rfstream.infrastructure` or
:mod:`rfstream.application`; ``tests/test_architecture.py`` enforces it.
"""

from __future__ import annotations

from .backends import Backend
from .defaults import (
    DEFAULT_CENTER_FREQUENCY,
    DEFAULT_CONTROL_PORT,
    DEFAULT_DATA_PORT,
    DEFAULT_FAKE_SIGNAL_FREQUENCY,
    DEFAULT_GAIN,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TIMEOUT,
)
from .errors import RFClientError, RFClientStateError
from .session import RestartPolicy, SessionInspection, retry

__all__ = [
    "DEFAULT_CENTER_FREQUENCY",
    "DEFAULT_CONTROL_PORT",
    "DEFAULT_DATA_PORT",
    "DEFAULT_FAKE_SIGNAL_FREQUENCY",
    "DEFAULT_GAIN",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_TIMEOUT",
    "Backend",
    "RFClientError",
    "RFClientStateError",
    "RestartPolicy",
    "SessionInspection",
    "retry",
]
