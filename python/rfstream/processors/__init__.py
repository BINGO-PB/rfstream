"""Processing backends driven by an rfstream client.

A processor is anything satisfying :class:`rfstream.core.Processor`, so
``RFClient.observe(processor=...)`` can hand a live acquisition to an FFT
spectrometer, to an external GNU Radio flow, or to user code.  This subpackage
holds the backends that need an optional dependency; the generic
:class:`~rfstream.analysis.spectrometer.Spectrometer` stays in ``analysis``.
"""

from __future__ import annotations

from .gnuradio import FlowResult, GNURadioProcessor, load_flow

__all__ = [
    "FlowResult",
    "GNURadioProcessor",
    "load_flow",
]
