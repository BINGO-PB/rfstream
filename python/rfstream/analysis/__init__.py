"""Scientific processing layers: CU8 decoding, FFT integration, baseline, xarray.

Everything in this subpackage consumes and produces the documented data model
(:mod:`rfstream.analysis.schema`) and never touches acquisition internals or
plotting.
"""

from __future__ import annotations

from .bandpass import (
    DEFAULT_BANDPASS_LEVEL,
    DEFAULT_BANDPASS_REFERENCE,
    DEFAULT_BANDPASS_WINDOW,
    BandpassReference,
    bandpass_range,
    bandpass_response,
    bandpass_window,
)
from .baseline import (
    DEFAULT_ARPLS_ITERATIONS,
    DEFAULT_ARPLS_LAMBDA,
    DEFAULT_ARPLS_RATIO,
    DEFAULT_MEDIAN_WINDOW,
    BaselineMethod,
    ReferenceLike,
    arpls_baseline,
    channel_mask,
    hot_cold_calibration,
    median_filter,
    remove_baseline,
)
from .cu8 import (
    CI16_FULL_SCALE,
    CU8_MIDPOINT,
    ci16_to_complex,
    cu8_to_complex,
    samples_to_complex,
)
from .integration import (
    IntegrationAccumulator,
    IntegrationRow,
    spectra_per_row,
)
from .live import DEFAULT_BLOCK_SAMPLES, IntegratedSpectrum, IQIntegrator
from .rfi import (
    DEFAULT_PEAK_ITERATIONS,
    DEFAULT_PEAK_THRESHOLD,
    DEFAULT_PEAK_WINDOW,
    remove_peaks,
)
from .schema import (
    TEMPERATURE_VAR,
    TIMESTAMP_COORD,
    AnalysisProgress,
    spectrogram_dataset,
    spectrum_dataset,
)
from .spectrometer import (
    Spectrometer,
    SpectrumSource,
    available_windows,
)

__all__ = [
    "CI16_FULL_SCALE",
    "CU8_MIDPOINT",
    "DEFAULT_ARPLS_ITERATIONS",
    "DEFAULT_ARPLS_LAMBDA",
    "DEFAULT_ARPLS_RATIO",
    "DEFAULT_BANDPASS_LEVEL",
    "DEFAULT_BANDPASS_REFERENCE",
    "DEFAULT_BANDPASS_WINDOW",
    "DEFAULT_BLOCK_SAMPLES",
    "DEFAULT_MEDIAN_WINDOW",
    "DEFAULT_PEAK_ITERATIONS",
    "DEFAULT_PEAK_THRESHOLD",
    "DEFAULT_PEAK_WINDOW",
    "TEMPERATURE_VAR",
    "TIMESTAMP_COORD",
    "AnalysisProgress",
    "BandpassReference",
    "BaselineMethod",
    "IQIntegrator",
    "IntegratedSpectrum",
    "IntegrationAccumulator",
    "IntegrationRow",
    "ReferenceLike",
    "Spectrometer",
    "SpectrumSource",
    "arpls_baseline",
    "available_windows",
    "bandpass_range",
    "bandpass_response",
    "bandpass_window",
    "channel_mask",
    "ci16_to_complex",
    "cu8_to_complex",
    "hot_cold_calibration",
    "median_filter",
    "remove_baseline",
    "remove_peaks",
    "samples_to_complex",
    "spectra_per_row",
    "spectrogram_dataset",
    "spectrum_dataset",
]
