"""Run an external GNU Radio flow as an rfstream processor.

The instrument's DSP lives in a *flow*: a Python module — for example
``python/gnuflow/minicorneta.py`` — that splits the band, integrates spectra and
writes HDF5 with absolute timestamps.  This processor is the application-side
half: it loads the flow named by the caller, starts it, pushes whole CU8 blocks
into it as they are acquired, drains it and reads the result back.

Because the flow is a *parameter*, the same processor drives a real GNU Radio
flow, a different channelizer, or a test double — the contract is only what the
flow module has to expose:

* ``build_flow(output, **options)`` returns a ``gr.top_block``-like object;
* that object exposes ``start()``, ``push(samples)``, ``close_input()``,
  ``wait_processed(samples, *, timeout)``, ``close()`` and ``report()``.

Importing GNU Radio is the flow's business, not the processor's, so this module
and its tests work on a host without GNU Radio installed.

Example:
    >>> processor = GNURadioProcessor(
    ...     flow="python/gnuflow/minicorneta.py", output="spectra.h5"
    ... )
    >>> radio.observe(duration=30, processor=processor)
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from ..core import StreamBlock
from ..hdf5 import FULLBAND_NAME, read_spectra_hdf5
from ..types import SampleCount, Seconds

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

BUILD_FLOW: str = "build_flow"
"""Name of the factory a flow module must expose."""

SAMPLE_RATE_OPTIONS: tuple[str, ...] = ("samp_rate", "sample_rate", "fs")
"""Option names a flow may use to declare the sample rate it was built for.

When one of them, or ``center_frequency``, is present in ``options``, the value is
checked against the stream that is actually pushed in.  A flow whose frequency
axis was built for a different sample rate still produces a plausible-looking
HDF5 file, only with every frequency wrong; failing fast is worth more than the
convenience of guessing.
"""


@dataclass(frozen=True, slots=True)
class FlowResult:
    """What a flow run produced.

    Attributes:
        output: Path of the HDF5 file the flow wrote.
        channels: Spectrum datasets keyed by channel name (``fullband`` plus the
            channelizer outputs), empty when ``load_data`` was disabled.
        report: Free-form summary returned by the flow itself.
        samples: Complex samples pushed into the flow by this processor.
    """

    output: Path
    channels: Mapping[str, xr.Dataset] = field(default_factory=dict)
    report: Mapping[str, Any] = field(default_factory=dict)
    samples: SampleCount = 0

    def __getitem__(self, name: str) -> xr.Dataset:
        """Return one channel dataset by name.

        Args:
            name: Channel name, for example ``"fullband"`` or ``"ch1"``.

        Returns:
            The dataset written by the flow.

        Raises:
            KeyError: If the channel was not read back.
        """
        try:
            return self.channels[name]
        except KeyError as exc:
            raise KeyError(
                f"no channel {name!r} in {self.output}; available: {sorted(self.channels)}"
            ) from exc

    @property
    def fullband(self) -> xr.Dataset:
        """The full-band spectrum dataset."""
        return self[FULLBAND_NAME]

    @property
    def names(self) -> list[str]:
        """Names of the channels that were read back."""
        return sorted(self.channels)


def load_flow(flow: str | Path) -> ModuleType:
    """Import a flow module from a path or from an importable module name.

    Args:
        flow: Path to a ``*.py`` flow module (as in
            ``"python/gnuflow/minicorneta.py"``) or a dotted module name.

    Returns:
        The imported module.

    Raises:
        FileNotFoundError: If a path was given and does not exist.
        ImportError: If the module cannot be imported, typically because GNU
            Radio is missing.
        TypeError: If the module does not expose ``build_flow``.
    """
    text = str(flow)
    candidate = Path(text)
    try:
        if candidate.suffix == ".py" or candidate.is_file():
            if not candidate.is_file():
                raise FileNotFoundError(f"flow module not found: {candidate}")
            name = f"rfstream_flow_{candidate.stem}"
            spec = importlib.util.spec_from_file_location(name, candidate)
            if spec is None or spec.loader is None:  # pragma: no cover - defensive
                raise ImportError(f"cannot load flow module: {candidate}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(text)
    except ImportError as exc:
        raise ImportError(
            f"cannot load flow {text!r}: {exc}. A GNU Radio flow needs gnuradio and h5py, "
            "and its interpreter must be the one GNU Radio was built for"
        ) from exc

    if not hasattr(module, BUILD_FLOW):
        raise TypeError(f"flow module {text!r} does not expose {BUILD_FLOW}()")
    return module


@dataclass(slots=True)
class GNURadioProcessor:
    """Drive a GNU Radio flow built from ``flow``.

    Args:
        flow: Path to (or module name of) the flow to run, for example
            ``"python/gnuflow/minicorneta.py"``.
        output: Destination HDF5 file.
        options: Extra keyword arguments forwarded to the flow's
            ``build_flow``.
        duration: Run time in seconds when the flow has its own source; ignored
            when samples are pushed in.
        drain_timeout: Seconds to wait for the flow to consume everything that
            was pushed.
        load_data: Read the HDF5 result back into xarray datasets.
        title: Description stored by the flow; defaults to the observation name.

    Raises:
        ValueError: If ``flow`` or ``output`` is empty.

    Example:
        >>> processor = GNURadioProcessor("python/gnuflow/minicorneta.py", "hi.h5")
        >>> result = processor.process(blocks)
        >>> result.fullband.power.dims
        ('time', 'frequency')
    """

    flow: str | Path
    output: str | Path
    options: Mapping[str, Any] = field(default_factory=dict)
    duration: Seconds | None = None
    drain_timeout: Seconds = 60.0
    load_data: bool = True
    title: str | None = None

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if not str(self.flow):
            raise ValueError("GNURadioProcessor needs a flow=")
        if not str(self.output):
            raise ValueError("GNURadioProcessor needs an output=")

    def process(
        self,
        source: Iterable[StreamBlock] | None = None,
        *,
        observation_id: str | None = None,
        progress: Any = None,
    ) -> FlowResult:
        """Run the flow, optionally feeding it a stream of blocks.

        Args:
            source: Blocks to push into the flow.  When ``None`` the flow runs on
                its own source for ``duration`` seconds.
            observation_id: Recorded as the flow title and stored on the result.
            progress: Optional callback invoked with every pushed block.

        Returns:
            The flow result, with the HDF5 spectra read back when
            ``load_data`` is true.

        Raises:
            ImportError: If the flow cannot be loaded.
            ValueError: If no source is given and no ``duration`` was set.
            TimeoutError: If the flow does not drain within ``drain_timeout``.
        """
        module = load_flow(self.flow)
        options = dict(self.options)
        options.setdefault("title", observation_id or self.title)
        expected_rate = next(
            (options[name] for name in SAMPLE_RATE_OPTIONS if name in options), None
        )
        expected_center = options.get("center_frequency")
        built = module.build_flow(self.output, **options)

        pushed: SampleCount = 0
        try:
            built.start()
            if source is None:
                if self.duration is None:
                    raise ValueError(
                        "this flow is not fed from outside: pass a source or set duration="
                    )
                time.sleep(self.duration)
            else:
                for block in source:
                    if pushed == 0:
                        _check_geometry(block, expected_rate, expected_center, self.flow)
                    built.push(block.samples)
                    pushed += block.nsamples
                    if progress is not None:
                        progress(block)
                built.close_input()
                if not built.wait_processed(pushed, timeout=self.drain_timeout):
                    raise TimeoutError(
                        f"flow {self.flow!r} did not drain {pushed} samples within "
                        f"{self.drain_timeout}s"
                    )
        finally:
            built.close()

        channels: Mapping[str, xr.Dataset] = {}
        if self.load_data:
            channels = read_spectra_hdf5(self.output)
        return FlowResult(
            output=Path(self.output),
            channels=channels,
            report=dict(built.report()),
            samples=pushed,
        )

    def __call__(
        self,
        source: Iterable[StreamBlock] | None = None,
        *,
        observation_id: str | None = None,
        progress: Any = None,
    ) -> FlowResult:
        """Alias of :meth:`process`, so the processor can be used as a callback."""
        return self.process(source, observation_id=observation_id, progress=progress)


def _check_geometry(
    block: StreamBlock,
    expected_rate: Any,
    expected_center: Any,
    flow: str | Path,
) -> None:
    """Fail when the stream geometry differs from the one the flow was built for.

    Args:
        block: First block of the acquisition.
        expected_rate: Sample rate declared in the flow options, if any.
        expected_center: Centre frequency declared in the flow options, if any.
        flow: Flow identifier, used in the error message.

    Raises:
        ValueError: If a declared value does not match the incoming stream.
    """
    if expected_rate is not None and not math.isclose(
        float(block.sample_rate), float(expected_rate), rel_tol=1e-9
    ):
        raise ValueError(
            f"flow {str(flow)!r} was built for {float(expected_rate):g} Sa/s but the stream "
            f"runs at {block.sample_rate:g} Sa/s; pass the stream's rate in the flow options"
        )
    if expected_center is not None and not math.isclose(
        float(block.center_frequency), float(expected_center), rel_tol=1e-9
    ):
        raise ValueError(
            f"flow {str(flow)!r} was built for a centre of {float(expected_center):g} Hz but "
            f"the stream is centred at {block.center_frequency:g} Hz"
        )
