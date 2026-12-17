"""Core acquisition contracts shared by every rfstream source and processor.

This module is the frozen boundary between layers: acquisition produces
:class:`StreamBlock` objects, and every processing stage consumes them.  No DSP,
calibration or astronomical semantics belong here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

from .types import ByteCount, Hertz, SampleCount, SampleRate, Seconds

if TYPE_CHECKING:  # pragma: no cover - import cycle guard for type checkers only
    from collections.abc import Iterable, Iterator

SampleFormat: TypeAlias = Literal["CU8", "CI16"]
"""Supported sample formats.

``CU8`` is the wire format of the daemon (unsigned 8-bit, what an RTL-SDR
produces).  ``CI16`` carries signed 16-bit ``I, Q`` pairs and is what a USRP
needs: casting its ``fc32`` samples down to 8 bits throws away everything but
the two strongest bits of a quiet input, and the resulting white quantisation
noise flattens the integrated spectrum.
"""

CU8: Final[SampleFormat] = "CU8"
"""Native RTL-SDR format: unsigned 8-bit interleaved ``I, Q`` pairs."""

CU8_SAMPLE_BYTES: Final[ByteCount] = 2
"""Bytes per complex sample in the CU8 format."""

CI16: Final[SampleFormat] = "CI16"
"""Signed 16-bit interleaved ``I, Q`` pairs, as the USRP delivers them."""

CI16_SAMPLE_BYTES: Final[ByteCount] = 4
"""Bytes per complex sample in the CI16 format."""

SAMPLE_BYTES: Final[dict[str, ByteCount]] = {CU8: CU8_SAMPLE_BYTES, CI16: CI16_SAMPLE_BYTES}
"""Bytes per complex sample, keyed by format."""


@dataclass(frozen=True, slots=True)
class StreamBlock:
    """One contiguous, gap-free block of raw acquisition samples.

    Attributes:
        samples: Array of shape ``(N, 2)`` holding ``(I, Q)`` pairs, either
            ``uint8`` (CU8, the daemon) or ``int16`` (CI16, a USRP).
        sample_index: Index of the first complex sample in the block, counted
            from the start of the stream.
        sample_rate: Complex sample rate of the block in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        sequence: First packet sequence number contained in the block, when the
            source is packet based.
        lost_packets: Number of packets detected missing while assembling this
            block.
        metadata: Free-form, source-specific annotations.  Never used by the
            scientific layers to derive physics.
    """

    samples: NDArray[np.uint8] | NDArray[np.int16]
    sample_index: SampleCount
    sample_rate: SampleRate
    center_frequency: Hertz
    sequence: int | None = None
    lost_packets: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the structural contract of a block."""
        if self.samples.ndim != 2 or self.samples.shape[1] != 2:
            raise ValueError(f"samples must have shape (N, 2), got {self.samples.shape}")
        if self.samples.dtype not in (np.uint8, np.int16):
            raise ValueError(
                f"samples must be uint8 (CU8) or int16 (CI16), got {self.samples.dtype}"
            )
        if self.sample_index < 0:
            raise ValueError(f"sample_index must be non-negative, got {self.sample_index}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.lost_packets < 0:
            raise ValueError(f"lost_packets must be non-negative, got {self.lost_packets}")

    @property
    def nsamples(self) -> SampleCount:
        """Number of complex samples in the block."""
        return int(self.samples.shape[0])

    @property
    def format(self) -> SampleFormat:
        """Sample format carried by this block."""
        return CI16 if self.samples.dtype == np.int16 else CU8

    @property
    def nbytes(self) -> int:
        """Payload size of the block in bytes."""
        return int(self.samples.nbytes)

    @property
    def duration(self) -> Seconds:
        """Duration covered by the block in seconds."""
        return self.nsamples / self.sample_rate

    @property
    def time_offset(self) -> Seconds:
        """Time of the first sample relative to the stream origin, in seconds."""
        return self.sample_index / self.sample_rate

    @property
    def sample_format(self) -> SampleFormat:
        """Sample format of the payload, derived from the dtype."""
        return self.format

    @property
    def last_sample_index(self) -> SampleCount:
        """Index of the last complex sample in the block."""
        return self.sample_index + self.nsamples - 1


class RFStream(ABC):
    """A startable and stoppable source of :class:`StreamBlock` chunks.

    Implementations must raise :class:`EOFError` from :meth:`read` when a finite
    source is exhausted, and :class:`RuntimeError` when used outside the
    ``start()``/``stop()`` window.
    """

    sample_rate: SampleRate
    center_frequency: Hertz

    @abstractmethod
    def start(self) -> None:
        """Acquire resources and begin producing samples."""

    @abstractmethod
    def stop(self) -> None:
        """Release resources and stop producing samples."""

    @abstractmethod
    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Return a block containing at least ``nsamples`` complex samples."""

    def iter_blocks(self, block_samples: SampleCount = 262_144) -> Iterator[StreamBlock]:
        """Yield blocks of the requested size until the source is exhausted.

        Args:
            block_samples: Nominal number of complex samples per yielded block.

        Yields:
            Consecutive blocks from the underlying source.
        """
        if block_samples <= 0:
            raise ValueError(f"block_samples must be positive, got {block_samples}")
        while True:
            try:
                yield self.read(block_samples)
            except EOFError:
                return

    def __enter__(self) -> RFStream:
        """Start the stream and return it."""
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop the stream."""
        self.stop()


BUILTIN_PROCESSOR: Final[str] = "built-in"
"""Name of the processor that reproduces the plain raw-recording behaviour."""


@runtime_checkable
class Processor(Protocol):
    """Turn a live stream of acquisition blocks into a product.

    This is the seam that lets an :class:`~rfstream.client.RFClient` hand an
    acquisition to something other than the built-in raw recorder — an FFT
    spectrometer, a GNU Radio flow, or a user object.  A processor is given an
    iterator that yields the blocks already bounded to the requested duration
    and returns whatever product it is responsible for.

    Implementations must accept a finite iterable of :class:`StreamBlock` and
    must not assume any acquisition internals beyond the block contract.
    ``rfstream.analysis.spectrometer.Spectrometer`` satisfies this protocol.

    Example:
        >>> radio.observe(duration=1.0, processor=Spectrometer(nfft=1024))
        <xarray.Dataset>
    """

    def process(
        self,
        source: Iterable[StreamBlock],
        *,
        observation_id: str | None = None,
        progress: Any = None,
    ) -> Any:
        """Consume blocks from ``source`` and return the processed product."""
        ...
