"""Optional adapter from raw CU8 blocks to xarray.

This module maps transport blocks to the xarray contract without applying any
DSP: the dataset carries ``i`` and ``q`` along a ``time`` dimension plus the
acquisition attributes needed to build scientific coordinates later.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import numpy as np

from .core import CU8, RFStream, StreamBlock
from .types import SampleCount

if TYPE_CHECKING:  # pragma: no cover - typing only
    import xarray as xr

FORMAT_ATTR: Final[str] = "format"
"""Name of the attribute describing the sample format."""


def block_to_dataset(block: StreamBlock) -> xr.Dataset:
    """Convert a :class:`~rfstream.core.StreamBlock` to an xarray dataset.

    Args:
        block: Raw CU8 block to convert.

    Returns:
        Dataset with dimension ``time``, variables ``i`` and ``q``, an integer
        ``sample`` coordinate and acquisition attributes.

    Raises:
        ImportError: If the optional ``xarray`` dependency is missing.
    """
    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise ImportError("this adapter requires: pip install rfstream[xarray]") from exc

    indices = block.sample_index + np.arange(block.nsamples, dtype=np.int64)
    seconds = indices.astype(np.float64) / block.sample_rate
    dataset = xr.Dataset(
        data_vars={
            "i": ("time", block.samples[:, 0]),
            "q": ("time", block.samples[:, 1]),
        },
        coords={"time": ("time", seconds), "sample": ("time", indices)},
        attrs={
            "sample_rate": block.sample_rate,
            "center_frequency": block.center_frequency,
            FORMAT_ATTR: CU8,
            "sample_index": block.sample_index,
            "sequence": block.sequence if block.sequence is not None else -1,
            "lost_packets": block.lost_packets,
            **dict(block.metadata),
        },
    )
    dataset.time.attrs["units"] = "s from stream origin"
    return dataset


class XArrayReader:
    """Thin wrapper turning a stream into a sequence of datasets.

    Args:
        stream: Any object implementing :class:`~rfstream.core.RFStream`.

    Example:
        >>> reader = XArrayReader(stream)
        >>> dataset = reader.read(1024)
    """

    def __init__(self, stream: RFStream) -> None:
        """Wrap an existing stream."""
        self.stream = stream

    def read(self, nsamples: SampleCount) -> xr.Dataset:
        """Read one block and convert it to a dataset.

        Args:
            nsamples: Nominal number of complex samples to read.

        Returns:
            The converted block.
        """
        return block_to_dataset(self.stream.read(nsamples))

    def attributes(self) -> dict[str, Any]:
        """Return the acquisition attributes of the underlying stream."""
        return {
            "sample_rate": self.stream.sample_rate,
            "center_frequency": self.stream.center_frequency,
            FORMAT_ATTR: CU8,
        }
