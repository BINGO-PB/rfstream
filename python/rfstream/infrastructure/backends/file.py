"""File source: replay a recorded CU8 payload plus its JSON sidecar."""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from ...core import CU8, CU8_SAMPLE_BYTES, RFStream, StreamBlock
from ...observation import ObservationMetadata, data_path_for
from ...types import Hertz, SampleCount, SampleRate


class FileStream(RFStream):
    """Replay raw CU8 samples from disk.

    Args:
        path: Path to the payload, to the sidecar, or to either one without
            suffix; metadata is read from the ``.json`` sidecar sharing the stem.

    Raises:
        FileNotFoundError: If the payload or sidecar does not exist.
        ValueError: If the recorded format is not CU8.

    Example:
        >>> with FileStream("HI_001.cu8") as stream:
        ...     first = stream.read(65_536)
    """

    def __init__(self, path: str | Path) -> None:
        """Load the sidecar metadata and prepare replay."""
        self.path = data_path_for(path)
        self.metadata: ObservationMetadata = ObservationMetadata.from_path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"replay payload not found: {self.path}")
        if self.metadata.sample_format.upper() != CU8:
            raise ValueError(
                f"v1 FileStream supports CU8 only, got {self.metadata.sample_format!r}"
            )
        self.sample_rate: SampleRate = self.metadata.sample_rate
        self.center_frequency: Hertz = self.metadata.center_frequency
        self.sample_index: SampleCount = 0
        self._handle: BinaryIO | None = None

    def start(self) -> None:
        """Open the payload and rewind to the first sample."""
        self._handle = self.path.open("rb")
        self.sample_index = 0

    def stop(self) -> None:
        """Close the payload; idempotent."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def read(self, nsamples: SampleCount) -> StreamBlock:
        """Read the next block of samples.

        Args:
            nsamples: Nominal number of complex samples to read.

        Returns:
            A block with the samples available at the current position.

        Raises:
            RuntimeError: If the stream was not started.
            EOFError: If the end of the payload was reached.
        """
        if self._handle is None:
            raise RuntimeError("stream is not active")
        raw = self._handle.read(int(nsamples) * CU8_SAMPLE_BYTES)
        if not raw:
            raise EOFError
        if len(raw) % CU8_SAMPLE_BYTES:
            raw = raw[: len(raw) - (len(raw) % CU8_SAMPLE_BYTES)]
        payload: NDArray[np.uint8] = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2).copy()
        block = StreamBlock(
            samples=payload,
            sample_index=self.sample_index,
            sample_rate=self.sample_rate,
            center_frequency=self.center_frequency,
            metadata=self._block_metadata(),
        )
        self.sample_index += int(payload.shape[0])
        return block

    def _block_metadata(self) -> dict[str, Any]:
        """Describe the source of a block."""
        return {
            "source": "file",
            "format": CU8,
            "path": str(self.path),
            "observation_id": self.metadata.extra.get("observation_id"),
        }
