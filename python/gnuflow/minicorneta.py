#!/usr/bin/env python3
"""Headless PFB channelizer flow for the MiniCorneta receiver.

This is the processing half of the instrument.  It splits the band with a
critically sampled polyphase filter bank, integrates a power spectrum for the
full band and for every channel, and appends the rows to HDF5 together with
absolute UTC timestamps and their frequency axes.  There is no Qt dependency, so
the flow runs in the background on a headless appliance and is controlled from
the outside:

* by a script (see :func:`run_flow` and the command line interface), or
* by the application through
  :class:`rfstream.processors.gnuradio.GNURadioProcessor`, which builds the flow,
  pushes acquired samples into it and reads the HDF5 result back.

Signal path::

    source ──┬─► SpectrumSink("fullband")                → /fullband
             └─► PFB channelizer ─► SpectrumSink("ch<i>") → /channels/ch<i>

Sources (``source=``):

``noise``
    Gaussian noise behind a throttle.  Runs with no hardware, which makes it the
    self-test default.
``file``
    A recorded CU8 file, streamed through the feeder at real time so the
    timestamps stay meaningful.
``feeder``
    Samples pushed from Python with :meth:`MiniCornetaFlow.push`; this is how a
    live acquisition feeds the flow.

The on-disk format is owned by :mod:`rfstream.hdf5`; nothing here invents its own
schema.
"""

from __future__ import annotations

import argparse
import queue
import signal
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from gnuradio import analog, blocks, gr
from gnuradio.fft import window as gr_window
from gnuradio.filter import firdes, pfb
from numpy.typing import NDArray

from rfstream.analysis.cu8 import cu8_to_complex
from rfstream.analysis.live import IQIntegrator
from rfstream.hdf5 import FULLBAND_NAME, ChannelWriter, HDF5SpectrumWriter

SAMPLE_RATE: Final[float] = 2.0e6
"""Default complex sample rate in samples per second."""

CENTER_FREQUENCY: Final[float] = 1_420_405_751.0
"""Default tuner centre frequency in hertz (redshifted HI)."""

NUM_CHANNELS: Final[int] = 5
"""Default number of critically sampled channelizer outputs."""

CHANNEL_FFT_SIZE: Final[int] = 1024
"""Default FFT length of a channelized spectrum."""

FULLBAND_FFT_SIZE: Final[int] = 4096
"""Default FFT length of the full-band spectrum."""

INTEGRATION: Final[float] = 1.0
"""Default integration time per row, in seconds."""

TRANSITION_FRACTION: Final[float] = 0.20
"""Default filter transition width as a fraction of the channel bandwidth."""

FILE_BLOCK_SAMPLES: Final[int] = 65_536
"""Default number of complex samples used when streaming a file."""

QUEUE_BLOCKS: Final[int] = 64
"""Default depth of the feeder queue, in blocks."""

SOURCES: Final[tuple[str, ...]] = ("noise", "file", "feeder")
"""Accepted ``source=`` values."""


class SampleFeeder(gr.sync_block):
    """Complex source block fed from Python.

    Samples pushed with :meth:`push` are converted from the native CU8 transport
    representation and handed to the flow.  :meth:`close_input` marks the end of
    the stream, which lets a caller drain the flow and stop it deterministically
    instead of guessing a grace period.
    """

    def __init__(self, *, max_blocks: int = QUEUE_BLOCKS, poll_interval: float = 0.05) -> None:
        """Create the feeder.

        Args:
            max_blocks: Maximum number of queued blocks before :meth:`push`
                blocks, providing backpressure against a fast producer.
            poll_interval: Seconds ``work`` waits for new samples before
                returning to GNU Radio.
        """
        gr.sync_block.__init__(
            self,
            name="sample_feeder",
            in_sig=None,
            out_sig=[np.complex64],
        )
        self._queue: queue.Queue[NDArray[np.complex64] | None] = queue.Queue(maxsize=max_blocks)
        self._pending = np.empty(0, dtype=np.complex64)
        self._offset = 0
        self._poll_interval = float(poll_interval)
        self._closed = False
        self._blocks_pushed = 0
        self._samples_pushed = 0

    @property
    def blocks_pushed(self) -> int:
        """Number of blocks accepted by :meth:`push`."""
        return self._blocks_pushed

    @property
    def samples_pushed(self) -> int:
        """Total complex samples accepted by :meth:`push`."""
        return self._samples_pushed

    @property
    def closed(self) -> bool:
        """Whether the end of the stream has been signalled."""
        return self._closed

    def push(self, samples: NDArray[np.uint8]) -> None:
        """Queue CU8 samples.

        Args:
            samples: Array of shape ``(N, 2)`` and dtype ``uint8``.

        Raises:
            RuntimeError: If the stream was already closed.
        """
        if self._closed:
            raise RuntimeError("the feeder input is closed")
        self._queue.put(cu8_to_complex(samples))
        self._blocks_pushed += 1
        self._samples_pushed += int(samples.shape[0])

    def close_input(self) -> None:
        """Signal the end of the sample stream; idempotent."""
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._queue.put(None)

    def work(self, _input_items: Sequence[Any], output_items: Sequence[NDArray[Any]]) -> int:
        """Fill the output buffer with the next queued block.

        Args:
            _input_items: Unused; the block has no input.
            output_items: Output buffers; a single complex64 vector.

        Returns:
            Number of complex samples produced.
        """
        out = output_items[0]
        if self._offset >= self._pending.size:
            try:
                block = self._queue.get(timeout=self._poll_interval)
            except queue.Empty:
                return 0
            if block is None:
                return 0
            self._pending = block
            self._offset = 0
        count = min(int(out.size), int(self._pending.size - self._offset))
        out[:count] = self._pending[self._offset : self._offset + count]
        self._offset += count
        return count


class SpectrumSink(gr.sync_block):
    """Integrate a complex stream and append the rows to one HDF5 channel."""

    def __init__(self, writer: ChannelWriter, integrator: IQIntegrator) -> None:
        """Create the sink.

        Args:
            writer: :class:`rfstream.hdf5.ChannelWriter` receiving the rows.
            integrator: Configured :class:`~rfstream.analysis.live.IQIntegrator`.
        """
        gr.sync_block.__init__(
            self,
            name=f"spectrum_sink_{writer.name}",
            in_sig=[np.complex64],
            out_sig=None,
        )
        self._writer = writer
        self._integrator = integrator
        self._rows = 0

    @property
    def channel_name(self) -> str:
        """Name of the HDF5 channel this sink fills."""
        return str(self._writer.name)

    @property
    def rows(self) -> int:
        """Rows appended so far."""
        return self._rows

    @property
    def samples_seen(self) -> int:
        """Complex samples consumed so far."""
        return self._integrator.samples_seen

    def work(self, input_items: Sequence[NDArray[Any]], _output_items: Sequence[Any]) -> int:
        """Integrate the incoming samples and append any completed row.

        Args:
            input_items: Input buffers; a single complex64 vector.
            _output_items: Unused; the block has no output.

        Returns:
            Number of input samples consumed.
        """
        data = input_items[0]
        for row in self._integrator.push(data):
            self._append(row)
        return int(data.size)

    def finalize(self) -> None:
        """Append the partially filled row, if any.

        Must be called after the flow has stopped, so no other thread writes to
        the file concurrently.
        """
        row = self._integrator.flush()
        if row is not None:
            self._append(row)

    def _append(self, row: Any) -> None:
        """Write one integrated row to the HDF5 channel."""
        self._writer.append(row.power, timestamp=row.timestamp, n_spectra=row.n_spectra)
        self._rows += 1


class MiniCornetaFlow(gr.top_block):
    """Headless PFB channelizer flow writing spectra to HDF5.

    Args:
        output: Destination ``*.h5`` file.
        samp_rate: Complex sample rate in samples per second.
        center_frequency: Tuner centre frequency in hertz.
        num_chans: Number of critically sampled channelizer outputs.
        channel_fft_size: FFT length of each channelized spectrum.
        fullband_fft_size: FFT length of the full-band spectrum.
        integration: Integration time per row, in seconds.
        window: FFT window name, see
            :func:`rfstream.analysis.windows.available_windows`.
        source: ``"noise"``, ``"file"`` or ``"feeder"``.
        seed: Noise source seed, for a reproducible self-test.
        input_file: CU8 file used when ``source="file"``.
        realtime: Pace a file source at real time so timestamps are meaningful.
        overwrite: Truncate an existing output file.
        title: Optional description stored in the HDF5 root attributes.

    Raises:
        ValueError: If the configuration is inconsistent.
    """

    def __init__(
        self,
        output: str | Path,
        *,
        samp_rate: float = SAMPLE_RATE,
        center_frequency: float = CENTER_FREQUENCY,
        num_chans: int = NUM_CHANNELS,
        channel_fft_size: int = CHANNEL_FFT_SIZE,
        fullband_fft_size: int = FULLBAND_FFT_SIZE,
        integration: float = INTEGRATION,
        window: str = "hann",
        source: str = "noise",
        seed: int = 0,
        input_file: str | Path | None = None,
        realtime: bool = True,
        overwrite: bool = True,
        title: str | None = None,
    ) -> None:
        """Build the flow and open the output file."""
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}; use one of {', '.join(SOURCES)}")
        if source == "file" and input_file is None:
            raise ValueError("source='file' requires input_file=")
        if samp_rate <= 0 or center_frequency <= 0:
            raise ValueError("samp_rate and center_frequency must be positive")
        if num_chans < 1:
            raise ValueError(f"num_chans must be at least 1, got {num_chans}")

        gr.top_block.__init__(self, "MiniCorneta", catch_exceptions=True)
        self.samp_rate = float(samp_rate)
        self.center_frequency = float(center_frequency)
        self.num_chans = int(num_chans)
        self.integration = float(integration)
        self.window = str(window)
        self.source_kind = source
        self.realtime = bool(realtime)
        self.input_file = None if input_file is None else Path(input_file)
        self.chan_bw = self.samp_rate / self.num_chans
        self.samples_processed = 0

        self.writer = HDF5SpectrumWriter(
            output,
            title=title or "MiniCorneta spectra",
            attrs={
                "flow": "gnuflow.minicorneta",
                "sample_rate": self.samp_rate,
                "center_frequency": self.center_frequency,
                "num_chans": self.num_chans,
                "integration": self.integration,
                "window": self.window,
                "source": source,
                "format": "CU8",
            },
            overwrite=overwrite,
        )

        self.taps = firdes.low_pass(
            1.0,
            self.samp_rate,
            0.49 * self.chan_bw,
            TRANSITION_FRACTION * self.chan_bw,
            gr_window.WIN_BLACKMAN_HARRIS,
        )
        self.channelizer = pfb.channelizer_ccf(self.num_chans, self.taps, 1, 0)
        self.channelizer.set_channel_map(list(range(self.num_chans)))

        self.fullband_sink = self._build_sink(
            FULLBAND_NAME,
            fullband=True,
            sample_rate=self.samp_rate,
            center_frequency=self.center_frequency,
            fft_size=fullband_fft_size,
        )
        self.channel_sinks = [
            self._build_sink(
                f"ch{index}",
                fullband=False,
                sample_rate=self.chan_bw,
                center_frequency=self.center_frequency + self._channel_offset(index),
                fft_size=channel_fft_size,
            )
            for index in range(self.num_chans)
        ]

        feeder: SampleFeeder | None = None
        if source == "feeder" or source == "file":
            feeder = SampleFeeder()
            source_block: Any = feeder
        else:
            noise = analog.noise_source_c(analog.GR_GAUSSIAN, 1.0, int(seed))
            throttle = blocks.throttle(gr.sizeof_gr_complex, self.samp_rate, True)
            self.connect((noise, 0), (throttle, 0))
            source_block = throttle
        self.feeder = feeder
        self.source_block = source_block

        self.connect((source_block, 0), (self.fullband_sink, 0))
        self.connect((source_block, 0), (self.channelizer, 0))
        for index, sink in enumerate(self.channel_sinks):
            self.connect((self.channelizer, index), (sink, 0))

        self._finalized = False
        self._file_thread: threading.Thread | None = None
        self._file_stop = threading.Event()
        if source == "file":
            self._file_thread = threading.Thread(
                target=self._pump_file,
                name="minicorneta-file-source",
                daemon=True,
            )

    @property
    def output(self) -> Path:
        """Path of the HDF5 file being written."""
        return self.writer.path

    @property
    def channels(self) -> Mapping[str, int]:
        """Rows appended so far, per HDF5 channel."""
        rows = {FULLBAND_NAME: self.fullband_sink.rows}
        rows.update({sink.channel_name: sink.rows for sink in self.channel_sinks})
        return rows

    def start(self) -> None:
        """Start the flow and, for a file source, its feeder thread."""
        gr.top_block.start(self)
        if self._file_thread is not None and not self._file_thread.is_alive():
            self._file_thread.start()

    def push(self, samples: NDArray[np.uint8]) -> None:
        """Feed CU8 samples into the flow.

        Args:
            samples: Array of shape ``(N, 2)`` and dtype ``uint8``.

        Raises:
            RuntimeError: If the flow was not built with a feeder source.
        """
        if self.feeder is None:
            raise RuntimeError(f"the {self.source_kind!r} source is not fed from Python")
        self.feeder.push(samples)

    def close_input(self) -> None:
        """Signal the end of the pushed stream.

        Raises:
            RuntimeError: If the flow was not built with a feeder source.
        """
        if self.feeder is None:
            raise RuntimeError(f"the {self.source_kind!r} source is not fed from Python")
        self.feeder.close_input()

    @property
    def rows_written(self) -> Mapping[str, int]:
        """Rows appended so far, per HDF5 channel (alias of :attr:`channels`)."""
        return self.channels

    def samples_seen(self) -> int:
        """Samples consumed by the full-band sink, which sees the whole stream."""
        return self.fullband_sink.samples_seen

    def wait_processed(
        self,
        samples: int,
        *,
        timeout: float = 30.0,
        poll_interval: float = 0.01,
        slack: int = 4096,
    ) -> bool:
        """Wait until every sink has consumed the samples pushed so far.

        The full-band sink sees the input directly while the channel sinks see it
        decimated by ``num_chans`` and delayed by the filter bank, so all of them
        are checked: stopping as soon as the full-band sink is satisfied would
        truncate the channelized spectra.

        Args:
            samples: Number of complex samples that were pushed in.
            timeout: Maximum time to wait, in seconds.
            poll_interval: Polling period, in seconds.
            slack: Samples below the expected channel count that still count as
                drained, absorbing filter-bank latency and decimation rounding.

        Returns:
            ``True`` when every sink caught up before the timeout.
        """
        per_channel = max(0, samples // max(1, self.num_chans) - slack)
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.fullband_sink.samples_seen >= samples and all(
                sink.samples_seen >= per_channel for sink in self.channel_sinks
            ):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_interval)

    def report(self) -> Mapping[str, Any]:
        """Return a summary of the flow state.

        Returns:
            Mapping with the output path, geometry and rows per channel.
        """
        return {
            "output": str(self.output),
            "source": self.source_kind,
            "sample_rate": self.samp_rate,
            "center_frequency": self.center_frequency,
            "num_chans": self.num_chans,
            "integration": self.integration,
            "samples_processed": self.fullband_sink.samples_seen,
            "rows": dict(self.channels),
        }

    def finalize(self) -> None:
        """Flush the partial rows and close the HDF5 file; idempotent."""
        if self._finalized:
            return
        self._finalized = True
        for sink in (self.fullband_sink, *self.channel_sinks):
            sink.finalize()
        self.writer.close()

    def close(self) -> None:
        """Stop the flow, drain the writers and close the output file."""
        self._file_stop.set()
        try:
            self.stop()
            self.wait()
        finally:
            self.finalize()

    def _channel_offset(self, index: int) -> float:
        """Return the frequency offset of channelizer output ``index``.

        The filter bank is built with ``fft_forward=False``, which orders its
        outputs with the DC channel first, then the positive offsets, then the
        negative ones.  The offset is therefore a rotation of the index, and it
        was verified by injecting a tone at every channel centre: with five
        channels, ``ch0`` is DC, ``ch1`` is ``+bw``, ``ch2`` is ``+2bw``,
        ``ch3`` is ``-2bw`` and ``ch4`` is ``-bw``.
        """
        half = self.num_chans // 2
        return (((index + half) % self.num_chans) - half) * self.chan_bw

    def _build_sink(
        self,
        name: str,
        *,
        fullband: bool,
        sample_rate: float,
        center_frequency: float,
        fft_size: int,
    ) -> SpectrumSink:
        """Create one integrator, its HDF5 channel and the matching sink block."""
        integrator = IQIntegrator(
            sample_rate=sample_rate,
            center_frequency=center_frequency,
            fft_size=fft_size,
            window=self.window,
            integration=self.integration,
        )
        writer = self.writer.add_channel(
            name,
            frequency=integrator.frequency,
            fullband=fullband,
            center_frequency=center_frequency,
            sample_rate=sample_rate,
        )
        return SpectrumSink(writer, integrator)

    def _pump_file(self) -> None:
        """Stream ``input_file`` into the feeder, optionally at real time."""
        assert self.input_file is not None
        raw = np.fromfile(self.input_file, dtype=np.uint8)
        usable = raw.size - (raw.size % 2)
        samples = raw[:usable].reshape(-1, 2)
        pushed = 0
        started = time.monotonic()
        for start in range(0, samples.shape[0], FILE_BLOCK_SAMPLES):
            if self._file_stop.is_set():
                break
            block = samples[start : start + FILE_BLOCK_SAMPLES]
            self.feeder.push(block)  # type: ignore[union-attr]
            pushed += int(block.shape[0])
            if self.realtime:
                target = pushed / self.samp_rate
                delay = target - (time.monotonic() - started)
                if delay > 0:
                    time.sleep(delay)
        self.feeder.close_input()  # type: ignore[union-attr]


def build_flow(output: str | Path, **options: Any) -> MiniCornetaFlow:
    """Build a :class:`MiniCornetaFlow` from a plain keyword configuration.

    This is the entry point used by
    :class:`rfstream.processors.gnuradio.GNURadioProcessor`, so any flow can be
    driven by the application as long as it exposes the same factory.

    Args:
        output: Destination ``*.h5`` file.
        **options: Forwarded to :class:`MiniCornetaFlow`.

    Returns:
        The configured flow, not yet started.
    """
    return MiniCornetaFlow(output, **options)


def run_flow(
    output: str | Path,
    *,
    duration: float | None = None,
    stop_event: threading.Event | None = None,
    **options: Any,
) -> MiniCornetaFlow:
    """Build, run and close a flow; the script-level convenience entry point.

    Args:
        output: Destination ``*.h5`` file.
        duration: Run time in seconds; ``None`` runs until ``stop_event`` is set.
        stop_event: Optional event that stops the flow early.
        **options: Forwarded to :class:`MiniCornetaFlow`.

    Returns:
        The flow, closed and flushable through :meth:`MiniCornetaFlow.report`.
    """
    flow = build_flow(output, **options)
    flow.start()
    try:
        if duration is not None:
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(0.05)
        elif stop_event is not None:
            stop_event.wait()
    finally:
        flow.close()
    return flow


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line interface."""
    parser = argparse.ArgumentParser(description="Headless MiniCorneta PFB channelizer flow")
    parser.add_argument("--output", "-o", required=True, help="destination HDF5 file")
    parser.add_argument("--duration", type=float, default=None, help="run time in seconds")
    parser.add_argument("--source", choices=SOURCES, default="noise", help="sample source")
    parser.add_argument(
        "--input", dest="input_file", default=None, help="CU8 file for --source file"
    )
    parser.add_argument("--sample-rate", type=float, default=SAMPLE_RATE)
    parser.add_argument("--center-frequency", type=float, default=CENTER_FREQUENCY)
    parser.add_argument("--num-chans", type=int, default=NUM_CHANNELS)
    parser.add_argument("--fft-size", dest="channel_fft_size", type=int, default=CHANNEL_FFT_SIZE)
    parser.add_argument(
        "--fullband-fft-size", dest="fullband_fft_size", type=int, default=FULLBAND_FFT_SIZE
    )
    parser.add_argument("--integration", type=float, default=INTEGRATION)
    parser.add_argument("--window", default="hann")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-realtime", dest="realtime", action="store_false")
    parser.add_argument("--no-overwrite", dest="overwrite", action="store_false")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the flow from the command line.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    options: dict[str, Any] = {
        "samp_rate": args.sample_rate,
        "center_frequency": args.center_frequency,
        "num_chans": args.num_chans,
        "channel_fft_size": args.channel_fft_size,
        "fullband_fft_size": args.fullband_fft_size,
        "integration": args.integration,
        "window": args.window,
        "seed": args.seed,
        "realtime": args.realtime,
        "overwrite": args.overwrite,
    }
    flow = build_flow(args.output, source=args.source, input_file=args.input_file, **options)
    flow.start()
    print(f"minicorneta: writing {flow.output}", flush=True)
    try:
        if args.duration is not None:
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline and not stop_event.is_set():
                time.sleep(0.05)
        else:
            stop_event.wait()
    finally:
        flow.close()
    report = flow.report()
    print(f"minicorneta: rows {report['rows']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
