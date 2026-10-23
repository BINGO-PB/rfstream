# rfstream v1.0

A small, honest radio astronomy stack: acquire CU8 IQ from an RTL-SDR, record it
without losing a single sample, turn it into a waterfall, remove a baseline and
finally look at the 21-cm line in km/s.

The design goal is that **the same code runs in a notebook, in a script and in
an application**, and that switching from simulated data to real hardware
validates a backend rather than rewriting a pipeline.

```{note}
Everything below is exercised by the test suite, and the definition of done is a
notebook short enough to read in one screen: see the "Definition of done" below.
```

## Quickstart

Install the client and the extras you need:

```bash
python -m pip install -e '.[notebook]'
```

Simulated hardware, no RTL-SDR required, in two terminals:

```bash
# terminal 1: daemon
rfstream-fakeserver --data-host 127.0.0.1

# terminal 2: notebook / script
python examples/remote_fake_xarray.py
```

Acquire, record, analyse and plot:

```python
from rfstream import RFClient
from rfstream.analysis import Spectrometer, remove_baseline
from rfstream.astronomy import HISpectrum
from rfstream.visualization import hv_baseline, hv_hi_spectrum, hv_waterfall

radio = RFClient("127.0.0.1")
radio.configure(center_frequency=1_420_405_751.0, sample_rate=2.4e6, gain=40)
radio.start()

obs = radio.observe(duration=300, output="galactic_hi_001.cu8")
radio.stop()

waterfall = Spectrometer(nfft=4096, integration=1.0).process(obs)
hv_waterfall(waterfall)

spectrum = waterfall.power.mean("time")
result = remove_baseline(spectrum, degree=3, mask=[(1_420_305_751.0, 1_420_505_751.0)])
hv_baseline(result)

hi = HISpectrum(result).to_lsrk(observer, pointing)
hv_hi_spectrum(hi)
```

## Layers

```text
4. INTERACTION      notebook, HoloViews, applications
3. SCIENCE          analysis + astronomy            (xarray)
2. CLIENT           RFClient, Observation, Recorder, ObservationCatalog, HDF5
1. ACQUISITION      rfstreamd / FakeServer          (CU8 over UDP)

   FLOW            GNU Radio flow driven by GNURadioProcessor (external module)
```

## Where the files go

Nothing in the library hard-codes a directory. `RuntimeConfig` answers two
questions — *where* and *what name* — and enforces two safety rules:

```python
from rfstream import RuntimeConfig, configure_logging

config = RuntimeConfig.load()          # file + environment + defaults
configure_logging(config.log_level, fmt=config.log_format, log_dir=config.log_dir)

target = config.destination("hi_scan", suffix=".h5")
# -> observations/hi_scan_20261023T150400Z.h5
```

* a generated name always carries a **UTC timestamp** (`20261023T150400Z`), so
  files sort chronologically;
* the destination is **never an existing path**: `-1`, `-2`, ... is appended
  instead. Nothing is overwritten by accident, and neither is anything else:
  `Recorder`, `ObservationCatalog` and `HDF5SpectrumWriter` all refuse to
  replace a recording unless `overwrite=True` is asked for explicitly.

Settings are read from, in order of precedence, an explicit path, the
environment (`RFSTREAM_DATA_ROOT`, `RFSTREAM_LOG_DIR`, `RFSTREAM_LOG_LEVEL`,
`RFSTREAM_LOG_FORMAT`, `RFSTREAM_CATALOG_ROOT`, `RFSTREAM_NAME_TEMPLATE`) and a
config file named by `RFSTREAM_CONFIG` or found at
`$XDG_CONFIG_HOME/rfstream/config.toml`:

```toml
[paths]
data_root = "/data/rf"
catalog_root = "/data/rf/catalog"
log_dir = "/var/log/rfstream"

[logging]
level = "INFO"
format = "json"        # one JSON object per line, for journald or a log pipeline

[naming]
template = "{name}_{timestamp}"
```

Log records carry their values as fields rather than inside the message, so a
GNU Radio flow, a long acquisition and the daemon all produce the same
machine-readable shape:

```json
{"ts": "2026-10-23T15:04:00.123Z", "level": "INFO", "logger": "rfstream.client",
 "message": "observation finished", "observation_id": "hi_001", "samples": 5760000}
```

## Surviving a crash

A four-hour acquisition is an hour you would rather not repeat, so a session can
be journalled and a failure can be resumed instead of restarted:

```python
from rfstream import RestartPolicy, SessionJournal, inspect_session

journal = SessionJournal.create("hi_scan", Path("observations/sessions"), output=target)
observation = radio.observe(
    duration=14400,
    output=target,
    journal=journal,
    restart=RestartPolicy(attempts=3, delay=2.0, backoff=2.0),
)
```

* the journal is written **atomically** before the first sample and updated as
  the recording advances, so a `kill -9` still leaves an accurate record;
* each retry restarts the stream and reopens the payload with
  `Recorder(..., resume=True)`: the run **continues** from the bytes already on
  disk instead of truncating them. The payload is authoritative — the sidecar is
  only flushed every 16 MiB, so it is allowed to lag behind it;
* `inspect_session(path)` returns the verdict for a session left behind:
  `complete`, `resume`, `restart`, or `conflict` when the sidecar claims more
  samples than the file holds (a truncated or replaced payload — then nothing is
  touched automatically).

If the failure was an RTL-SDR that fell off the USB bus, restarting the process
is not enough; the port has to be reset. See
[Hardware §5](HARDWARE.md#when-restarting-the-daemon-is-not-enough).

The single rule that keeps this maintainable:

> HoloViews does not know RFStream, RFStream does not know HoloViews; they meet
> through xarray.

## Documented contracts

* [Architecture](ARCHITECTURE.md) — the four layers, the state machine, the boundaries.
* [Protocol](PROTOCOL.md) — CU8 wire format v1 and the JSON control plane.
* [Data model](DATA_MODEL.md) — `StreamBlock`, `Observation`, spectrogram, spectrum, HI.
* [Hardware](HARDWARE.md) — installing and validating the RTL-SDR path.
* [Roadmap](ROADMAP.md) — phases, deliverables and current status.

## Quality gates

```bash
make test        # pytest, including the end-to-end pipeline and the fake daemon
make coverage    # the same suite with a per-module coverage report (94 % today)
make lint        # ruff check
make format      # ruff format
make typecheck   # mypy over python/rfstream (clean; keep it that way)
make check       # lint + typecheck + test
make flow-check  # headless GNU Radio flow + processor (needs gnuradio, h5py)
make docs        # myst lint + build
```

The type check runs with `ignore_missing_imports`: the optional extras (xarray,
h5py, HoloViews, astropy) ship without usable stubs, so their imports are not
part of the contract. Everything the package itself defines is checked.

## Deliberate non-goals for v1.0

Full-polarisation calibration, absolute flux, pulsar folding, fast transient
detection, multi-channel acquisition, retransmission of lost packets and hardware
timestamps. The data model leaves room for them without breaking the recorded
files. A hot/cold calibration *is* supported (`remove_baseline(method="cold")`),
and so is band treatment (`remove_peaks` for the RFI peaks, `bandpass_response`
for the shape of the receiver, `bandpass_window` for the useful 90 %); what is
still missing is the gain that would make `temperature` a full flux measurement.
