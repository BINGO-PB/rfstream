# Architecture

## Layers

```text
┌──────────────────────────────────────────────────────────────┐
│ 4. INTERACTION                                               │
│                                                              │
│ Jupyter notebook / HoloViews / existing application          │
└──────────────────────────┬───────────────────────────────────┘
                           │ xarray.Dataset
                           ▼
┌──────────────────────────────────────────────────────────────┐
│ 3. SCIENTIFIC PROCESSING                                     │
│                                                              │
│ Spectrometer → Integration → Baseline → HI velocity          │
└──────────────────────────┬───────────────────────────────────┘
                           │ StreamBlock / xarray
                           ▼
┌──────────────────────────────────────────────────────────────┐
│ 2. CLIENT                                                    │
│                                                              │
│ RFClient → RFStream → Observation/Recorder → XArrayReader    │
└───────────────┬────────────────────────┬─────────────────────┘
                │ control TCP (JSON)     │ data UDP (CU8)
                ▼                        ▼
┌──────────────────────────────────────────────────────────────┐
│ 1. ACQUISITION                                               │
│                                                              │
│ rfstreamd / FakeServer                                       │
│ RTL-SDR → CU8 → UDP                                          │
└──────────────────────────────────────────────────────────────┘
```

## The one rule

> **HoloViews does not know RFStream; RFStream does not know HoloViews. Both meet
> through xarray.**

Consequences that are enforced in code:

* `rfstream.visualization` imports xarray contracts only; it never imports
  `rfstream.client` or `rfstream.core`.
* `rfstream.analysis` consumes `Observation`, `RFStream` or an iterable of
  `StreamBlock`; it never imports the client or the daemon.
* `rfstream.astronomy` works on datasets and never performs baseline removal.
* `rfstream.client` never imports xarray.

## Module map

| Layer | Modules |
|---|---|
| Acquisition | `rfstream.fake`, `rfstream.file`, `rfstream.udp`, `rfstream.protocol`, `rfstream.fakeserver`, `daemon/src/rfstreamd.c` |
| Client | `rfstream.client`, `rfstream.observation`, `rfstream.catalog`, `rfstream.core`, `rfstream.control`, `rfstream.device`, `rfstream.hdf5`, `rfstream.xarray` |
| Science | `rfstream.analysis.*` (numpy cores in `baseline`, `bandpass`, `rfi`; xarray contracts in `schema`), `rfstream.astronomy.*` |
| Flow | `rfstream.processors.gnuradio`, `python/gnuflow/` (external GNU Radio flow) |
| Interaction | `rfstream.visualization.*`, `notebooks/`, `examples/` |

## The flow/processor seam

The instrument's DSP lives in an external **flow** — a GNU Radio module such as
`python/gnuflow/minicorneta.py` — not inside this library. Two rules keep that
boundary honest:

* the library never imports GNU Radio. `rfstream.processors.gnuradio` loads the
  flow module by path with `importlib` and only relies on the small object
  contract documented in `docs/DATA_MODEL.md`;
* the flow never imports the acquisition client. It receives whole CU8 blocks
  through `push()` and produces HDF5, which is the same file format
  `read_spectra_hdf5` understands.

Consequences:

* the processor and its tests run on a host without GNU Radio, against a stub
  flow, which keeps the seam covered by the unit suite;
* the real flow is verified by `make flow-check`, which pushes tones and checks
  that they land in the expected channel;
* the pure DSP that the flow needs (`rfstream.analysis.live.IQIntegrator`, the
  window functions, the integration accumulator) lives in `rfstream.analysis`, so
  it is tested without GNU Radio and stays consistent with the batch
  `Spectrometer`.

## Client state machine

```text
DISCONNECTED
     │ connect()            (implicit on the first configure())
     ▼
 CONNECTED
     │ configure(fc, fs, gain)
     ▼
 CONFIGURED
     │ start()
     ▼
 STREAMING
     │ stop()
     └──────────► CONFIGURED
```

Rules:

* `configure()` while `STREAMING` raises `RFClientStateError`; the daemon must be
  stopped before its settings change.
* `read()` and `observe()` require `STREAMING`.
* `disconnect()` is always allowed and performs a best-effort stop.
* `status()` never raises when `DISCONNECTED`; it reports what the client knows.

This is intentionally strict: most notebook bugs in small radio projects are
"read before start" or "configure while streaming" mistakes, and they become
explicit errors here.

## Streaming versus buffering

Two boundaries never buffer an observation in memory:

* **`Recorder`** writes each block to the `.cu8` payload as it arrives and only
  rewrites the JSON sidecar periodically. 30 minutes at 4.8 MB/s is 8.6 GB of
  disk, not of RAM.
* **`Spectrometer`** carries the tail samples of each block into the next one, so
  no FFT frame is lost at a block boundary, and integrates into a single row at a
  time.

The only in-memory observation is the one explicitly requested with
`observe()` without an `output`, which is convenient for tests and short
diagnostics.

## Two backends, one API

`RFClient.fake()` and `RFClient("host")` expose identical behaviour:

| Concern | Fake backend | Remote backend |
|---|---|---|
| Control | in-process state | newline JSON over TCP |
| Data | generated blocks | CU8 datagrams over UDP |
| Pacing | on demand | wall-clock paced by the daemon |
| Packet loss | always zero | measured and reported |

Fake options (`seed`, `signal_frequency`, ...) are rejected for host targets so
that a notebook cannot silently ignore a tuning request.

## Error and unit conventions

* Public annotations use semantic aliases from `rfstream.types` (`Hertz`,
  `SampleRate`, `Seconds`, `Decibel`, `KilometresPerSecond`, ...); bare `float`
  and `int` do not appear in public signatures.
* Frequencies are absolute hertz on the sky; the fake signal, the recorded
  metadata and every dataset attribute use the same convention.
* Time coordinates are seconds relative to the start of processing; the absolute
  stream position is always available in the `sample` coordinate.
* Packet loss is reported, never hidden: no retransmission, no interpolation.
