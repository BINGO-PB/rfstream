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

## Deployment view

The same stack as it is wired in the field: the appliance acquires, the
workstation processes, and the two meet only across the network protocol. Note
that the fake, file and UDP sources all satisfy the same `RFStream` contract, so
a notebook changes backend by editing one target string.

```mermaid
---
title: rfstream / MiniCorneta - deployment architecture
---
flowchart TB
    SKY(["HI 21 cm sky"])

    subgraph APP["MiniCorneta appliance - Raspberry Pi 3B+ - uirapuru 192.168.10.2"]
        direction TB
        DONGLE["RTL-SDR R820T<br/>native CU8 - 2.4 MS/s - no DSP"]
        DAEMON["rfstreamd (C daemon)<br/>systemd: rfstreamd.service<br/>/etc/default/rfstreamd"]
        DONGLE --> DAEMON
    end

    subgraph NET["network - two independent planes"]
        direction LR
        CTRL["control plane<br/>newline JSON - TCP 50001"]
        DATA["data plane<br/>RFST v1 40 byte header + CU8 - UDP 50000"]
    end

    subgraph WS["Workstation - 192.168.10.100"]
        direction TB
        CLIENT["layer 2 - CLIENT<br/>RFClient / RFStream / Recorder / Catalog"]
        SCIENCE["layer 3 - SCIENCE<br/>analysis + astronomy (xarray in, xarray out)"]
        FLOW["FLOW SEAM<br/>processors.gnuradio to python/gnuflow"]
        H5["HDF5SpectrumWriter<br/>observations/*.h5"]
        NB["layer 4 - INTERACTION<br/>Jupyter - HoloViews"]

        CLIENT --> SCIENCE
        CLIENT --> FLOW
        SCIENCE --> H5
        FLOW --> H5
        H5 --> NB
    end

    ALT["layer 1 - ACQUISITION<br/>FakeStream - FileStream - UDPStream - FakeServer"]

    SKY --> DONGLE
    DAEMON --> CTRL
    DAEMON --> DATA
    CTRL --> CLIENT
    DATA --> CLIENT
    ALT -.->|"same RFStream contract"| CLIENT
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

The package is split in three packages plus the existing science and interaction
layers.  The direction is one-way and checked by `tests/test_architecture.py`:

    domain  <-  infrastructure  <-  application

| Package | Modules | May import |
|---|---|---|
| `rfstream.domain` | `backends` (Protocol), `observations` (model), `session` (retry policy), `errors`, `defaults` | numpy |
| `rfstream.infrastructure` | `backends.{fake,file,udp,remote,uhd}` (sources + client adapters), `storage.{hdf5,recorder}` | domain, numpy, h5py |
| Application | `client`, `catalog`, `campaign`, `recovery`, `service`, `fakeserver`, `control`, `device` (deprecated) | domain, infrastructure |
| Discovery | `discovery` — network sweep, UHD enumeration, read-only ssh inspection | control, usb, types |
| Domain core | `core` (`RFStream`, `StreamBlock`, `Processor`), `types`, `protocol` | numpy |
| Science | `rfstream.analysis.*` (numpy cores in `baseline`, `bandpass`, `rfi`; xarray contracts in `schema`), `rfstream.astronomy.*` | core, types |
| Flow | `rfstream.processors.gnuradio`, `python/gnuflow/` (external GNU Radio flow) | domain |
| Interaction | `rfstream.visualization.*`, `notebooks/`, `examples/` | science |

The top-level modules `rfstream.fake`, `.file`, `.udp`, `.uhd`, `.hdf5` and
`.observation` remain as **compatibility shims** that re-export the moved
symbols, so `from rfstream.observation import Recorder` keeps working; internal
code imports the real modules and a test enforces that.

The same map as a tree:

```mermaid
---
title: rfstream - module map
---
mindmap
  root((rfstream))
    domain
      backends.py
      observations.py
      session.py
      errors.py
      defaults.py
    infrastructure
      backends
        fake.py
        file.py
        udp.py
        remote.py
        uhd.py
      storage
        hdf5.py
        recorder.py
    Application
      client.py
      catalog.py
      campaign.py
      recovery.py
      service.py
      fakeserver.py
      control.py
      device.py
    Domain core
      core.py
      types.py
      protocol.py
    Science
      analysis
        spectrometer.py
        integration.py
        baseline.py
        bandpass.py
        rfi.py
        cu8.py
        schema.py
        windows.py
        live.py
      astronomy
        hi.py
    Flow
      gnuradio.py
      minicorneta.py
    Interaction
      holoviews.py
      notebooks
      examples
    Tests
      tests
```

## Background observation service

`ObservationService` is the application boundary for a future Panel dashboard.
One worker creates and owns an `RFClient`; the UI never calls that client.
Commands (`connect`, `configure`, `start`, `stop`, `disconnect`) enter a bounded
FIFO queue and immediately return a `Future`. A full command queue raises
`queue.Full`; command errors are carried by the future and by an error event.
Do not wait on these futures or update UI widgets from future callbacks in the
Panel event loop: poll for completion on the UI thread.

The worker reads short CU8 blocks, converts them to complex IQ and feeds the
existing `IQIntegrator`. It publishes `power(time, frequency)` xarray snapshots
with `sample`, UTC `timestamp` and `n_spectra`, plus settings, session and loss
counters. The default history is 300 rows. The spectrum queue holds two
snapshots, and publication is capped at a configurable 1–10 Hz (5 Hz by default).
Old events and snapshots are dropped when their queues fill; futures provide
reliable command acknowledgements. These queues serve live display, not archival
recording. No raw IQ is exposed to the UI.

Sample-index gaps reset the unfinished integration. A block reporting lost
packets is discarded, since its internal gap location is unknown. Backwards
indices or changed frequency/sample rate stop the run with an error. Only
completed integrations are published; stopping discards a partial row.

The in-process fake is paced by sample duration. Remote clients read one UDP
datagram at a time with a 0.1 s stream timeout and a 0.5 s control timeout, so
silence or slowly arriving packets cannot hold a large read indefinitely. A
read failure disconnects and emits an error; configure again before restarting.
An injected `client_factory` must also provide bounded reads/control operations.
`close()` requests worker shutdown, releases the client and fails queued
commands; it raises `TimeoutError` if the worker cannot finish within its timeout.

Standalone usage (no Panel or GNU Radio required):

```python
from rfstream import ObservationService, ObservationSettings

with ObservationService("fake://") as service:
    service.configure(ObservationSettings(integration=0.1)).result(timeout=2)
    service.start().result(timeout=2)
    waterfall = service.spectra.get(timeout=3)
    spectrum = waterfall.power.mean("time")
    service.stop().result(timeout=2)
```

Install the `xarray` extra to start a live observation. Base package imports
remain available without xarray. The service currently does not persist
`settings.toml`, record observations, run a calibration wizard or build a UI.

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

## Live acquisition sequence

The path from a notebook to HDF5 on the operator's side: the control plane
occupies the first half, the streaming loop the second. The daemon counts
datagrams; the client counts the gaps.

```mermaid
---
title: rfstream - live acquisition to HDF5
---
sequenceDiagram
    autonumber
    actor NB as Notebook
    participant RC as RFClient
    participant CC as RFControlClient
    participant D as rfstreamd (C)
    participant U as UDPStream
    participant P as GNURadioProcessor
    participant F as SampleFeeder
    participant S as SpectrumSink
    participant H as HDF5SpectrumWriter

    NB->>RC: configure(fc, fs, gain)
    RC->>CC: {"cmd":"set", ...}
    CC->>D: JSON over TCP 50001
    D-->>CC: {"ok":true, state}
    CC-->>RC: status
    Note over RC: state = CONFIGURED

    NB->>RC: start()
    RC->>RC: bind UDP 50000
    RC->>CC: {"cmd":"start"}
    CC->>D: JSON over TCP 50001
    Note over D: streaming = true<br/>reset sequence and sample_index
    D-->>CC: {"ok":true, state}
    Note over RC: state = STREAMING

    NB->>RC: observe(duration, output, processor)
    loop until duration elapses
        D->>U: RFST v1 header + CU8 payload
        U->>U: reassemble datagrams, count lost_packets
        U->>RC: StreamBlock
        RC->>P: process(blocks, observation_id)
        P->>F: push(samples)
        F->>S: CU8 samples through the channelizer
        S->>H: append(power, timestamp)
    end

    NB->>RC: stop()
    RC->>CC: {"cmd":"stop"}
    CC->>D: JSON over TCP 50001
    Note over D: streaming = false
    RC->>U: close the UDP socket
    H->>H: finalize()
    Note over RC: state = CONFIGURED
```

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

`RFClient.fake()`, `RFClient("host")` and `RFClient("uhd://addr")` expose
identical behaviour; only the backend object changes:

| Concern | Fake backend | Remote backend | USRP backend |
|---|---|---|---|
| Control | in-process state | newline JSON over TCP | `pyuhd` calls |
| Data | generated blocks | CU8 datagrams over UDP | `fc32` buffers over Ethernet |
| Pacing | on demand | wall-clock paced by the daemon | paced by the device |
| Packet loss | always zero | measured and reported | overflows counted |
| Host in the path | none | Raspberry Pi (rfstreamd) | none |

The USRP needs no appliance: the device is already on the LAN, which is why the
RTL-SDR path has a daemon and this one does not.  Everything above the transport
— `configure`/`start`/`observe`, `StreamBlock`, CU8 recording, analysis — is the
same code.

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
