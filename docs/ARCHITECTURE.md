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

| Layer | Modules |
|---|---|
| Acquisition | `rfstream.fake`, `rfstream.file`, `rfstream.udp`, `rfstream.protocol`, `rfstream.fakeserver`, `daemon/src/rfstreamd.c` |
| Client | `rfstream.client`, `rfstream.observation`, `rfstream.catalog`, `rfstream.core`, `rfstream.control`, `rfstream.device`, `rfstream.hdf5`, `rfstream.xarray` |
| Science | `rfstream.analysis.*` (numpy cores in `baseline`, `bandpass`, `rfi`; xarray contracts in `schema`), `rfstream.astronomy.*` |
| Flow | `rfstream.processors.gnuradio`, `python/gnuflow/` (external GNU Radio flow) |
| Interaction | `rfstream.visualization.*`, `notebooks/`, `examples/` |

The same map as a tree, spelled out to the module the table folds into
`rfstream.analysis.*`:

```mermaid
---
title: rfstream - module map
---
mindmap
  root((rfstream))
    Acquisition
      fake.py
      file.py
      udp.py
      protocol.py
      fakeserver.py
      rfstreamd.c
    Client
      client.py
      core.py
      control.py
      device.py
      observation.py
      catalog.py
      campaign.py
      hdf5.py
      xarray.py
      types.py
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
