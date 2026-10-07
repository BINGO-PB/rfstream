# Design notes — v0.1

## Principles

1. Raspberry Pi is an acquisition appliance, not a DSP node.
2. Preserve RTL-SDR native CU8 on the wire.
3. UDP loss is observable, never hidden by retransmission.
4. Relative sample position is represented by `sample_index`.
5. Absolute hardware time is explicitly out of scope for RTL-SDR v0.1.
6. Processor code depends on `RFStream`/`StreamBlock`, not on the source.
7. Protocol changes require a version bump.

## Object model

Which parts of the stack are actually object-oriented. The layers that carry no
classes — the C daemon and the pure-function modules of `rfstream.analysis` — are
recorded in the note at the head of the diagram.

```mermaid
---
title: rfstream - object-oriented structure
---
classDiagram
    direction LR

    note "Procedural modules without classes: daemon/src/rfstreamd.c (rfstreamd),<br/>analysis/bandpass.py, analysis/baseline.py, analysis/rfi.py, analysis/cu8.py,<br/>analysis/schema.py, analysis/windows.py, types.py, protocol.py helpers,<br/>visualization/holoviews.py, xarray.py and the examples/*.py scripts."

    namespace core {
        class RFStream {
            <<abstract>>
            +float sample_rate
            +float center_frequency
            +start() void*
            +stop() void*
            +read(int nsamples) StreamBlock*
            +iter_blocks(int block_samples) Iterator
        }
        class StreamBlock {
            +uint8 samples
            +int sample_index
            +float sample_rate
            +float center_frequency
            +int sequence
            +int lost_packets
            +int nsamples
            +float duration
            +last_sample_index int
        }
        class Processor {
            <<interface>>
            +process(Iterable blocks, String observation_id, Callable progress) Any
        }
    }

    namespace transport {
        class PacketHeader {
            +int sequence
            +int sample_index
            +float center_frequency
            +float sample_rate
            +int nsamples
            +int sample_format
            +pack() bytes
            +unpack(bytes data) PacketHeader
        }
        class FakeStream {
            -int seed
            +int sample_index
            +read(int nsamples) StreamBlock
        }
        class FileStream {
            +ObservationMetadata metadata
            +read(int nsamples) StreamBlock
        }
        class UDPStream {
            +int port
            +int expected_sequence
            +read(int nsamples) StreamBlock
        }
        class FakeServer {
            -Event _shutdown
            -int _sequence
            +start() void
            +stop(float timeout) void
            +status() Mapping
            +serve_forever() void
        }
    }

    namespace observation {
        class ObservationMetadata {
            +String source
            +float sample_rate
            +float center_frequency
            +datetime start
            +datetime stop
            +int sample_count
            +int packet_loss
            +as_dict() dict
            +from_path(Path path) ObservationMetadata
        }
        class Observation {
            +ObservationMetadata metadata
            +Path path
            +uint8 samples
            +read(int nsamples) StreamBlock
            +iter_blocks(int block_samples) Iterator
            +rewind() void
        }
        class Recorder {
            +Path data_path
            -ObservationMetadata _metadata
            +write(StreamBlock block) void
            +close(datetime stop) Observation
        }
    }

    namespace catalog {
        class CatalogEntry {
            +String name
            +String data_file
            +float sample_rate
            +float center_frequency
            +int sample_count
            +as_dict() dict
        }
        class ObservationCatalog {
            +Path root
            +register(String name, Observation obs) CatalogEntry
            +get(String name) Observation
            +sync() list
            +spectrum(String name) Dataset
        }
    }

    namespace storage {
        class HDF5SpectrumWriter {
            +Path path
            +add_channel(String name, Array frequency, bool fullband) ChannelWriter
            +channel(String name) ChannelWriter
            +flush() void
            +close() void
        }
        class ChannelWriter {
            +String name
            +int n_channels
            +int rows
            +append(Array power, float timestamp, int n_spectra) float
            +finalize() void
        }
    }

    namespace client {
        class ClientState {
            <<enumeration>>
            DISCONNECTED
            CONNECTED
            CONFIGURED
            STREAMING
        }
        class RFStatus {
            +ClientState state
            +String source
            +float sample_rate
            +float center_frequency
            +bool streaming
            +int samples_received
            +int lost_packets
        }
        class _Backend {
            <<interface>>
            +configure(float center_frequency, float sample_rate, float gain) void
            +start() void
            +stop() void
            +read(int nsamples) StreamBlock
            +fields() Mapping
        }
        class _FakeBackend {
            +FakeStream stream
            +start() void
            +fields() Mapping
        }
        class _RemoteBackend {
            +String host
            +int control_port
            +int data_port
            +UDPStream stream
            +fields() Mapping
        }
        class RFControlClient {
            +String host
            +int port
            +request(String cmd) Mapping
            +status() Mapping
            +start() Mapping
            +set_center_freq(float value) Mapping
        }
        class RFClient {
            +String target
            +ClientState state
            -_Backend _backend
            +connect() RFStatus
            +configure(float center_frequency, float sample_rate, float gain) RFStatus
            +start() RFStatus
            +stop() RFStatus
            +read(int nsamples) StreamBlock
            +status() RFStatus
            +observe(float duration, Path output, Processor processor) Any
            +fake() RFClient
        }
    }

    namespace science {
        class IntegratedSpectrum {
            +Array power
            +float timestamp
            +int n_spectra
        }
        class IntegrationAccumulator {
            +int spectra_per_row
            +int n_channels
            +add(Array spectrum) IntegrationRow
            +flush() IntegrationRow
        }
        class IQIntegrator {
            +float sample_rate
            +int fft_size
            +Array frequency
            +push(Array samples) list
            +flush() IntegratedSpectrum
            +reset() void
        }
        class Spectrometer {
            +int nfft
            +String window
            +float integration
            +process(SpectrumSource source, String observation_id) Dataset
        }
        class HISpectrum {
            +Dataset dataset
            +float rest_frequency
            +String convention
            +to_velocity() HISpectrum
            +to_frequency() HISpectrum
            +to_lsrk(Any observer, Any pointing) HISpectrum
        }
    }

    namespace campaign {
        class CampaignStage {
            +String name
            +float duration
            +String instruction
            +bool records
            +as_dict() dict
        }
        class StageResult {
            +String chain
            +String stage
            +Path path
            +int samples
            +int lost_packets
            +Mapping channels
            +rows int
        }
        class CampaignReport {
            +Path output_dir
            +String campaign
            +list plan
            +list records
            +save() Path
            +load(Path output_dir) CampaignReport
            +summary() String
        }
        class CalibrationCampaign {
            +RFClient client
            +Path output_dir
            +Sequence stages
            +bool skip_existing
            +preflight(Sequence chains) list
            +run(Sequence chains, Callable before_stage) CampaignReport
            +execute(String chain, CampaignStage stage) StageResult
        }
    }

    namespace processors {
        class FlowResult {
            +Path output
            +Mapping channels
            +Mapping report
            +int samples
        }
        class GNURadioProcessor {
            +Path flow
            +Path output
            +Mapping options
            +bool load_data
            +process(Iterable source, String observation_id) FlowResult
        }
    }

    namespace gnuflow {
        class gr_sync_block {
            <<external>>
        }
        class gr_top_block {
            <<external>>
        }
        class SampleFeeder {
            +int blocks_pushed
            +int samples_pushed
            +bool closed
            +push(Array samples) void
            +close_input() void
            +work(Sequence inputs, Sequence outputs) int
        }
        class SpectrumSink {
            +String channel_name
            +int rows
            +int samples_seen
            +work(Sequence inputs, Sequence outputs) int
            +finalize() void
        }
        class MiniCornetaFlow {
            +float samp_rate
            +float center_frequency
            +int num_chans
            +HDF5SpectrumWriter writer
            +push(Array samples) void
            +wait_processed(int samples, float timeout) bool
            +report() Mapping
            +close() void
        }
    }

    RFStream <|-- FakeStream : extends
    RFStream <|-- FileStream : extends
    RFStream <|-- UDPStream : extends
    Processor <|.. Spectrometer : realizes
    Processor <|.. GNURadioProcessor : realizes
    _Backend <|.. _FakeBackend : realizes
    _Backend <|.. _RemoteBackend : realizes
    gr_sync_block <|-- SampleFeeder : extends
    gr_sync_block <|-- SpectrumSink : extends
    gr_top_block <|-- MiniCornetaFlow : extends

    RFClient "1" --* "1" _Backend : owns
    RFClient "1" --o "0..1" _RemoteBackend : uses
    Observation "1" --* "1" ObservationMetadata : has
    Recorder "1" --* "1" ObservationMetadata : writes
    ObservationCatalog "1" --o "*" CatalogEntry : indexes
    HDF5SpectrumWriter "1" --* "1..*" ChannelWriter : composes
    Spectrometer "1" --* "1" IntegrationAccumulator : averages with
    IQIntegrator "1" --* "1" IntegrationAccumulator : averages with
    CalibrationCampaign "1" --* "1..*" CampaignStage : sequences
    CampaignReport "1" --* "*" StageResult : records
    MiniCornetaFlow "1" --* "0..1" SampleFeeder : feeds from
    MiniCornetaFlow "1" --* "1..*" SpectrumSink : writes through

    UDPStream ..> PacketHeader : parses
    FakeServer ..> PacketHeader : packs
    FakeServer ..> FakeStream : drives
    _FakeBackend ..> FakeStream : wraps
    _RemoteBackend ..> UDPStream : wraps
    _RemoteBackend ..> RFControlClient : controls
    RFClient ..> RFStatus : reports
    RFClient ..> Recorder : records with
    RFClient ..> StreamBlock : returns
    Spectrometer ..> StreamBlock : consumes
    Spectrometer ..> IntegratedSpectrum : emits
    GNURadioProcessor ..> HDF5SpectrumWriter : reads back
    CalibrationCampaign ..> RFClient : drives
    CalibrationCampaign ..> GNURadioProcessor : drives
    CalibrationCampaign ..> HDF5SpectrumWriter : inspects
    HISpectrum ..> StreamBlock : consumes power spectra
    ObservationCatalog ..> Spectrometer : processes with

    note for RFClient "State machine: DISCONNECTED -> CONNECTED -> CONFIGURED -> STREAMING"
    note for RFStream "Same contract for fake, file, UDP and the C daemon."
    note for Recorder "Streams cu8 payloads plus atomically rewritten json sidecars."
```

## Stream semantics

A complex sample is one `(I,Q)` pair. Therefore:

    2.4e6 complex samples/s * 2 bytes = 4.8 MB/s = 38.4 Mbit/s

`sample_index` counts complex samples from daemon start.

For UDP, `read(N)` aggregates complete datagrams and can return slightly more
than N samples. This deliberately avoids a hidden partial-packet cache in the
first implementation.

## Packet loss

The client compares packet sequence numbers. `lost_packets` reports gaps seen
while assembling a returned block. No interpolation is performed.

A later processor may decide whether to:
- mark gaps,
- insert missing samples,
- discard an integration,
- or tolerate the loss.

## Timing

v0.1 does not claim hardware absolute timestamps. Relative time is:

    t = t0 + sample_index / sample_rate

`t0` may be recorded by the observation layer, but is not equivalent to an
RTL-SDR hardware timestamp.

## Fake signal

FakeStream exists to test the acquisition API, file path and downstream
processor. It is not yet a physical sky simulator.

Its expected PSD is white noise plus a Gaussian spectral component. Random
complex spectral coefficients are weighted by the square root of the Gaussian
PSD and transformed to time domain.

## Deferred work

- GPS/PPS disciplined timing
- richer fake models
- multiple streams/devices
- packet reordering
- gain calibration in physical units (the relative shape of the passband is
  handled by `bandpass_response`)
- live waterfall in Panel fed from the same integrator

## GNU Radio flows

The live DSP lives in an external flow (`python/gnuflow/minicorneta.py`), driven
by `rfstream.processors.gnuradio.GNURadioProcessor`. Two practical constraints
shaped that decision:

* **Import boundary.** The library never imports GNU Radio; the processor loads
the flow module by path with `importlib` and depends only on a six-method object
contract (`start`, `push`, `close_input`, `wait_processed`, `close`, `report`).
Unit tests therefore run against a stub flow on a host without GNU Radio.
* **Two interpreters.** GNU Radio here is the Python 3.10 conda env
  `/opt/miniforge3/envs/gnuradio310` (numpy 1.21), while the project venv is Python
  3.12 (numpy 2.x). Compiled extensions are ABI-specific, so the conda env cannot
  be reached from the venv: the flow runs on `$(GR_PY)`, which the Makefile picks
  automatically and `make gr-info` verifies. Everything else — tests, notebook,
  analysis — stays in the venv, and the two sides meet through the HDF5 file.
* **Geometry is not optional.** The flow builds its frequency axis from the sample
  rate, so a flow configured for 2 MS/s fed with a 2.4 MS/s stream still writes a
  plausible file, with every frequency wrong. When the flow options declare
  `samp_rate`/`sample_rate`/`fs` or `center_frequency`, `GNURadioProcessor`
  compares them with the first block and refuses the run on a mismatch.

A flow that is fed from Python must be drainable: `close_input()` marks the end of
samples and `wait_processed(n)` waits until *every* sink — the full-band one and
all channelizer outputs — has consumed what was pushed. Stopping as soon as the
first sink is satisfied truncates the channelized spectra.

## Control plane v0.2

Control uses one newline-delimited JSON request per TCP connection on port 50001.
The connection is intentionally short-lived in this version: request, response, close.
This makes the daemon stateless with respect to control clients and easy to inspect
with netcat.

Requests:

    {"cmd":"status"}
    {"cmd":"start"}
    {"cmd":"stop"}
    {"cmd":"set","center_frequency":1420000000}
    {"cmd":"set","sample_rate":2400000}
    {"cmd":"set","gain":"auto"}

Successful responses always contain `ok:true` plus the complete current state.
Errors contain `ok:false` and `error`.

The data plane remains UDP/50000. Control and data are deliberately independent.

## xarray boundary

`XArrayReader` is an optional adapter, not part of the acquisition core. It maps
raw CU8 to a Dataset with dimension `time`, data variables `i` and `q`, and an
integer `sample` coordinate. The `time` coordinate is relative to stream origin.
No FFT, calibration, resampling or spectral coordinate is created here.
