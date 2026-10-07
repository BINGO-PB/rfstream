# Design notes — v0.1

## Principles

1. Raspberry Pi is an acquisition appliance, not a DSP node.
2. Preserve RTL-SDR native CU8 on the wire.
3. UDP loss is observable, never hidden by retransmission.
4. Relative sample position is represented by `sample_index`.
5. Absolute hardware time is explicitly out of scope for RTL-SDR v0.1.
6. Processor code depends on `RFStream`/`StreamBlock`, not on the source.
7. Protocol changes require a version bump.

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
