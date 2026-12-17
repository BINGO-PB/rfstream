# rfstream v0.1

[![CI](https://github.com/BINGO-PB/rfstream/actions/workflows/ci.yml/badge.svg)](https://github.com/BINGO-PB/rfstream/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

Minimal RF acquisition and streaming stack for:

- Raspberry Pi 3B+
- RTL-SDR at 2.4 MS/s
- UDP transport of native CU8 IQ
- Soapy-like Python client API
- UDP, file and fake sources
- Fake source: white noise + Gaussian spectral signal

## Architecture

    RTL-SDR -> rfstreamd (C) -> UDP -> UDPDevice ----\
                                                      \
    .cu8 + .json -----------> FileDevice -------------> RFStream -> Processor
                                                      /
    noise + Gaussian -------> FakeDevice ------------/

The Raspberry performs no DSP. It reads native RTL-SDR CU8 blocks, adds a
small versioned header, and sends UDP datagrams.

## Wire protocol v1

All integer fields are network byte order (big endian). Payload is native
RTL-SDR CU8: `I0,Q0,I1,Q1,...`.

The fixed 40-byte header contains:

| Field | Type | Meaning |
|---|---|---|
| magic | 4 bytes | `RFST` |
| version | u16 | protocol version = 1 |
| flags | u16 | reserved |
| sequence | u64 | UDP packet sequence |
| sample_index | u64 | first complex sample in packet |
| center_frequency | u64 | Hz |
| sample_rate | u32 | complex samples/s |
| nsamples | u16 | complex samples in payload |
| format | u8 | 1 = CU8 |
| reserved | u8 | zero |

Default payload is 1400 bytes = 700 complex samples. At 2.4 MS/s this is
about 3429 packets/s and 38.4 Mbit/s of IQ payload.

## Python API

```python
from rfstream import RFDevice

dev = RFDevice("fake://")
dev.set_sample_rate(2.4e6)
dev.set_center_freq(1420e6)

stream = dev.setup_stream("CU8")
stream.start()
block = stream.read(65536)
print(block.samples, block.metadata)
stream.stop()
```

Sources:

```python
RFDevice("fake://")
RFDevice("file:///data/capture.cu8")
RFDevice("udp://0.0.0.0:50000")
```

For a file source, metadata is read from a sidecar JSON with the same stem,
for example `capture.cu8` + `capture.json`.

## Fake source

The default fake source produces complex white noise whose spectral power is
augmented by a Gaussian component. The Gaussian is generated in frequency
space with random complex coefficients and transformed to time-domain IQ.

Defaults:
- sample rate: 2.4 MHz
- center frequency: 1420 MHz
- Gaussian center: 1420.40575 MHz
- Gaussian FWHM: 50 kHz

The public output is CU8, matching RTL-SDR transport.

## Build daemon

On Raspberry Pi OS:

```bash
sudo apt install build-essential librtlsdr-dev
cd daemon
make
./rfstreamd --host 192.168.1.10 --port 50000 \
  --freq 1420000000 --rate 2400000 --gain auto
```

`--gain auto` enables RTL-SDR automatic gain. A numeric gain is specified in
dB and is mapped to the nearest tuner-supported value.

## Install client

```bash
python -m pip install -e .
```

Run:

```bash
python examples/read_fake.py
python examples/read_udp.py
```

## Scope of v0.1 (historical baseline)

Included:
- CU8 transport
- sequence/sample counters
- packet loss detection
- RTL-SDR daemon
- UDP/File/Fake devices
- common StreamBlock
- basic tests

Deliberately not included *at the time*:
- FFT/PFB
- PSD/integration
- HDF5/xarray
- PPS/GPSDO
- retransmission
- packet reordering
- remote control protocol
- multiple RF channels

Most of those landed later; [docs/ROADMAP.md](docs/ROADMAP.md) is the current
status, and "Named measurements, calibration and the live flow" below covers the
most recent phases.

## Named measurements, calibration and the live flow

Measurements can be **named** and registered, so a later step can reference them
by name — which is what calibration needs:

```python
from rfstream import ObservationCatalog, RFClient, remove_baseline

catalog = ObservationCatalog("observations")
radio = RFClient("192.168.10.2")
radio.configure(center_frequency=1_420_405_751.0, sample_rate=2.4e6, gain=40)
radio.start()
radio.observe(duration=60, name="cold_load", catalog=catalog)
radio.stop()

cold = catalog.spectrum("cold_load")
result = remove_baseline(spectrum, method="cold", cold=cold)  # bandpass removed
result = remove_baseline(spectrum, method="arpls", lam=1e5)  # peaks removed, no mask
```

The baseline models are `polynomial`, `median`, `arpls` (lower envelope, no mask
needed) and `cold` (a reference load; with a hot load and both temperatures it
yields an absolute antenna temperature).

The *band* itself is described by three numpy functions: `remove_peaks` flags the
narrow peaks that are not band (a DC spur, a carrier, or a broadband burst, along
frequency or time), `bandpass_response` estimates the shape of the receiver with a
sliding median of the peaks-removed spectrum, and `bandpass_window` selects the
interval where that response stays above 90 % of its own median:

```python
from rfstream.analysis import bandpass_range, bandpass_response, bandpass_window, remove_peaks

peaks = remove_peaks(spectrum, window=101, threshold=1.5)
response = bandpass_response(spectrum, window=401, mask=peaks)
useful = bandpass_window(response, level=0.9)
low, high = bandpass_range(spectrum.frequency.values, useful)
```

A live acquisition can be handed to a processor instead of the raw recorder:

```python
from rfstream import GNURadioProcessor

processor = GNURadioProcessor("python/gnuflow/minicorneta.py", "hi_001.h5")
result = radio.observe(duration=300, processor=processor)  # or processor=Spectrometer(...)
result.fullband.power.dims  # ('time', 'frequency')
result.fullband.timestamp  # absolute UTC seconds
```

The GNU Radio flow is headless (no Qt), takes its source as a parameter
(`noise`, `file`, or samples pushed from Python) and writes HDF5 with absolute
UTC timestamps and frequency axes. Verify it without hardware:

```bash
make flow-check          # tone in -> spectra out, incl. the processor path
```

## Calibration campaign

The acquisition half of a receiver calibration is scripted: a warm-up, a hot load,
a cold load and 30 minutes of sky, each for a known time, with one HDF5 product per
stage under `observations/campaign/<UTC date>_<host>/` and a manifest that indexes
them. Two chains (polarisations) are measured one after the other, swapping the
chain physically on the same dongle:

```bash
make campaign CAMPAIGN_ARGS="--dry-run --chain v --chain h"   # schedule only
make campaign CAMPAIGN_ARGS="--chain v --chain h --t-hot 300 --t-cold 10"
```

`CalibrationCampaign` drives the client and the flow, so the same sequence runs
against `RFClient.fake()` in rehearsal and in tests. A campaign refuses to run with
`gain="auto"`: an AGC would follow the load change and destroy the relation between
the two loads. The products are full waterfalls — integrate them and use
`hot_cold_calibration` and `remove_baseline(method="cold", ...)` to get temperatures.
See [docs/HARDWARE.md](docs/HARDWARE.md).

## Hardware-free end-to-end development

Install with the optional adapters:

```bash
python -m pip install -e '.[xarray,viz,astro,hdf5]'
```

Terminal 1 — simulated Raspberry/control+UDP server:

```bash
rfstream-fakeserver --data-host 127.0.0.1
```

Terminal 2 — control + receive as xarray:

```bash
python examples/remote_fake_xarray.py
```

The control protocol is newline-delimited JSON over TCP port 50001. The data
plane remains RFStream v1 CU8 over UDP port 50000.
