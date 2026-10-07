# Roadmap and status

Each phase ends in something usable and testable, and only advances with
documentation of the architectural decision, unit tests and at least one
end-to-end test of the new functionality.

| Phase | Milestone | Deliverable | Status |
|---|---|---|---|
| 0 | Architecture | contracts documented, types frozen | done |
| 1 | `RFClient` | notebook can drive a whole fake observation | done |
| 2 | Recorder | observations of arbitrary duration | done |
| 3 | Spectrometer | IQ → waterfall/spectrum in xarray | done |
| 4 | HoloViews | interactive notebook, xarray in | done |
| 5 | Baseline | scientifically usable HI spectrum | done |
| 6 | HI | frequency → velocity, LSRK | done |
| 7 | Hardware | Fake → RTL-SDR backend swap | code done, hardware campaign pending |
| 8 | Named measurements & calibration | catalogue, `arpls`/`cold` baselines, `processor=` | done |
| 9 | Live flow | headless GNU Radio flow → HDF5 with absolute time | done |
| 10 | Band calibration | RFI peaks, passband response, useful band, MHz axes | done |

## Release history

Phases 0–10 were delivered as the initial commit; `pyproject.toml` carries the
version, and the graph grows as the repository does.

```mermaid
---
title: rfstream - release history
---
gitGraph
    commit id: "rfstream v1.0.0" type: HIGHLIGHT
    commit id: "docs: diagrams"
```

## Phase 0 — freeze the contracts

`StreamBlock`, `Observation`, `Spectrogram` and `Spectrum` are documented in
[DATA_MODEL.md](DATA_MODEL.md) and enforced in code
(`rfstream.core`, `rfstream.observation`, `rfstream.analysis.schema`).

Exit criterion: no component needs to know another's internals — verified by the
import rules in [ARCHITECTURE.md](ARCHITECTURE.md).

## Phase 1 — `RFClient`

```python
radio = RFClient("192.168.1.40")
radio.configure(center_frequency=1_420_405_751.0, sample_rate=2.4e6, gain=40)
radio.start()
block = radio.read(65_536)
radio.stop()
```

Same API for `RFClient.fake()`. Explicit state machine, structured `status()`,
and `RFClientStateError` instead of silent misbehaviour.

## Phase 2 — recorder and observations

```python
obs = radio.observe(duration=600, output="HI_001.cu8")
```

Streaming write of the raw payload plus a JSON sidecar; memory use is independent
of duration (30 min ≈ 8.6 GB on disk at 4.8 MB/s). Raw data stays raw: no
decimation, no calibration, no hidden processing.

## Phase 3 — spectrometer

```python
waterfall = Spectrometer(nfft=4096, window="hann", integration=1.0).process(obs)
```

`power(time, frequency)` in xarray. FFT frames are carried across block
boundaries and integration is incremental, so the same object will accept a live
UDP stream (`StreamBlock` iterator) without changes.

## Phase 4 — HoloViews

```python
from rfstream.visualization import hv_baseline, hv_hi_spectrum, hv_spectrum, hv_waterfall
```

Adapters only: xarray in, HoloViews out. Panel can later add live updates without
touching the analysis code.

## Phase 5 — baseline

```python
result = remove_baseline(spectrum, method="polynomial", degree=3, mask=[...])
```

Never `spectrum -= baseline`: `power_raw`, `baseline`, `power_corrected` and
`masked` coexist, and `hv_baseline` shows data, fit, excluded channels and
residual together so it is visible when astronomical structure is being removed.

## Phase 6 — HI science

```python
hi = HISpectrum(result).to_velocity(convention="radio")
hi = hi.to_lsrk(observer, pointing)
```

Rest frequency, radio/optical/relativistic conventions and the LSRK correction are
kept separate from baseline removal, which must not depend on astronomical
coordinates.

## Phase 7 — hardware

```bash
cd daemon && make
./rfstreamd --host 192.168.1.10 --freq 1420405751 --rate 2400000 --gain auto
python examples/rtl_sdr_validation.py --host 192.168.1.10 --duration 60 \
    --ra 266.4051 --dec -28.9362 --longitude 21.4283 --latitude -30.7215
```

The staged script validates, in order: control plane, configuration, CU8
transport, packet loss, recording, spectrogram with DC-spike/RFI survey,
baseline, HI velocity and LSRK. See [HARDWARE.md](HARDWARE.md).

The field procedure itself is scripted: `examples/calibration_campaign.py`
(`make campaign`) runs the warm-up, the hot load, the cold load and the sky for one
chain, writes one product per stage plus a manifest that survives an interruption,
and repeats for the second chain after the physical swap. It refuses a moving gain,
because an AGC would destroy the relation between the two loads.

Exit criterion: `RFClient("raspberry.local")` is the only change required
relative to `RFClient.fake()`.

## Phase 8 — named measurements and calibration

```python
catalog = ObservationCatalog("observations")
radio.observe(duration=60, name="cold_load", catalog=catalog)
cold = catalog.spectrum("cold_load")

result = remove_baseline(spectrum, method="cold", cold=cold)
result = remove_baseline(spectrum, method="arpls", lam=1e5)
result = remove_baseline(spectrum, method="cold", cold=cold, hot=hot,
                         t_cold=10.0, t_hot=300.0)
```

A measurement gets a **name** and is registered, so a later step can reference
it. `arpls` removes peaks without being told where they are; `cold` uses a named
reference load and, given a hot load and the two temperatures, produces an
absolute antenna temperature. `RFClient.observe(processor=...)` is the third
piece: the acquisition can be handed to a processor instead of the raw recorder,
with `"built-in"` keeping the previous behaviour.

Exit criterion: a named cold load drives a calibration end to end, and the
processor seam is covered by unit tests that need no hardware.

## Phase 9 — live flow

```bash
make gr-info                          # which interpreter has GNU Radio
make flow-check                       # tone in, spectra out, no hardware
make flow-live                        # real mode: appliance -> flow -> HDF5
python -m gnuflow.minicorneta --output hi.h5 --duration 60 --source feeder
```

`python/gnuflow/minicorneta.py` is a headless PFB channelizer flow: no Qt, a
pluggable source (`noise`, `file` or samples pushed from Python) and an HDF5 sink
carrying **absolute UTC timestamps** and frequency axes. The application drives it
through `GNURadioProcessor`, which loads the flow by path, pushes whole CU8 blocks
as they are acquired, drains it deterministically and reads the result back.

`make flow-live` is the end-to-end case with hardware: `rfstreamd` on the
Raspberry Pi sends CU8 over UDP, `RFClient` receives it, the processor pushes the
blocks into the flow and the flow writes HDF5. A 60 s run at 2.4 MS/s (144 M
samples, 288 MB of UDP) finished with **0 packets lost**, 60 rows per spectrum and
absolute UTC timestamps, and the result is read back with `read_spectra_hdf5` from
the project venv — the two interpreters meet at the file.

The tuner is deliberately tuned 500 kHz **below** the line. The RTL-SDR has a spur
at the tuner centre, and on the 60 s product that spur measures 56.7× the noise
floor while drifting only 0.1 % between rows: it is coherent, so integration does
not average it away. Tuned at the rest frequency it would sit on the measurement;
500 kHz to the right it stays visible as a reference while the line window sits at
the floor (0.96×). See [HARDWARE.md](HARDWARE.md).

Reading that product back in the notebook (§10) shows why a band correction is not
optional for a waterfall: on this product the measured response is ~10 % higher at
+894 kHz than at the tuned centre and falls to ~40 % at the band edge, so raw
factors mix the shape of the band with the strength of a feature. That is
[phase 10](#phase-10--band-calibration).

Exit criterion: `make flow-check` passes, including the application-side path
(`RFClient` → `GNURadioProcessor` → real flow → HDF5), and `make flow-live`
records hardware into the same format.

## Phase 10 — band calibration

```python
peaks = remove_peaks(spectrum, window=101, threshold=1.5)   # DC spur, carriers
response = bandpass_response(spectrum, window=401, mask=peaks)
useful = bandpass_window(response, level=0.9)               # 90 % of the plateau
```

Three numpy functions describe the *band* instead of a line. `remove_peaks` flags
channels standing above the local median — a relative test, so it needs no noise
model, and it can run along frequency (narrow carriers) or along time (broadband
bursts). `bandpass_response` smooths the spectrum with a sliding median and
interpolates the flagged channels away, which gives the shape of the receiver.
`bandpass_window` keeps the interval around the peak of that response where it
stays above 90 % of its own **median** — the median, not the maximum, because on
an estimated response a single noisy channel above the plateau would stop the walk
immediately.

The `arpls` envelope of phase 8 turned out to be the wrong shape for this job. On
the 60 s product the ratio between the spectrum and the estimate has median 1.27
and interquartile range 0.43 for the envelope, against 1.00 and 0.02 for the
sliding median: a lower envelope leaves a pedestal and a scatter, and no `lam`
fixes that, because the shape is structural.

Measured on the same product, with the noise floor taken **inside** the useful band
(80 % of the 4096 channels, 1419.0–1420.9 MHz, rest frequency inside):

| Region | raw | calibrated |
|---|---|---|
| DC spur (±30 kHz) | 55.5× | 53.9× |
| rest line (±10 kHz) | 0.95× | 1.02× |
| strong tone (±5 kHz) | 281.6× | 246.7× |

`remove_peaks` flags 147 channels (3.6 %): the DC spur, the tone and 137 channels
in 17 narrow groups, the strongest at 14.6× the floor — all of them receiver
spurs, since this capture was taken with no antenna connected. The calibrated floor
is 1.0000 by construction and 0.985–1.013 per row over the 60 rows.

Exit criterion: the notebook's §10 reads all three figures with frequency in MHz
and the rest frequency marked, and the new functions are covered by unit tests
(`tests/test_rfi.py`, `tests/test_bandpass.py`).

## After v1.0

Deliberately deferred, in rough order of value:

1. live waterfall in Panel, fed from the same `Spectrometer`;
2. dask-backed chunked spectrograms for multi-hour observations;
3. gain calibration, then physical units in `power` (the relative shape of the
   passband is already handled in phase 10);
4. polarisation products and a second channel;
5. GPS/PPS timestamps and absolute time in the metadata.
