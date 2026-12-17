# Data model

Five objects make up the whole contract. Three live in Python, two are xarray
datasets.

## `StreamBlock` — acquisition contract

```python
StreamBlock(
    samples:      uint8 | int16 ndarray, (N, 2)  # I, Q — CU8 from the daemon,
                                               # CI16 from a USRP
    sample_index: int                           # first sample, from stream origin
    sample_rate:  float                         # samples/s
    center_frequency: float                     # Hz
    sequence:     int | None                    # first packet sequence
    lost_packets: int                           # gaps seen while assembling
    metadata:     Mapping[str, Any]             # source annotations
)
```

Two sample formats share the contract:

| Format | dtype | Who produces it | Why |
|---|---|---|---|
| `CU8` | `uint8` | `rfstreamd`, the fake source, recorded files | the RTL-SDR wire format |
| `CI16` | `int16` | the USRP backend | 12 effective bits: casting a quiet USRP input to 8 bits leaves one or two codes and the quantisation noise flattens the integrated spectrum |

`block.format` reports which one the block carries, and
`rfstream.analysis.samples_to_complex` decodes either.

Derived, read-only properties: `nsamples`, `nbytes`, `duration`, `time_offset`,
`last_sample_index`, `sample_format`.

Nothing scientific enters this object. It is validated on construction: shape,
dtype, non-negative index and loss, positive sample rate.

## `Observation` — recording contract

```text
Observation
├── metadata          ObservationMetadata
│   ├── source, sample_format
│   ├── start, stop          (UTC, timezone aware)
│   ├── sample_rate, center_frequency, gain
│   ├── sample_count, packet_loss, blocks
│   ├── data_file, data_bytes
│   ├── protocol_version, software_version
│   └── extra                (observation_id, pointing, ...)
├── path              payload path, or None when in memory
└── samples           in-memory array, or None when disk backed
```

Two possible homes for the data:

* **disk** — `HI_001.cu8` plus `HI_001.json`, written streaming by `Recorder`;
* **memory** — `observe()` without `output`, for tests and diagnostics.

`Observation.read(n)` and `Observation.iter_blocks(n)` replay either form through
the same interface, so downstream code cannot tell them apart.

### Sidecar schema

```json
{
  "schema": "rfstream.observation",
  "schema_version": 1,
  "software_version": "1.0.0",
  "protocol_version": 1,
  "source": "udp",
  "format": "CU8",
  "start": "2026-09-26T22:00:00+00:00",
  "stop": "2026-09-26T22:05:00+00:00",
  "sample_rate": 2400000.0,
  "center_frequency": 1420405751.0,
  "gain": 40.0,
  "sample_count": 720000000,
  "packet_loss": 12,
  "blocks": 2747,
  "data": {"file": "HI_001.cu8", "bytes": 1440000000},
  "extra": {"observation_id": "HI_001", "target": "raspberry.local"}
}
```

The sidecar starts with `"stop": null` and is rewritten atomically while
recording, so a crash still leaves a usable description. Unknown schema versions
are rejected rather than guessed at.

## `ObservationCatalog` — named measurements

An `Observation` is identified by its files; a **name** is what a script or an
operator uses to refer to it later. `ObservationCatalog` maps names to
observations on disk and keeps a small JSON index (`catalog.json`) rewritten
atomically, so a measurement can be recalled by name — which is what a
calibration step needs when it has to reference "the cold load".

```python
catalog = ObservationCatalog("observations")
catalog.register("cold_load", Observation.from_path("cold.cu8"))
cold = catalog.spectrum("cold_load")     # integrated 1-D spectrum
```

```text
<root>/
├── catalog.json          # index: name → data_file, geometry, timestamps
├── cold_load.cu8         # payload
└── cold_load.json        # sidecar (schema: rfstream.observation)
```

`sync()` adopts recordings made before the catalogue existed by scanning the
sidecars. A name is validated (`validate_name`) before it reaches the filesystem,
so a name can never escape the catalogue root.

## `Spectrogram` — waterfall contract

```text
<xarray.Dataset>
dimensions:
    time       (seconds from the start of processing)
    frequency  (absolute sky frequency, Hz)
coordinates:
    time, frequency, sample (absolute stream index of each row)
variables:
    power(time, frequency)     float64
    n_spectra(time)            spectra averaged into each row
attributes:
    sample_rate, center_frequency, nfft, window, overlap,
    integration_time, integration_time_actual, spectra_per_row, hop_samples,
    frequency_resolution, scale, remove_dc, format, processing,
    software_version, observation_id, source, protocol_version,
    lost_packets, samples_processed, discarded_samples, blocks
```

Power conventions, selected with `Spectrometer(scale=...)`:

| `scale` | Value | Use |
|---|---|---|
| `relative` (default) | `|X|² / (Σw)²` | uncalibrated, constant input gives its mean square |
| `psd` | `|X|² / (fs · Σw²)` | power per hertz, ready for a future calibration |

Neither is calibrated in physical units; `relative` is the honest "ADC counts
squared" scale, and both are documented on the dataset itself.

## `Spectrum` — baseline result contract

```text
<xarray.Dataset>
dimension:
    frequency
coordinates:
    frequency, velocity (when HI conversion has been applied)
variables:
    power_raw(frequency)          # never overwritten
    baseline(frequency)
    power_corrected(frequency)
    masked(frequency)             # True = excluded from the fit
    temperature(frequency)        # only after a hot/cold calibration
attributes:
    baseline_method, baseline_degree / baseline_window / baseline_lam,
    calibration, baseline_reference, baseline_scale, calibration_gain,
    system_temperature, baseline_n_channels, baseline_n_fit,
    baseline_n_excluded, plus the input attributes
```

`power_raw` is always preserved. There is deliberately no API that mutates a
spectrum in place: `spectrum -= baseline` cannot happen through this library.

`baseline_method` states how the baseline was obtained:

| Method | Baseline | Needs to know the line |
|---|---|---|
| `polynomial` | polynomial fit on the non-masked channels | yes (mask it) |
| `median` | sliding median on the non-masked channels | yes (mask it) |
| `arpls` | lower envelope from asymmetric reweighted penalised least squares | **no** |
| `cold` | a reference measurement on a calibration load, scaled and subtracted | **no** |
| `none` | zero | — |

`arpls` follows the *lower envelope* of the spectrum, so peaks are removed
without being masked (Baek et al. 2015). Being an envelope, it settles a few
sigma below the mean level — about $-3\sigma$ on a pure Gaussian floor — so
`power_corrected` carries a small positive pedestal. That is deliberate: it is
what makes the method insensitive to lines. It also means `power_corrected` is
not calibrated in flux, which it never was.

`cold` uses a *named measurement* as the reference: with a cold load alone it
removes the instrumental bandpass; giving a hot load and the two physical
temperatures as well turns the result into an absolute antenna temperature in
`temperature` via the Y-factor relation
$G = (P_{\rm hot} - P_{\rm cold})/(T_{\rm hot} - T_{\rm cold})$,
$T_{\rm sys} = P_{\rm cold}/G - T_{\rm cold}$. Note that $G$ is *per channel*,
because it is measured through the instrument bandpass: `system_temperature` and
`temperature` are bandpass-free, `calibration_gain` is not, so only the first two
are worth quoting.

## Band contract — peaks, response and useful band

Three numpy functions (no `Dataset`, no xarray) describe the *band* instead of a
line:

| Function | Returns | Meaning |
|---|---|---|
| `remove_peaks(values, axis=...)` | boolean mask | channels standing above the local median by a factor: a DC spur, a carrier, a broadband burst |
| `bandpass_response(values, window=..., mask=...)` | array | the spectrum smoothed with a sliding median, masked channels interpolated away: the shape of the receiver |
| `bandpass_window(response, level=0.9)` | boolean mask | the interval around the peak of the response where it stays above `level` times its **median** |
| `bandpass_range(frequency, mask)` | `(low, high)` | the interval selected by that mask, for a plot or a slice |

`remove_peaks` is the RFI mask producer: the test is one-sided and *relative* to
the local level, so it needs no noise model and works on any power scale, along
frequency (narrow-band carriers) or along time (broadband impulsive bursts).
`bandpass_window` walks outwards from the peak of the response instead of
thresholding channel by channel, which keeps the result a single interval; it
therefore assumes a single-lobe response, which is what one tuner produces.

The response is deliberately *not* an `arpls` envelope. Measured on the 60 s
product, the ratio between the spectrum and the estimate has median 1.27 and
interquartile range 0.43 for the envelope, against 1.00 and 0.02 for the sliding
median: a lower envelope is the wrong shape for an instrumental response, and no
choice of `lam` changes that.

## HI spectrum contract

`HISpectrum` adds astronomy semantics to a `Spectrum`:

| Attribute | Values |
|---|---|
| `rest_frequency` | default `1420405751.768` Hz |
| `convention` | `radio`, `optical`, `relativistic` |
| `frame` | `topocentric`, `lsrk` |

The **frequency coordinate stays topocentric**; the `velocity` coordinate states
in its attributes which definition and frame it uses
(`velocity_convention`, `velocity_frame`, `rest_frequency`,
`lsrk_correction_km_s`). This keeps the recorded meaning of a channel
unambiguous, and makes the LSRK correction auditable after the fact.

Velocity definitions, with `r = f_rest / f_obs`:

| Convention | Velocity |
|---|---|
| `radio` | $v = c\,\left(1 - f_{\rm obs}/f_{\rm rest}\right)$ |
| `optical` | $v = c\,\left(f_{\rm rest} - f_{\rm obs}\right)/f_{\rm obs}$ |
| `relativistic` | $v = c\,\left(f_{\rm rest}^2 - f_{\rm obs}^2\right)/\left(f_{\rm rest}^2 + f_{\rm obs}^2\right)$ |

Positive velocity means recession in all three.

## HDF5 spectra file

Processed spectra from a live flow are small and naturally two-dimensional, so
they are written to HDF5 instead of CU8. The acquisition layer already carries
*relative* time (`sample_index`); this file is what adds **absolute** time.

```text
/                                   attrs: schema, software_version, created, ...
/fullband/                          attrs: kind, name, center_frequency, sample_rate,
                                              n_channels, rows
    frequency(n)                    fixed at creation, Hz
    power(rows, n)                  growable, integrated power
    timestamps(rows)                growable, UTC seconds since the epoch
    n_spectra(rows)                 growable, FFT frames per row
/channels/<name>/                   same datasets, one group per channelizer output
```

Reading the file back yields one `Spectrogram` per group: `time` is derived as
`timestamps - timestamps[0]`, and the absolute coordinate is kept as
`timestamp`. `read_spectra_hdf5` builds those datasets through the same
`spectrogram_dataset` contract used everywhere else, so nothing downstream needs
to know the file came from HDF5.

Every write is serialised by a lock: a GNU Radio flow runs each block in its own
thread, and several sinks share one file.

## `Processor` — processing seam

`RFClient.observe(processor=...)` hands the bounded acquisition to any object with
`process(blocks, *, observation_id, progress)`. `"built-in"` (the default) is the
raw recorder described above.

| Processor | Product |
|---|---|
| `"built-in"` | raw `Observation` (`*.cu8` + JSON sidecar) |
| `Spectrometer` | `power(time, frequency)` dataset |
| `GNURadioProcessor` | a flow's HDF5 output, read back as `FlowResult` |

A `GNURadioProcessor` is parameterised by the **flow** it runs
(`flow="python/gnuflow/minicorneta.py"`), so the DSP is a file, not a code path
inside the library. A flow module only has to expose
`build_flow(output, **options)` returning an object with `start()`, `push()`,
`close_input()`, `wait_processed()`, `close()` and `report()`.

## Units and dimensions

| Quantity | Unit | Where |
|---|---|---|
| frequency | Hz | coordinates, `center_frequency`, metadata |
| time | s | `time` coordinate, relative to processing start |
| sample rate | samples/s | attributes and metadata |
| power | ADC counts² (uncalibrated) | `power`, `power_raw`, ... |
| temperature | K | `temperature` (hot/cold calibration) |
| absolute time | s since 1970-01-01T00:00:00Z | `timestamp` coordinate, HDF5 `timestamps` |
| velocity | km/s | `velocity` coordinate |
| sample index | complex samples | `sample` coordinate, `sample_index`, `StreamBlock` |
