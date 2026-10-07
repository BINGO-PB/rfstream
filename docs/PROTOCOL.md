# Protocol

Two planes, deliberately independent:

* **Data plane** — RFStream v1 CU8 datagrams over UDP (default port 50000).
* **Control plane** — newline-delimited JSON over TCP (default port 50001).

## Data plane

All integer fields are network byte order (big endian). The payload is native
RTL-SDR CU8: `I0, Q0, I1, Q1, ...`, one byte per component.

The fixed 40-byte header:

| Offset | Size | Field | Type | Meaning |
|---|---|---|---|---|
| 0 | 4 | magic | bytes | `RFST` |
| 4 | 2 | version | u16 | protocol version, `1` |
| 6 | 2 | flags | u16 | reserved, zero |
| 8 | 8 | sequence | u64 | UDP packet counter |
| 16 | 8 | sample_index | u64 | index of the first complex sample |
| 24 | 8 | center_frequency | u64 | hertz |
| 32 | 4 | sample_rate | u32 | complex samples per second |
| 36 | 2 | nsamples | u16 | complex samples in the payload |
| 38 | 1 | format | u8 | `1` = CU8 |
| 39 | 1 | reserved | u8 | zero |

Default payload: 1400 bytes = 700 complex samples. At 2.4 MS/s this is about
3429 packets/s and 38.4 Mbit/s of IQ payload.

`sample_index` counts complex samples since the last `start`. `sequence` counts
datagrams since the last `start`. Both reset when streaming starts, which keeps a
stopped/started stream contiguous from the client point of view.

### Loss handling

The client compares sequence numbers while assembling a block and reports
`lost_packets`. Nothing is retransmitted, reordered or interpolated at this
layer. A processor may later decide to flag the gap, discard an integration or
tolerate the loss.

### Versioning

A change to this layout requires a version bump; both ends validate `magic`,
`version` and `format` and raise on mismatch. The Python client raises
`ValueError`; the daemon only ever emits version 1.

## Control plane

One request per connection: send one JSON object terminated by `\n`, read one
JSON object terminated by `\n`, close. This makes the daemon stateless with
respect to control clients and easy to drive with `netcat`.

Requests:

```json
{"cmd":"status"}
{"cmd":"start"}
{"cmd":"stop"}
{"cmd":"set","center_frequency":1420405751}
{"cmd":"set","sample_rate":2400000}
{"cmd":"set","gain":"auto"}
{"cmd":"set","gain":40.0}
```

Responses always carry `ok`; successful ones also carry the complete state:

```json
{
  "ok": true,
  "streaming": false,
  "sample_rate": 2400000,
  "center_frequency": 1420405751,
  "gain": "auto",
  "data_host": "192.168.1.10",
  "data_port": 50000,
  "format": "CU8",
  "protocol": 1,
  "samples_sent": 0,
  "packets_sent": 0,
  "control": true
}
```

Errors:

```json
{"ok":false,"error":"unknown command"}
{"ok":false,"error":"missing cmd"}
{"ok":false,"error":"set needs center_frequency, sample_rate or gain"}
```

### Semantics

| Command | Effect |
|---|---|
| `status` | report state; no side effects |
| `start` | set `streaming=true`, reset `sequence` and `sample_index` |
| `stop` | set `streaming=false`; the device keeps sampling but nothing is sent |
| `set` | apply `center_frequency`, `sample_rate` and/or `gain`, then report state |

`gain` accepts `"auto"` (AGC) or a number in dB, mapped to the nearest
tuner-supported step.

```{warning}
`configure()` in the Python client refuses to run while streaming. Settings may
be changed in `CONFIGURED` state, which is what the daemon's `set` handler also
assumes for a rate change: `rtlsdr_reset_buffer()` is called around the change.
```

## Client mapping

| Python | Protocol |
|---|---|
| `RFClient.connect()` / `status()` | `{"cmd":"status"}` |
| `RFClient.configure(...)` | `{"cmd":"set", ...}` |
| `RFClient.start()` | bind UDP, then `{"cmd":"start"}` |
| `RFClient.stop()` | `{"cmd":"stop"}`, then close the UDP socket |
| `RFClient.read()` | UDP datagrams reassembled into a `StreamBlock` |

The data socket is bound *before* `start` is sent, so the first datagram is never
lost to a race.

## Daemon flags

```bash
./rfstreamd --host 192.168.1.10 --port 50000 \
            --freq 1420405751 --rate 2400000 --gain auto \
            --control-host 0.0.0.0 --control-port 50001
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | required | destination IP of the data plane |
| `--port` | 50000 | destination UDP port |
| `--freq` | 1420000000 | centre frequency, Hz |
| `--rate` | 2400000 | sample rate, samples/s |
| `--gain` | `auto` | `auto` or dB |
| `--device` | 0 | RTL-SDR index |
| `--control-host` | 0.0.0.0 | control bind address |
| `--control-port` | 50001 | control TCP port |
| `--no-control` | off | disable the control plane |
| `--autostart` | off | stream immediately, ignoring `start` |

`--autostart` exists for compatibility with the pre-control daemon: without it,
the daemon waits for `{"cmd":"start"}`.
