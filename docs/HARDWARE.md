# Hardware: RTL-SDR

Everything above the acquisition layer has been developed and tested against the
fake source. Bringing up the hardware is therefore a *backend validation*, not the
start of development: the only change in a notebook is the target string.

## 0. Find the hardware

`rfstream.discovery` is the only place that looks for hardware; clients and
applications consume its result instead of probing on their own.

```python
from rfstream import Credentials, DiscoveryConfig, discover_sources

config = DiscoveryConfig(
    subnets=("192.168.10.0/24",),        # empty scans the local interfaces
    timeout=1.0,                          # per host
    ssh_timeout=10.0,                     # ceiling of one ssh inspection
    uhd_timeout=10.0,                     # uhd_find_devices broadcasts and waits
    credentials=Credentials(              # only used for the ssh inspection
        username="uirapuru",
        key_path="~/.ssh/id_ed25519",
    ),
)
for source in discover_sources(config, use_cache=False):
    print(source.kind, source.target, source.details)
```

Four families are reported, in this order:

| `kind` | How it is found | Target produced |
|---|---|---|
| `fake` | always present | `fake://` |
| `rtlsdr-local` | RTL-SDR on this machine's USB bus (sysfs, no root) | `tcp://127.0.0.1:50001` |
| `uhd` | `pyuhd` or the `uhd_find_devices` CLI | `uhd://<addr>` |

### Installing `pyuhd`

`pip install uhd` only works on Windows: those are the only wheels the project
publishes. On Linux the bindings are built together with UHD, so link them into
the virtualenv:

```bash
scripts/link_pyuhd.sh                 # usa .venv do repositório ou $VIRTUAL_ENV
scripts/link_pyuhd.sh /caminho/venv
UHD_PYTHON_SITE=/opt/uhd/lib/python3.12/site-packages scripts/link_pyuhd.sh
```

The script symlinks only `uhd/` and `libpyuhd*.so`, so the virtualenv keeps its
own numpy (the bindings must be built for the same numpy major version). Without
`pyuhd`, `uhd://` cannot stream and discovery falls back to the CLI, which then
has to be on `PATH`.
| `rtlsdr-host` | control plane answering on TCP 50001, or a host whose ssh inspection finds the dongle or the binary | `tcp://<host>:50001` |

The network is swept once: each worker asks the control plane for `status` and,
when credentials are configured, records whether port 22 is open. Hosts that
stay silent but accept ssh are then inspected read-only (`command -v rfstreamd`,
`systemctl is-active rfstreamd`, the USB ids of the dongle and the host's own
`uhd_find_devices`), capped by `max_ssh_hosts` so a busy lab network does not
become dozens of logins.

A USRP behind another host is therefore reported as **`uhd://`**, not as
`tcp://`: the daemon there drives the dongle, while the radio is a UHD device.
A host that has both produces both entries.

### The `uhd://` target

UHD addresses devices differently depending on the transport, so discovery
builds the target from what `uhd_find_devices` actually reported:

| Device reported | Target |
|---|---|
| `addr: 192.168.10.50` (networked) | `uhd://192.168.10.50` |
| `serial: E3R2XYZ` only (USB) | `uhd://?args=serial=E3R2XYZ` |
| nothing (single local device) | `uhd://` |

`uhd://local` — what an empty address used to produce — became `addr=local` and
opened nothing.

### When the radio does not show up

```bash
python -m rfstream.discovery --subnet 192.168.10.0/24 --addr 192.168.10.150
```

The report prints the local addresses, the ARP table, duplicated MACs, the UHD
enquiry (binary, FPGA images, devices) and the sources that were actually built.
Two failures it makes obvious:

* **fixed address outside the broadcast**: UHD discovers by broadcast, which does
  not cross subnets. List the address in `uhd_addrs` (or `--addr`) and UHD is
  asked about it directly.
* **address clash**: a USRP whose fixed IP belongs to another machine (typically
  the appliance) answers ARP but never UHD. Discovery flags it as a conflict and,
  when the device has a serial, targets `uhd://?args=serial=<serial>`, which does
  not depend on the IP at all.

### USRP2 / N-Series: fixed address and FPGA images

USRP2, N200 and N210 keep their IP in the motherboard EEPROM, so nothing but
that address can find them. Two preconditions bite before the address matters:

* **the FPGA image must come from the same UHD build.** A source build in
  `/usr/local` looks for images in `/usr/local/share/uhd/images`; when they were
  installed by the distribution package they live in `/usr/share/uhd/images`.
  Discovery exports `UHD_IMAGES_DIR` for you, and the device itself needs its
  own copy:

  ```bash
  uhd_images_downloader -i ~/uhd-images -t 'usrp2_n.*'
  uhd_image_loader --args="type=usrp2,addr=192.168.10.2"
  ```

* **a power cycle after the write.** The FPGA is loaded from the SD card at
  boot; until the radio restarts every tool reports
  `Expected FPGA compatibility number 11, but got 8`.

Changing the address:

```bash
scripts/usrp_set_ip.sh 192.168.10.2 192.168.10.13
```

The script downloads the images when missing, stops until the device is
compatible, compiles `usrp_burn_mb_eeprom` when it is not installed and verifies
the new address. Choose an address nobody else uses: a radio sharing the
appliance's IP answers ARP only half of the time, which reads as "sometimes the
USRP is not detected". Afterwards, either leave the radio on the lab subnet or
list it explicitly:

```toml
[discovery]
uhd_addrs = ["192.168.10.13"]
```

```bash
# what a daemon answers, without python
printf '{"cmd":"status"}\n' | nc 192.168.10.2 50001
```

Credentials never travel in `argv`: a password goes through `SSHPASS` (needs
`sshpass`), a key through `-i`, and `Credentials.password` is excluded from
`repr`. Discovery never starts, stops or reconfigures anything — an inspection
that fails only shrinks the result list.

## 1. Build and install the daemon

The binary links against the target's librtlsdr, so it is built *there*; the
workstation only ships the source. `daemon/Makefile` wraps both steps:

```bash
# from the workstation, needs passwordless sudo on the acquisition host
make -C daemon deploy          # rsync the source and build on the host
make -C daemon install-remote  # /usr/local/bin/rfstreamd + systemd unit
```

A manual build on the host is equivalent:

```bash
sudo apt install build-essential librtlsdr-dev
cd daemon
make                # produces ./rfstreamd
```

The daemon performs no DSP. It reads CU8 blocks, adds the 40-byte RFStream v1
header and sends datagrams at the pace dictated by the sample rate.

## 2. Run it as a service

`install-remote` enables `rfstreamd.service` (unit in `daemon/systemd/`). The
arguments live in `/etc/default/rfstreamd`, so they survive redeploys:

```bash
RFSTREAMD_ARGS="--host 192.168.10.100 --freq 1420405751 --rate 2400000 --gain auto"
```

`--host` is where the *data* goes: the machine running the notebook. The control
plane listens on TCP 50001 and the data plane sends to UDP 50000, so **both ports
must be allowed by the host firewall for that address**:

```bash
sudo ufw allow from 192.168.10.100 to any port 50001 proto tcp comment "rfstream control"
sudo ufw allow from 192.168.10.100 to any port 50000 proto udp comment "rfstream data"
```

```{note}
Without `--autostart` the daemon waits for `{"cmd":"start"}`. `RFClient.start()`
sends it for you and `RFClient.configure()` sends `set`; the daemon accepts both
for its whole lifetime. `--autostart` only exists for compatibility with the
pre-control daemon.
```

Check it by hand if you like:

```bash
printf '{"cmd":"status"}\n' | nc 192.168.10.2 50001
rfstreamd --help
```

```{warning}
Any other RTL-SDR consumer on the host must be stopped first: the tuner is
exclusive. On `uirapuru` the `callisto` unit cannot start at all (`User=` points
at an account that does not exist) and has been disabled, but a working
e-Callisto install would otherwise fight for the device.
```

```{note}
The kernel's `dvb_usb_rtl28xxu` module claims the dongle at boot; librtlsdr
detaches it inside `rtlsdr_open` (`Detached kernel driver` in the journal), so no
blacklist is needed. `rtl_test -t` legitimately fails with
`[R82XX] PLL not locked!` on an R820T tuner because it probes for an E4000; run
`rtl_test` without `-t` instead.
```

## 3. Validate the stack, in order

```bash
python examples/rtl_sdr_validation.py \
    --host 192.168.10.2 --duration 60 \
    --ra 266.4051 --dec -28.9362 \
    --longitude 21.4283 --latitude -30.7215 --height 1050
```

The script walks the same stages the pipeline does and prints a PASS/FAIL report:

| Stage | What it proves | Typical expectation |
|---|---|---|
| control plane | the daemon answers with structured status | `protocol=1`, plausible fc/fs |
| configuration | `set` was applied | reported fc/fs match the request |
| streaming | CU8 arrives at the right rate | ~2.4 MS/s, < 1 % loss |
| recording | raw data plus sidecar are consistent | `bytes == 2 × sample_count` |
| spectrogram | FFT chain is sane | finite power, expected channel count |
| DC spike / RFI | known artefacts are visible and located | centre spike above median |
| baseline | fit removes instrumental structure | relative spread decreases |
| HI velocity | the axis has the right scale and direction | decreasing velocity, km/s |
| LSRK | frame correction is applied and recorded | `|correction| < 60 km/s` |

Run it with `--fake` first: a failure there is a software bug, not a hardware one.

### Real mode with the GNU Radio flow

The staged script validates the Python stack. To run the *processing* flow on
hardware — the path the instrument will use — the flow and the client meet in one
process:

```bash
make gr-info    # which interpreter has GNU Radio (it is not the project venv)
make flow-live  # 2 s from 192.168.10.2 -> flow -> observations/gnuflow_live.h5
make flow-live FLOW_LIVE_ARGS="--duration 60 --integration 1 --output /tmp/hi.h5"
```

The flow writes spectra for the full band and for every channelizer output, each
with its frequency axis and absolute UTC timestamps. What to check in its report:

| Item | Expectation |
|---|---|
| packet loss | 0, or a few at the start while the socket binds |
| fullband span | `fc ± fs/2`, so ±1.2 MHz at 2.4 MS/s |
| channel width | `fs/num_chans`, so 480 kHz with five channels |
| rows | `duration / integration`, plus a short final row |

The flow must be told the real geometry (`samp_rate`, `center_frequency`): a flow
built for the wrong rate still writes a plausible file, with *every* frequency
wrong. `GNURadioProcessor` refuses that combination instead of recording it.

Reading the result back needs only the project venv:

```bash
.venv/bin/python -c "from rfstream.hdf5 import read_spectra_hdf5 as r; print(sorted(r('observations/gnuflow_live.h5')))"
```

## 4. Expected first light

A 60 s observation at 2.4 MS/s writes 288 MB. With `nfft=4096` and
`integration=1 s`, the waterfall has about 60 rows × 4096 channels and the
integrated spectrum shows:

* a strong narrow spike in the centre channel (DC offset of the tuner);
* one or more narrow RFI lines, often at the band edges;
* a gently sloped bandpass shape from the tuner and the antenna;
* an HI line only if the antenna, the pointing and the gain are good.

None of the first three are signal. A baseline can only model smooth structure, so
it cannot remove the DC spike: the fix is the *tuning*. Tune the tuner **below**
the line so the line lands to the right of the centre, on clean spectrum, and the
spike stays visible at 0 Hz as a reference of what is being avoided.
`examples/gnuflow_live.py` (and the notebook) do that by default: the HI rest
frequency minus 500 kHz — about one channelizer channel, wide enough to clear the
spike and still inside the best-placed filter-bank output.

## 5. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `rtlsdr_open failed: -3` | device busy or permissions | stop other SDR software, fix udev rules |
| no datagrams arrive | wrong `--host`, firewall, wrong port | check `status` on the control port first |
| large `packet_loss` | network congestion, small rcvbuf | lower the rate, use a wired link, raise `SO_RCVBUF` |
| rate far below requested | USB 1.1 hub, SD-card bottleneck on the Pi | use a USB 2.0 port, reduce the sample rate |
| spectrum saturated | gain too high | `gain="auto"` or a lower dB value |
| `Connection refused` on TCP 50001 after a while | the dongle dropped off the bus and the daemon exited | check the USB port current limit — see below |
| tuner warm / drops after minutes | power supply or thermals | better PSU, heatsink |
| DC spike dominates the spectrum | inherent to direct-conversion tuners | `Spectrometer(remove_dc=True)` for display, or mask the centre channel |

### When the dongle falls off the bus

The RTL-SDR draws more current than a Raspberry Pi grants its USB ports by
default: the limit is **600 mA**, and when the dongle goes over it the port
switch trips, the rail sags with it, and the kernel logs both ends of the event:

```
hwmon hwmon1: Undervoltage detected!
usb 1-1.1-port2: over-current change #1
usb 1-1.2: USB disconnect, device number 4
```

Every pending transfer then reports the failure at once, librtlsdr cancels the
read and `rtlsdr_read_async` returns `-5`. On `uirapuru` that happened two and a
half minutes into an acquisition, and the daemon was gone for good.

The fix is to raise the port limit to 1.2 A — `max_usb_current=1` on a Pi 3B+
(`usb_max_current_enable=1` on a Pi 4/5), in the last `[all]` section so no
`[pi4]`/`[cm4]` filter swallows it:

```
# /boot/firmware/config.txt
[all]
max_usb_current=1
```

Measured on `uirapuru`, same dongle and same supply, before and after:

| Window | `Undervoltage` lines | `over-current` lines |
|---|---|---|
| 35 min before, mostly idle | 52 | 8 |
| 3 min of continuous 2.4 MS/s acquisition after | 0 | 0 |

So the "under-voltage" was a *consequence* of the current limit tripping, not a
weak supply: the sag was the port protector doing its job. Check the supply before
blaming it — but judge the result from the journal, not from the flag.
`vcgencmd get_throttled` is latched in the PMIC and survives a soft reboot:
`uirapuru` kept reporting `0x50005` unchanged across one, while the journal showed
a single event at boot and none under load. Only a full power cycle clears it.

| Bit | Meaning |
|---|---|
| `0x1` | under-voltage now |
| `0x4` | throttled now |
| `0x10000` | under-voltage has occurred |
| `0x40000` | throttling has occurred |

### When restarting the daemon is not enough

Systemd restarts `rfstreamd` on any non-zero exit (`Restart=on-failure`, with
`StartLimitIntervalSec=0` so a flapping dongle never pushes the unit into
`failed`). That handles the *process*. It does not handle the *port*: after an
over-current trip the device is still bound to a driver that cannot talk to it,
and `rtlsdr_open` keeps failing until the USB port itself is reset:

```
echo -n 1-1.4 | sudo tee /sys/bus/usb/drivers/usb/unbind
sleep 2
echo -n 1-1.4 | sudo tee /sys/bus/usb/drivers/usb/bind
```

Do that from the client rather than by hand — the port name moves when the Pi is
re-cabled, so the helper looks the dongle up by vendor/product id:

```bash
python -m rfstream.usb                 # list what is plugged in
python -m rfstream.usb --reset --dry-run
python -m rfstream.usb --reset --escalate
```

`--escalate` falls back to `sudo -n` (passwordless on `uirapuru`), and the reset
refuses to touch anything it cannot identify: a device is matched by
`idVendor`/`idProduct` (`0bda:2832`, `0bda:2838`), never by bus number.

A practical recovery sequence after a dropout:

1. `python -m rfstream.usb --reset --escalate`;
2. `systemctl status rfstreamd` (it should already be `active` again);
3. `python examples/rtl_sdr_validation.py --host 192.168.10.2` — if this passes,
   the hardware is back and the interruption was a power event, not a software
   bug.

## 6. Calibration campaign: warm-up, hot, cold, sky

The staged script above validates the stack. The *calibration campaign* is the
acquisition that gives the spectra physical meaning: a hot load, a cold load and
the sky, measured back to back with the same fixed gain and tuning.

For one chain:

| Stage | Time | Operator action | Product |
|---|---|---|---|
| `warmup` | 10 min | power the receiver on the **final** tuning and gain and leave it streaming | — |
| `hot` | 10 min | hot load at the receiver input | `<chain>_hot.h5` |
| `cold` | 10 min | cold load at the receiver input | `<chain>_cold.h5` |
| `sky` | 30 min | antenna on the intended pointing | `<chain>_sky.h5` |

The two chains (polarisations) are measured **one after the other**, swapping the
chain physically on the same dongle between them; both runs share one manifest.
Budget about an hour of acquisition per chain, plus the swap, so roughly two hours.

```bash
make campaign CAMPAIGN_ARGS="--dry-run --chain v --chain h"     # schedule only
make campaign CAMPAIGN_ARGS="--chain v --chain h"               # for real
make campaign CAMPAIGN_ARGS="--chain v --chain h --t-hot 300 --t-cold 10"
```

The stage instructions are printed before each acquisition and the script waits for
`Enter`; `--yes` removes the prompts, `--skip-existing` keeps products already
measured (a chain that failed halfway does not have to start over) and
`--overwrite` replaces them.

Each campaign gets a **name** — `<UTC date>_<host>` by default, or whatever
`--campaign` says — and the name is the campaign's subdirectory under
`--output-dir`, plus a prefix on every product title:

```text
observations/campaign/2026_09_29_192.168.10.2/v_hot.h5
observations/campaign/2026_09_29_192.168.10.2/campaign.json
```

So a campaign is identifiable from the file name alone, two campaigns on different
days cannot overwrite each other, and passing the same `--campaign` again resumes
the same directory — which is what makes the second chain of one campaign land next
to the first. A rehearsal against the fake source is named `..._fake`, so it never
looks like hardware data.

`--dry-run` prints the schedule without touching the hardware. To rehearse the
whole procedure — prompts, timing, manifest — without a receiver:

```bash
.venv/bin/python examples/calibration_campaign.py --fake --yes --raw \
    --chain v --warmup 5 --hot 5 --cold 5 --sky 5 --output-dir /tmp/rehearsal
```

`--raw` records `*.cu8` plus sidecar instead of spectra, which is the only part of
the campaign that does not need GNU Radio (`make gr-info`).

```{warning}
**The gain must be fixed.** The campaign refuses to run with `gain="auto"`: an AGC
would follow the change of load level and the ratio between the hot and cold
measurements would no longer be the ratio of their temperatures. Everything else —
band, integration, tuning, block size — is also held constant for the same reason.
```

**Where the load is inserted defines what is calibrated.** At the receiver input
(what the campaign assumes) the derived `T_sys` covers the receiver behind that
point; put the load in front of the antenna chain instead and it covers the whole
chain. Either is valid — it just has to be the same place for the two loads, stated
in `--notes`, and consistent with where the sky measurement is taken.

### What to check afterwards

The script verifies the products at the end and prints the manifest table; a stage
with fewer than two rows, a missing product or any lost datagram is reported as a
problem:

| Item | Expectation |
|---|---|
| rows | `duration / integration` — 600 for 10 min at 1 s, 1800 for the sky |
| span | `fc ± fs/2`, with the HI line, not the DC spur, at the rest frequency |
| packet loss | 0 (`--stream-timeout` and a wired link matter more than the rate) |
| hot vs cold | the mean spectra differ by the load temperature, not by noise |
| warm-up | the receiver was never reconfigured between the stages |

The manifest (`<output-dir>/campaign.json`) is rewritten after every stage, so it
always says how far the campaign got, which product belongs to which chain and
stage, the gain and geometry used, and the operator annotations
(`--t-hot`, `--t-cold`, `--ambient`, `--ra`, `--dec`, `--notes`).

### From products to temperatures

The products are full waterfalls; the calibration is a 1-D operation, so integrate
each one first. `read_spectra_hdf5` needs only the project venv:

```python
from pathlib import Path

from rfstream.analysis.baseline import hot_cold_calibration, remove_baseline
from rfstream.hdf5 import read_spectra_hdf5

root = Path("observations/campaign/2026_09_29_192.168.10.2")
fullband = lambda name: read_spectra_hdf5(root / f"v_{name}.h5")["fullband"]
hot = fullband("hot").power.mean("time")
cold = fullband("cold").power.mean("time")
sky = fullband("sky").power.mean("time")

gain, t_sys = hot_cold_calibration(hot, cold, t_hot=300.0, t_cold=10.0)

result = remove_baseline(sky, method="cold", cold=cold, hot=hot, t_cold=10.0, t_hot=300.0)
result["temperature"]  # antenna temperature per channel, in kelvin
```

Repeat for the `h` products and compare the two polarisations: the sky spectra
should agree in the HI line and differ in the band shape and in the RFI, which is
what makes the second chain worth measuring.

What the daemon guarantees is that it comes back: the read loop leaves with a
non-zero status, so `Restart=on-failure` reopens the device — including the
re-enumeration after the hub resets the port — and `StartLimitIntervalSec=0` keeps
it retrying instead of parking the unit in `failed` while the rail flaps.

```{warning}
`configure()` refuses to change settings while streaming, and the daemon's `set`
handler resets the receive buffer around a sample-rate change. Change the rate
between observations, not during one, or the recorded metadata will not describe
the data it accompanies.
```

## 6. Recording discipline

* One observation, one pair of files: `NAME.cu8` + `NAME.json`. The sidecar is the
  only trustworthy description of the payload; delete it and the data becomes
  uninterpretable.
* Never post-process in place. Keep raw `.cu8` files immutable and let analysis
  live in notebooks or scripts.
* Record the pointing, the site and the operator in `metadata=` when calling
  `observe()`; they end up in the sidecar and travel with the data.
