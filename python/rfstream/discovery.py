"""Discover the hardware this stack can actually talk to.

Discovery is the only place that *looks* for hardware.  Everything above it —
the client, the service, an application like the Minihorn console — only
consumes the result, so a new acquisition host does not require a new probe in
every front end.

Four families are reported:

* ``fake`` — the in-process simulator, always present;
* ``rtlsdr-local`` — an RTL-SDR dongle plugged into *this* machine (read from
  sysfs, no root and no ``pyusb`` needed);
* ``uhd`` — a USRP reachable over the network, found through ``pyuhd`` or the
  ``uhd_find_devices`` CLI;
* ``rtlsdr-host`` — a host that answers the daemon control plane, or that
  keeps an RTL-SDR on its USB bus and can therefore run ``rfstreamd``.

The last family is what makes a fresh workstation usable: the local network is
scanned for the control plane (TCP 50001) and, for hosts where ``ssh`` is
reachable, an optional inspection with the supplied :class:`Credentials`
confirms the dongle, the installed binary and the service state.  Credentials
are only used for that read-only inspection; discovery never starts, stops or
reconfigures anything.

Nothing here raises for absent hardware: a closed port, a missing dongle or an
``uhd`` install without its shared library simply shrink the result list.

Example:
    >>> sources = discover_sources()                          # doctest: +SKIP
    >>> [source.target for source in sources]                 # doctest: +SKIP
    ['fake://', 'tcp://192.168.10.2:50001']
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import ipaddress
import math
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from .control import DEFAULT_CONTROL_PORT, RFControlClient, RFControlError
from .logs import get_logger
from .types import Seconds
from .usb import UsbDevice, find_rtl_sdr

logger = get_logger(__name__)

DEFAULT_SCAN_TIMEOUT: Final[Seconds] = 1.0
"""Per-host timeout, in seconds, while scanning the network."""

DEFAULT_SSH_TIMEOUT: Final[Seconds] = 10.0
"""Ceiling of one ssh inspection, in seconds."""

DEFAULT_SCAN_PREFIX: Final[int] = 24
"""Prefix of the subnet derived from each local interface."""

DEFAULT_SCAN_WORKERS: Final[int] = 32
"""Threads used to probe the network; keep well above the latency budget."""

DEFAULT_CACHE_SECONDS: Final[float] = 15.0
"""How long a discovery result is reused before probing again."""

DEFAULT_UHD_TIMEOUT: Final[Seconds] = 10.0
"""Timeout of ``uhd_find_devices``; it broadcasts and waits for answers."""

MAX_HOSTS: Final[int] = 1024
"""Upper bound on the addresses probed in one call, to keep it predictable."""

SSH_PORT: Final[int] = 22
"""Port used to decide whether a host is worth inspecting over ssh."""

MAX_SSH_HOSTS: Final[int] = 8
"""How many silent hosts are inspected over ssh in a single discovery."""

UHD_DEVICE_ENV: Final[str] = "RFSTREAM_UHD_FIND_DEVICES"
"""Environment variable with the absolute path of ``uhd_find_devices``."""

UHD_DEVICE_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/local/bin/uhd_find_devices",
    "/usr/bin/uhd_find_devices",
    "/opt/uhd/bin/uhd_find_devices",
)
"""Usual install prefixes, checked when ``PATH`` is not the interactive one."""

UHD_IMAGE_DIRS: Final[tuple[str, ...]] = (
    "/usr/local/share/uhd/images",
    "/usr/share/uhd/images",
)
"""Where UHD looks for the FPGA images; missing ones hide a real USRP."""

PROBE_SCRIPT: Final[str] = "\n".join(
    (
        "printf 'RFSTREAMD=%s\\n' \"$(command -v rfstreamd || echo -)\"",
        "printf 'SERVICE=%s\\n' \"$(systemctl is-active rfstreamd 2>/dev/null || echo unknown)\"",
        # O sysfs imprime o vendor sem zero à esquerda (``PRODUCT=bda/2838/100``),
        # então ``0bda`` não casava e todo appliance parecia sem dongle.
        "printf 'RTLSDR=%s\\n' \"$(grep -l -E 'PRODUCT=(0bda|bda)/283[28]' "
        '/sys/bus/usb/devices/*/uevent 2>/dev/null | head -n 1)"',
        "if command -v uhd_find_devices >/dev/null 2>&1; then",
        "  printf 'UHD_BEGIN\\n'",
        "  uhd_find_devices 2>/dev/null",
        "  printf 'UHD_END\\n'",
        "fi",
    )
)
"""Read-only shell snippet: binary, service state, dongle and USRPs."""

UHD_BEGIN: Final[str] = "UHD_BEGIN"
UHD_END: Final[str] = "UHD_END"


class DiscoveryError(RuntimeError):
    """Raised when the discovery configuration itself is unusable."""


@dataclass(frozen=True, slots=True)
class Credentials:
    """How to reach an acquisition host over ssh.

    Attributes:
        username: Account on the remote host; ``None`` uses the local user.
        password: Password for that account, never placed in ``argv`` and never
            printed by :func:`repr`.  It requires ``sshpass`` on the machine
            running the discovery.
        key_path: Private key handed to ``ssh -i``.
        port: ssh port.
        timeout: Connect timeout in seconds.
    """

    username: str | None = None
    password: str | None = field(default=None, repr=False)
    key_path: str | None = None
    port: int = SSH_PORT
    timeout: Seconds = DEFAULT_SSH_TIMEOUT

    @property
    def usable(self) -> bool:
        """Whether any form of authentication was configured."""
        return bool(self.username or self.password or self.key_path)

    def target_string(self, host: str) -> str:
        """Return the ``user@host`` form used by ``ssh``."""
        return f"{self.username}@{host}" if self.username else host


@dataclass(frozen=True, slots=True)
class DiscoveryConfig:
    """What to look for and how hard to look.

    Attributes:
        subnets: Extra CIDR blocks to scan.  Empty means "derive them from the
            local interfaces", which is the usual case on a workstation.
        control_port: TCP port of the daemon control plane.
        timeout: Per-host timeout in seconds.
        workers: Threads used to probe the network.
        ssh: Inspect hosts that accept ssh on port 22.
        ssh_timeout: Ceiling of one inspection in seconds; the first connection
            to a host can be much slower than a TCP probe.
        credentials: Credentials for that inspection; ``None`` skips it.
        max_ssh_hosts: Upper bound on ssh inspections per call, so a busy lab
            network does not turn one discovery into dozens of logins.
        include_uhd: Ask ``pyuhd``/``uhd_find_devices`` for USRPs.
        uhd_timeout: Timeout of that UHD enquiry in seconds.
        uhd_addrs: Extra USRP addresses to ask about directly; UHD broadcast
            discovery does not cross subnets.
        include_local: Look for a dongle on this machine.
        cache_seconds: Reuse window of a previous result; ``0`` disables it.
    """

    subnets: tuple[str, ...] = ()
    control_port: int = DEFAULT_CONTROL_PORT
    timeout: Seconds = DEFAULT_SCAN_TIMEOUT
    workers: int = DEFAULT_SCAN_WORKERS
    ssh: bool = True
    ssh_timeout: Seconds = DEFAULT_SSH_TIMEOUT
    credentials: Credentials | None = None
    max_ssh_hosts: int = MAX_SSH_HOSTS
    include_uhd: bool = True
    uhd_timeout: Seconds = DEFAULT_UHD_TIMEOUT
    uhd_addrs: tuple[str, ...] = ()
    include_local: bool = True
    cache_seconds: float = DEFAULT_CACHE_SECONDS


@dataclass(frozen=True, slots=True)
class UhdDevice:
    """One USRP reported by UHD.

    Attributes:
        name: Product or type, e.g. ``B210``.
        address: Network address of a networked USRP (``addr=`` in UHD).
        serial: Serial number, which is what a USB USRP needs (``serial=``).
    """

    name: str = "USRP"
    address: str | None = None
    serial: str | None = None

    @property
    def target(self) -> str:
        """Return the ``RFClient`` target that opens this device.

        ``uhd://<addr>`` becomes ``addr=<addr>``, which only suits a networked
        USRP; a USB device has to be addressed by serial, and a single local
        device needs no address at all.  Emitting ``uhd://local`` (the old
        behaviour) produced ``addr=local`` and failed to open anything.
        """
        if self.address:
            return f"uhd://{self.address}"
        if self.serial:
            return f"uhd://?args=serial={self.serial}"
        return "uhd://"


@dataclass(frozen=True, slots=True)
class DiscoveredSource:
    """One source the stack can open.

    Attributes:
        label: Human readable description, in the language of the library.
        target: String accepted by :class:`~rfstream.client.RFClient`.
        kind: ``fake``, ``rtlsdr-local``, ``rtlsdr-host`` or ``uhd``.
        host: Remote host, when the source lives on another machine.
        details: Extra facts worth showing, e.g. the daemon status.
    """

    label: str
    target: str
    kind: str
    host: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HostProbe:
    """What one address answered during the network sweep.

    Attributes:
        host: Address that was probed.
        status: Daemon status when the control plane answered, else ``None``.
        ssh_open: Whether port 22 accepted a connection.
    """

    host: str
    status: Mapping[str, Any] | None = None
    ssh_open: bool = False

    @property
    def daemon(self) -> bool:
        """Whether an ``rfstreamd`` answered on this host."""
        return self.status is not None


@dataclass(frozen=True, slots=True)
class HostInspection:
    """What the ssh inspection learned about one host.

    Attributes:
        host: Host that was inspected.
        rfstreamd: Path to the installed binary, or ``None`` when absent.
        service: Output of ``systemctl is-active rfstreamd``.
        rtlsdr: True when the USB tree shows a supported dongle.
        uhd: USRPs that the host itself reports through ``uhd_find_devices``.
        error: Why the inspection failed, when it did.
    """

    host: str
    rfstreamd: str | None = None
    service: str | None = None
    rtlsdr: bool = False
    uhd: tuple[UhdDevice, ...] = ()
    error: str | None = None

    @property
    def reachable(self) -> bool:
        """Whether ssh answered at all."""
        return self.error is None

    @property
    def acquisition_host(self) -> bool:
        """Whether this host can serve data (daemon installed or dongle present)."""
        return self.rfstreamd is not None or self.rtlsdr

    @property
    def useful(self) -> bool:
        """Whether the inspection found anything worth reporting."""
        return self.acquisition_host or bool(self.uhd)


# ---------------------------------------------------------------------------
# Local interfaces
# ---------------------------------------------------------------------------


def _primary_address() -> str | None:
    """Return the address of the interface that reaches the default route."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))  # TEST-NET-1, never actually routed
        address = str(probe.getsockname()[0])
    except OSError:
        return None
    finally:
        probe.close()
    return None if address.startswith("127.") else address


_SIOCGIFADDR: Final[int] = 0x8915
"""``ioctl`` request returning the IPv4 address bound to an interface."""

_VIRTUAL_IFACE_PREFIXES: Final[tuple[str, ...]] = (
    "br-",
    "docker",
    "lo",
    "veth",
    "virbr",
    "vmnet",
)
"""Interface families that never carry an instrument on a lab bench."""


def _is_scannable(address: str) -> bool:
    """Return whether ``address`` is worth turning into probe targets.

    Loopback, link-local (``169.254.0.0/16``, which also carries the
    ``docker``/``veth`` plumbing) and the unspecified address never host a
    daemon and would only add thousands of dead probes.

    Args:
        address: Dotted-quad string reported by the OS.

    Returns:
        ``True`` for a usable unicast IPv4 address.
    """
    try:
        parsed = ipaddress.IPv4Address(address)
    except ValueError:
        return False
    return not (parsed.is_loopback or parsed.is_link_local or parsed.is_unspecified)


def _interface_addresses() -> list[str]:
    """Return the IPv4 address bound to every non-virtual local interface.

    :func:`_primary_address` only reports the NIC that reaches the default
    route. On a lab bench the instruments normally sit on a second, dedicated
    adapter (a USB-Ethernet dongle, for instance) that has no default route at
    all, so scanning only the primary subnet silently hides them.

    Returns:
        Addresses in interface order, without loopback or link-local; empty on
        platforms that do not expose ``ioctl`` (Windows), where the caller
        falls back to name resolution.
    """
    try:
        import fcntl  # POSIX only: the Windows socket module has no ioctl.
        import struct
    except ImportError:  # pragma: no cover - Windows
        return []
    try:
        names = [name for _, name in socket.if_nameindex()]
    except OSError:  # pragma: no cover - exotic platforms
        return []
    found: list[str] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for name in names:
            if name.startswith(_VIRTUAL_IFACE_PREFIXES):
                continue
            try:
                reply = fcntl.ioctl(
                    probe.fileno(),
                    _SIOCGIFADDR,
                    struct.pack("256s", name[:15].encode("ascii", "ignore")),
                )
            except OSError:  # interface without IPv4 (or already gone)
                continue
            address = socket.inet_ntoa(reply[20:24])
            if _is_scannable(address) and address not in found:
                found.append(address)
    return found


def local_ipv4_addresses() -> list[str]:
    """Return the non-loopback IPv4 addresses of this machine.

    Every interface is enumerated, not only the one behind the default route:
    an instrument adapter without a gateway would otherwise be invisible and
    its subnet would never be scanned.

    Returns:
        Addresses in the order they were discovered — the default route first,
        then the interfaces — empty when the machine is offline or only has
        loopback configured.
    """
    found: list[str] = []
    for address in (_primary_address(), *_interface_addresses()):
        if address and _is_scannable(address) and address not in found:
            found.append(address)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = str(info[4][0])
            if _is_scannable(address) and address not in found:
                found.append(address)
    except OSError:
        pass
    return found


def local_subnets(prefix: int = DEFAULT_SCAN_PREFIX) -> list[str]:
    """Return the CIDR blocks to scan, derived from the local interfaces.

    Args:
        prefix: Prefix length; ``24`` keeps a /24 network at 254 probes.

    Returns:
        CIDR strings without duplicates, e.g. ``['192.168.10.0/24']``.

    Raises:
        DiscoveryError: If ``prefix`` is not a valid prefix length.
    """
    if not 1 <= int(prefix) <= 32:
        raise DiscoveryError(f"invalid prefix length: {prefix!r}")
    blocks: list[str] = []
    for address in local_ipv4_addresses():
        try:
            interface = ipaddress.ip_interface(f"{address}/{int(prefix)}")
        except ValueError:
            continue
        cidr = str(interface.network)
        if cidr not in blocks:
            blocks.append(cidr)
    return blocks


def iter_hosts(subnet: str) -> list[str]:
    """Return the usable addresses of ``subnet``.

    Args:
        subnet: An address or CIDR block, e.g. ``192.168.10.0/24``.

    Returns:
        Host addresses in ascending order.  A ``/32`` yields the address
        itself, which is what the tests and a single known host use.
    """
    try:
        network = ipaddress.ip_network(subnet, strict=False)
    except ValueError as exc:
        raise DiscoveryError(f"invalid subnet: {subnet!r}") from exc
    if network.num_addresses == 1:
        return [str(network.network_address)]
    hosts = [str(address) for address in network.hosts()]
    return hosts[:MAX_HOSTS]


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def probe_control_plane(
    host: str,
    port: int = DEFAULT_CONTROL_PORT,
    timeout: Seconds = DEFAULT_SCAN_TIMEOUT,
) -> dict[str, Any] | None:
    """Ask ``host`` for the daemon status.

    Args:
        host: Address or name of the acquisition host.
        port: TCP port of the control plane.
        timeout: Connect and read timeout in seconds.

    Returns:
        The decoded status mapping when an ``rfstreamd`` answers, ``None`` when
        the port is closed or something else replies.
    """
    try:
        status = RFControlClient(host, port, timeout).status()
    except (RFControlError, OSError, ValueError):
        return None
    if "protocol" not in status and "streaming" not in status:
        return None
    return dict(status)


def _port_open(host: str, port: int, timeout: Seconds) -> bool:
    """Return whether a TCP connection to ``host:port`` succeeds."""
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def _ssh_argv(
    host: str, credentials: Credentials, timeout: Seconds
) -> tuple[list[str], dict[str, str]] | None:
    """Build the ``ssh`` invocation, or ``None`` when it cannot be built.

    The password travels through ``SSHPASS`` in the environment rather than in
    ``argv``, so it never shows up in ``ps`` or in a log line.
    """
    argv: list[str] = []
    env: dict[str, str] = {}
    if credentials.password:
        sshpass = shutil.which("sshpass")
        if sshpass is None:
            return None
        argv += [sshpass, "-e"]
        env["SSHPASS"] = credentials.password
        batch = "NumberOfPasswordPrompts=1"
    else:
        batch = "BatchMode=yes"
    argv += [
        "ssh",
        "-o",
        batch,
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "LogLevel=ERROR",
        "-o",
        f"ConnectTimeout={max(1, math.ceil(timeout))}",
    ]
    if credentials.key_path:
        # ``ssh`` expands ``~`` itself, but doing it here keeps the argv
        # unambiguous when the command is logged or replayed by hand.
        argv += ["-i", os.path.expanduser(str(credentials.key_path))]
    if credentials.port and int(credentials.port) != SSH_PORT:
        argv += ["-p", str(int(credentials.port))]
    # ``sh -s`` lê o script da entrada padrão: o ssh remoto junta os argumentos
    # numa linha só, e aspas aninhadas em ``sh -c`` quebravam o ``printf``.
    argv += [credentials.target_string(host), "sh", "-s"]
    return argv, env


def parse_inspection(host: str, stdout: str) -> HostInspection:
    """Turn the probe output into a :class:`HostInspection`.

    Args:
        host: Host the snippet ran on.
        stdout: Raw output of :data:`PROBE_SCRIPT`.

    Returns:
        The inspection, with ``rfstreamd=None`` and ``service=None`` for lines
        that are missing or empty.
    """
    values: dict[str, str] = {}
    for line in stdout.splitlines():
        key, _, value = line.partition("=")
        if key and _:
            values[key.strip()] = value.strip()
    binary = values.get("RFSTREAMD", "")
    service = values.get("SERVICE", "")
    return HostInspection(
        host=host,
        rfstreamd=None if binary in {"", "-"} else binary,
        service=None if service in {"", "unknown"} else service,
        rtlsdr=bool(values.get("RTLSDR", "")),
        uhd=tuple(parse_uhd_output(_uhd_block(stdout))),
    )


def _uhd_block(stdout: str) -> str:
    """Return the part of the probe output between the UHD markers."""
    _, _, after = stdout.partition(UHD_BEGIN)
    if not after:
        return ""
    block, _, _ = after.partition(UHD_END)
    return block


def inspect_host(
    host: str,
    credentials: Credentials | None = None,
    timeout: Seconds = DEFAULT_SSH_TIMEOUT,
) -> HostInspection:
    """Inspect ``host`` over ssh: daemon binary, service state, dongle.

    Args:
        host: Address or name of the host.
        credentials: Authentication to use.  ``None`` tries the local ssh
            configuration (keys and agent, never an interactive prompt).
        timeout: Connect timeout in seconds.

    Returns:
        The inspection.  Failures are reported in ``error`` instead of raised,
        so a scan can keep going.
    """
    auth = credentials or Credentials()
    built = _ssh_argv(host, auth, timeout)
    if built is None:
        return HostInspection(
            host=host,
            error="password given but sshpass is not installed",
        )
    argv, env = built
    full_env = {**os.environ, **env}
    total = max(float(timeout), float(auth.timeout))
    try:
        completed = subprocess.run(
            argv,
            input=PROBE_SCRIPT,
            capture_output=True,
            text=True,
            timeout=total,
            check=False,
            env=full_env,
        )
    except subprocess.TimeoutExpired:
        # ``str(TimeoutExpired)`` carrega o argv inteiro: inútil num log.
        return HostInspection(host=host, error=f"ssh: sem resposta em {total:.0f}s")
    except (OSError, subprocess.SubprocessError) as exc:
        return HostInspection(host=host, error=f"ssh: {exc}")
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()
        reason = detail[-1] if detail else f"exit status {completed.returncode}"
        return HostInspection(host=host, error=f"ssh: {reason}")
    return parse_inspection(host, completed.stdout)


def sweep(
    subnets: Sequence[str],
    *,
    control_port: int = DEFAULT_CONTROL_PORT,
    timeout: Seconds = DEFAULT_SCAN_TIMEOUT,
    workers: int = DEFAULT_SCAN_WORKERS,
    ssh: bool = False,
) -> list[HostProbe]:
    """Probe every address of ``subnets`` once, asking both ports at a time.

    One pass over the network, not two: a single sweep that costs a timeout per
    host is what keeps the console responsive, so the control plane and the ssh
    port are checked by the same worker.

    Args:
        subnets: CIDR blocks to scan, as returned by :func:`local_subnets`.
        control_port: TCP port of the control plane.
        timeout: Per-host timeout in seconds.
        workers: Threads used for the sweep.
        ssh: Also record whether port 22 accepts a connection.

    Returns:
        One :class:`HostProbe` per address, sorted by address.
    """
    addresses: list[str] = []
    for subnet in subnets:
        for address in iter_hosts(subnet):
            if address not in addresses:
                addresses.append(address)
    if not addresses:
        return []
    total = max(1, min(int(workers), len(addresses)))

    def probe(address: str) -> HostProbe:
        status = probe_control_plane(address, control_port, timeout)
        ssh_open = ssh and _port_open(address, SSH_PORT, timeout)
        return HostProbe(host=address, status=status, ssh_open=ssh_open)

    with ThreadPoolExecutor(
        max_workers=total, thread_name_prefix="rfstream-scan"
    ) as pool:
        probes = list(pool.map(probe, addresses))
    return sorted(probes, key=lambda item: ipaddress.ip_address(item.host))


def scan_hosts(
    subnets: Sequence[str],
    *,
    control_port: int = DEFAULT_CONTROL_PORT,
    timeout: Seconds = DEFAULT_SCAN_TIMEOUT,
    workers: int = DEFAULT_SCAN_WORKERS,
) -> dict[str, dict[str, Any]]:
    """Return only the hosts of ``subnets`` that answer the control plane.

    Args:
        subnets: CIDR blocks to scan, as returned by :func:`local_subnets`.
        control_port: TCP port of the control plane.
        timeout: Per-host timeout in seconds.
        workers: Threads used for the sweep.

    Returns:
        Mapping of host address to daemon status, sorted by address.
    """
    return {
        item.host: dict(item.status)
        for item in sweep(
            subnets,
            control_port=control_port,
            timeout=timeout,
            workers=workers,
        )
        if item.status is not None
    }


def discover_uhd(
    timeout: Seconds = DEFAULT_UHD_TIMEOUT,
    addrs: Sequence[str] = (),
) -> list[UhdDevice]:
    """List the USRPs visible to UHD from this machine.

    Args:
        timeout: Timeout of the ``uhd_find_devices`` fallback in seconds.  UHD
            broadcasts and waits for answers, so a couple of seconds is not
            enough on a quiet network; the default here is deliberately longer.
        addrs: Extra USRP addresses to ask about directly, for a radio that
            broadcast discovery cannot reach (another subnet, for instance).

    Returns:
        One :class:`UhdDevice` per device; empty when UHD is absent or finds
        nothing.
    """
    # ``pyuhd`` lê ``UHD_IMAGES_DIR`` no import: uma build em /usr/local sem
    # imagens não enumera nada, então o diretório é fixado antes do import.
    images = _images_dir()
    if images and not os.environ.get("UHD_IMAGES_DIR"):
        os.environ["UHD_IMAGES_DIR"] = images
    try:
        uhd = importlib.import_module("uhd")
    except Exception:
        uhd = None
    if uhd is not None:
        devices: list[UhdDevice] = []
        for address in (None, *addrs):
            try:
                found = (
                    uhd.find_devices(f"addr={address}")
                    if address
                    else uhd.find_devices()
                )
            except Exception:
                continue
            for device in found:
                get = getattr(device, "get", None)
                if get is None:
                    devices.append(UhdDevice("USRP"))
                    continue
                devices.append(
                    UhdDevice(
                        name=str(get("product") or get("type") or "USRP"),
                        address=_clean(get("addr")),
                        serial=_clean(get("serial")),
                    )
                )
        if devices:
            return _unique_uhd(devices)
    return _uhd_via_cli(timeout, addrs)


def _clean(value: Any) -> str | None:
    """Return ``value`` as a non-empty string, or ``None``."""
    text = "" if value is None else str(value).strip()
    return text or None


def parse_uhd_output(stdout: str) -> list[UhdDevice]:
    """Parse the output of ``uhd_find_devices``.

    Each device is one ``Device Address:`` block holding ``serial``, ``addr``,
    ``type`` and ``product`` lines.  A serial belongs to the *device*, not to the
    network address, so the whole block is collected before a
    :class:`UhdDevice` is built — reading line by line loses it.

    Args:
        stdout: Raw output of ``uhd_find_devices``.

    Returns:
        The devices in the order UHD reported them; empty for
        ``No UHD Devices Found``.
    """
    devices: list[UhdDevice] = []
    for chunk in stdout.split("Device Address:")[1:]:
        block: dict[str, str] = {}
        for line in chunk.splitlines():
            entry = line.strip()
            if not entry or ":" not in entry:
                if block:  # a separator closes the block
                    break
                continue
            key, _, value = entry.partition(":")
            key, value = key.strip().lower(), value.strip()
            if value:
                block[key] = value
        if block:
            devices.append(_device_from(block))
    return devices


def _device_from(block: Mapping[str, str]) -> UhdDevice:
    """Build a :class:`UhdDevice` from one parsed block."""
    return UhdDevice(
        name=block.get("product") or block.get("type") or "USRP",
        address=block.get("addr"),
        serial=block.get("serial"),
    )


def _uhd_via_cli(timeout: Seconds, addrs: Sequence[str] = ()) -> list[UhdDevice]:
    """Run ``uhd_find_devices`` when ``pyuhd`` is not importable.

    UHD answers on **both** streams: the ``[INFO]`` line and ``No UHD Devices
    Found`` go to stderr, the device blocks to stdout — and a few builds put
    everything on stderr.  Both are parsed, otherwise a machine with a device
    still looks empty.

    Args:
        timeout: Timeout of each enquiry, in seconds.
        addrs: Extra USRP addresses to ask about directly.  UHD discovers by
            broadcast, which does not cross subnets, so a USRP on another
            network is only found this way.
    """
    executable = _uhd_executable()
    if executable is None:
        return []
    devices: list[UhdDevice] = []
    for args in (None, *addrs):
        completed = _run_uhd(executable, args, timeout)
        if completed is None:
            continue
        devices.extend(parse_uhd_output(completed.stdout + "\n" + completed.stderr))
    return _unique_uhd(devices)


def _uhd_executable() -> str | None:
    """Return ``uhd_find_devices``, even when it is not on ``PATH``.

    The console may run under a service or a conda environment whose ``PATH``
    lacks ``/usr/local/bin``; the usual install prefixes are checked too, and
    ``RFSTREAM_UHD_FIND_DEVICES`` overrides both.
    """
    override = os.environ.get(UHD_DEVICE_ENV)
    if override and os.access(override, os.X_OK):
        return override
    found = shutil.which("uhd_find_devices")
    if found:
        return found
    for candidate in UHD_DEVICE_CANDIDATES:
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def _images_dir(candidates: Sequence[str] | None = None) -> str | None:
    """Return a populated UHD images directory, or ``None``.

    A source build in ``/usr/local`` looks for images under
    ``/usr/local/share/uhd/images``; when the FPGA images came from the
    distribution package they live in ``/usr/share/uhd/images`` and the source
    build finds none of them — which looks exactly like "no USRP attached".

    Args:
        candidates: Directories to inspect, in order; defaults to
            :data:`UHD_IMAGE_DIRS`.

    Returns:
        The directory holding images, or ``None`` when none is populated.
    """
    override = os.environ.get("UHD_IMAGES_DIR")
    if override and Path(override).is_dir() and any(Path(override).iterdir()):
        return override
    for candidate in candidates or UHD_IMAGE_DIRS:
        path = Path(candidate)
        try:
            if path.is_dir() and any(path.iterdir()):
                return str(path)
        except OSError:
            continue
    return None


def _run_uhd(
    executable: str, address: str | None, timeout: Seconds
) -> subprocess.CompletedProcess[str] | None:
    """Run one enquiry, reporting a failure instead of hiding it.

    Args:
        executable: Path of ``uhd_find_devices``.
        address: USRP address to ask about, or ``None`` for a broadcast.
        timeout: Timeout in seconds.
    """
    argv = [executable]
    if address:
        argv += ["--args", f"addr={address}"]
    env = dict(os.environ)
    images = _images_dir()
    if images and not env.get("UHD_IMAGES_DIR"):
        env["UHD_IMAGES_DIR"] = images
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        logger.warning(
            "uhd_find_devices timed out after %ss (%s)", timeout, address or "broadcast"
        )
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("uhd_find_devices failed: %s", exc)
        return None
    if completed.returncode != 0 and "Device Address" not in completed.stdout:
        detail = (completed.stderr or "").strip().splitlines()
        logger.info(
            "uhd_find_devices found nothing (%s): %s",
            address or "broadcast",
            detail[-1] if detail else f"exit status {completed.returncode}",
        )
    return completed


def _unique_uhd(devices: Sequence[UhdDevice]) -> list[UhdDevice]:
    """Drop repeated devices, keeping the first report of each."""
    unique: list[UhdDevice] = []
    seen: set[tuple[str | None, str | None, str]] = set()
    for device in devices:
        key = (device.address, device.serial, device.name)
        if key in seen:
            continue
        seen.add(key)
        unique.append(device)
    return unique


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cached: tuple[str, float, tuple[DiscoveredSource, ...]] | None = None


def _cache_key(settings: DiscoveryConfig) -> str:
    """Return a key that changes with every setting that alters the answer.

    The password is reduced to a digest instead of being embedded: rotating it
    still invalidates the cache, but the secret never becomes part of a string
    that could end up in a traceback or a log line.
    """
    credentials = settings.credentials
    if credentials is None:
        auth = "-"
    else:
        digest = hashlib.sha256((credentials.password or "").encode()).hexdigest()[:16]
        auth = (
            f"{credentials.username}|{digest}|{credentials.key_path}|"
            f"{credentials.port}|{credentials.timeout}"
        )
    return (
        f"{settings.subnets}|{settings.control_port}|{settings.timeout}|"
        f"{settings.workers}|{settings.ssh}|{settings.ssh_timeout}|"
        f"{settings.max_ssh_hosts}|{settings.include_uhd}|{settings.uhd_timeout}|"
        f"{settings.include_local}|{auth}"
    )


def _fake_source() -> DiscoveredSource:
    """The simulator, which is always available."""
    return DiscoveredSource("Simulation (fake)", "fake://", "fake")


def _local_family(settings: DiscoveryConfig) -> list[DiscoveredSource]:
    """Return the dongle on this machine, when there is one."""
    if not settings.include_local:
        return []
    dongle = find_rtl_sdr()
    if dongle is None:
        return []
    return [_local_rtlsdr_source(settings.control_port, dongle)]


def _local_rtlsdr_source(control_port: int, dongle: UsbDevice) -> DiscoveredSource:
    """A dongle on this machine, reached through a local ``rfstreamd``."""
    details: dict[str, Any] = {"usb_port": dongle.port, "ids": dongle.ids}
    if dongle.manufacturer:
        details["manufacturer"] = dongle.manufacturer
    return DiscoveredSource(
        "RTL-SDR (local)",
        f"tcp://127.0.0.1:{int(control_port)}",
        "rtlsdr-local",
        host="127.0.0.1",
        details=details,
    )


def _uhd_sources(
    timeout: Seconds, addrs: Sequence[str] = (), host: str | None = None
) -> list[DiscoveredSource]:
    """Wrap the UHD devices as sources.

    Args:
        timeout: Timeout of the UHD enquiry.
        addrs: Extra USRP addresses to ask about directly.
        host: Host the devices were found on, when that is not this machine.
    """
    sources: list[DiscoveredSource] = []
    for device in discover_uhd(timeout, addrs):
        details: dict[str, Any] = {"product": device.name}
        if device.serial:
            details["serial"] = device.serial
        if host:
            details["via"] = host
        sources.append(
            DiscoveredSource(
                f"USRP {device.name}",
                device.target,
                "uhd",
                host=device.address or host,
                details=details,
            )
        )
    return sources


def _uhd_family(settings: DiscoveryConfig) -> list[DiscoveredSource]:
    """Return the USRPs UHD reports, when UHD detection is enabled."""
    if not settings.include_uhd:
        return []
    return _uhd_sources(settings.uhd_timeout, settings.uhd_addrs)


def _host_sources(
    config: DiscoveryConfig,
    subnets: Sequence[str],
) -> list[DiscoveredSource]:
    """Scan the network and describe every host that can serve samples."""
    credentials = config.credentials
    inspect_over_ssh = bool(config.ssh and credentials and credentials.usable)
    probes = sweep(
        subnets,
        control_port=config.control_port,
        timeout=config.timeout,
        workers=config.workers,
        ssh=inspect_over_ssh,
    )
    sources: list[DiscoveredSource] = []
    silent: list[str] = []
    for probe in probes:
        if probe.status is not None:
            sources.append(
                DiscoveredSource(
                    f"RTL-SDR on {probe.host}",
                    f"tcp://{probe.host}:{int(config.control_port)}",
                    "rtlsdr-host",
                    host=probe.host,
                    details=dict(probe.status),
                )
            )
        elif probe.ssh_open:
            silent.append(probe.host)

    if credentials is None or not inspect_over_ssh:
        return sources
    # Um host sem daemon só entra na lista se o ssh confirmar o hardware; o
    # limite evita transformar uma varredura em dezenas de logins.
    for host in silent[: max(0, int(config.max_ssh_hosts))]:
        inspection = inspect_host(host, credentials, config.ssh_timeout)
        if not inspection.useful:
            continue
        if inspection.acquisition_host:
            sources.append(
                DiscoveredSource(
                    f"RTL-SDR on {host} (ssh)",
                    f"tcp://{host}:{int(config.control_port)}",
                    "rtlsdr-host",
                    host=host,
                    details={
                        "rfstreamd": inspection.rfstreamd,
                        "service": inspection.service,
                        "ssh": True,
                    },
                )
            )
        # Um USRP atrás de outro host aparece como ``uhd://`` e não como
        # ``tcp://``: lá o que existe é um rádio UHD, não o daemon do dongle.
        for device in inspection.uhd:
            details: dict[str, Any] = {"product": device.name, "via": host}
            if device.serial:
                details["serial"] = device.serial
            sources.append(
                DiscoveredSource(
                    f"USRP {device.name} on {host}",
                    device.target,
                    "uhd",
                    host=device.address or host,
                    details=details,
                )
            )
    return sources


def arp_neighbors(path: str | Path = "/proc/net/arp") -> dict[str, str]:
    """Return the ``address -> MAC`` pairs the kernel has already resolved.

    A USRP with a fixed address usually shows up here even when UHD cannot
    complete discovery, which is what makes an address clash visible.

    Args:
        path: ARP table to read; injectable for tests.

    Returns:
        Mapping of IPv4 address to MAC, only for complete entries.
    """
    table = Path(path)
    if not table.is_file():
        return {}
    neighbours: dict[str, str] = {}
    lines = table.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]
    for line in lines:
        fields = line.split()
        if len(fields) < 4:
            continue
        address, _hwtype, flags, mac = fields[0], fields[1], fields[2], fields[3]
        if flags == "0x0" or mac == "00:00:00:00:00:00":
            continue
        neighbours[address] = mac.lower()
    return neighbours


def duplicate_macs(neighbours: Mapping[str, str]) -> dict[str, list[str]]:
    """Group MACs claimed by more than one address.

    Two addresses on the same MAC mean proxy ARP or a duplicated address: the
    classic symptom is a device that answers sometimes and disappears others.

    Args:
        neighbours: Result of :func:`arp_neighbors`.

    Returns:
        ``{mac: [addresses]}`` for the MACs with more than one address.
    """
    grouped: dict[str, list[str]] = {}
    for address, mac in neighbours.items():
        grouped.setdefault(mac, []).append(address)
    return {mac: addrs for mac, addrs in grouped.items() if len(addrs) > 1}


def _mark_conflicts(sources: list[DiscoveredSource]) -> list[DiscoveredSource]:
    """Rewrite sources whose address is claimed by two families.

    A USRP with a fixed address that collides with a host that also answers the
    rfstream control plane cannot be opened by ``uhd://<addr>``: the address
    belongs to the other machine.  When the device has a serial, the target is
    switched to it, which does not depend on the IP at all.

    Args:
        sources: Discovered sources, already deduplicated.

    Returns:
        The same list with conflicted entries annotated and retargeted.
    """
    by_host: dict[str, set[str]] = {}
    for source in sources:
        if source.host:
            by_host.setdefault(source.host, set()).add(source.kind)
    clashing = {
        host
        for host, kinds in by_host.items()
        if "uhd" in kinds and "rtlsdr-host" in kinds
    }
    if not clashing:
        return sources
    rewritten: list[DiscoveredSource] = []
    for source in sources:
        if source.kind != "uhd" or source.host not in clashing:
            rewritten.append(source)
            continue
        details = dict(source.details)
        details["conflict"] = source.host
        target = source.target
        serial = details.get("serial")
        if serial:
            target = f"uhd://?args=serial={serial}"
        logger.warning(
            "USRP at %s clashes with the rfstream daemon; targeting %s instead",
            source.host,
            target,
        )
        rewritten.append(
            DiscoveredSource(
                source.label,
                target,
                source.kind,
                host=source.host,
                details=details,
            )
        )
    return rewritten


def discover_sources(
    config: DiscoveryConfig | None = None,
    *,
    use_cache: bool = True,
) -> list[DiscoveredSource]:
    """List everything that can be opened right now.

    Args:
        config: What to look for; defaults to :class:`DiscoveryConfig`.
        use_cache: Reuse a result younger than ``config.cache_seconds``.  The
            cache is keyed by the configuration, so changing the credentials or
            the subnets never serves a stale answer.

    Returns:
        The simulator first, then the local dongle, the USRPs and finally the
        remote hosts, each group in discovery order.
    """
    global _cached
    settings = config or DiscoveryConfig()
    key = _cache_key(settings)
    now = time.monotonic()
    if use_cache and settings.cache_seconds > 0 and _cached is not None:
        cached_key, cached_at, cached = _cached
        if cached_key == key and now - cached_at < settings.cache_seconds:
            return list(cached)

    subnets = tuple(settings.subnets) or tuple(local_subnets())
    sources = [_fake_source()]
    # Cada família é isolada: um ``uhd`` quebrado ou uma rede muda não podem
    # esconder as outras fontes — era isso que deixava só a simulação na lista.
    families: list[tuple[str, Any]] = [
        ("local dongle", lambda: _local_family(settings)),
        ("uhd", lambda: _uhd_family(settings)),
        ("hosts", lambda: _host_sources(settings, subnets)),
    ]
    for name, build in families:
        try:
            sources.extend(build())
        except Exception:  # descoberta é melhor-esforço, nunca fatal
            logger.exception("discovery failed for %s", name)

    unique: list[DiscoveredSource] = []
    seen: set[str] = set()
    for source in sources:
        if source.target in seen:
            continue
        seen.add(source.target)
        unique.append(source)
    sources = _mark_conflicts(unique)

    with _cache_lock:
        _cached = (key, now, tuple(sources))
    return list(sources)


def clear_cache() -> None:
    """Forget the cached discovery result (used by the UI refresh button)."""
    global _cached
    with _cache_lock:
        _cached = None


def describe(source: DiscoveredSource) -> str:
    """Return a one-line description, safe to put in a log or a tooltip."""
    parts = [source.kind, source.target]
    if source.host:
        parts.append(f"host={source.host}")
    return " ".join(parts)


def diagnose(config: DiscoveryConfig | None = None) -> list[str]:
    """Return a report that explains what discovery sees — and what it cannot.

    Written for the case where a radio is physically there but does not show up:
    it prints the local interfaces, the ARP table (a device with a fixed address
    appears there even when UHD cannot talk to it), duplicated MACs, the UHD
    enquiry and, finally, the sources that were actually built.

    Args:
        config: What to look for; defaults to :class:`DiscoveryConfig`.

    Returns:
        One line per fact, ready to print.
    """
    settings = config or DiscoveryConfig()
    lines: list[str] = ["== interfaces =="]
    addresses = local_ipv4_addresses()
    lines += [f"  {address}" for address in addresses] or ["  (nenhum IPv4 local)"]
    lines.append(f"  sub-redes: {settings.subnets or tuple(local_subnets())}")

    neighbours = arp_neighbors()
    lines.append("== vizinhos ARP ==")
    if not neighbours:
        lines.append("  (tabela vazia: ninguém respondeu ainda)")
    for address, mac in sorted(
        neighbours.items(), key=lambda item: ipaddress.ip_address(item[0])
    ):
        lines.append(f"  {address:<15} {mac}")
    for mac, addrs in duplicate_macs(neighbours).items():
        lines.append(f"  CONFLITO: {mac} responde por {', '.join(sorted(addrs))}")

    executable = _uhd_executable()
    lines.append("== uhd ==")
    if executable is None:
        lines.append(
            "  uhd_find_devices não encontrado (PATH, /usr/local/bin ou "
            "RFSTREAM_UHD_FIND_DEVICES)"
        )
    else:
        images = _images_dir()
        devices = discover_uhd(settings.uhd_timeout, settings.uhd_addrs)
        lines.append(f"  binário: {executable}")
        lines.append(
            f"  imagens FPGA: {images or 'nenhuma encontrada — rode uhd_images_downloader'}"
        )
        if not devices:
            lines.append(
                "  nenhum USRP visível: confira energia, cabo e se o IP fixo do rádio"
                " está na mesma sub-rede (uhd_addrs permite perguntar por endereço)"
            )
        for device in devices:
            lines.append(
                f"  {device.name} addr={device.address} serial={device.serial}"
                f" -> {device.target}"
            )

    lines.append("== fontes ==")
    for source in discover_sources(settings, use_cache=False):
        detail = f" {dict(source.details)}" if source.details else ""
        lines.append(f"  {describe(source)}{detail}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: ``python -m rfstream.discovery``.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` always: the report is the result, not a pass/fail signal.
    """
    parser = argparse.ArgumentParser(
        prog="python -m rfstream.discovery",
        description="Show what rfstream can find, and why it cannot find the rest.",
    )
    parser.add_argument(
        "--subnet", action="append", default=[], help="CIDR to scan (repeatable)"
    )
    parser.add_argument(
        "--addr",
        action="append",
        default=[],
        help="USRP address to ask about (repeatable)",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_SCAN_TIMEOUT)
    parser.add_argument("--uhd-timeout", type=float, default=DEFAULT_UHD_TIMEOUT)
    parser.add_argument("--ssh-user", default=None, help="user for the ssh inspection")
    parser.add_argument("--no-ssh", action="store_true", help="skip the ssh inspection")
    options = parser.parse_args(argv)

    credentials = (
        Credentials(username=options.ssh_user)
        if options.ssh_user and not options.no_ssh
        else None
    )
    config = DiscoveryConfig(
        subnets=tuple(options.subnet),
        timeout=options.timeout,
        uhd_timeout=options.uhd_timeout,
        uhd_addrs=tuple(options.addr),
        ssh=not options.no_ssh,
        credentials=credentials,
        cache_seconds=0,
    )
    print("\n".join(diagnose(config)))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by hand
    raise SystemExit(main())


__all__ = [
    "Credentials",
    "DiscoveredSource",
    "DiscoveryConfig",
    "DiscoveryError",
    "HostInspection",
    "HostProbe",
    "UhdDevice",
    "arp_neighbors",
    "clear_cache",
    "describe",
    "diagnose",
    "discover_sources",
    "discover_uhd",
    "duplicate_macs",
    "inspect_host",
    "iter_hosts",
    "local_ipv4_addresses",
    "local_subnets",
    "main",
    "parse_inspection",
    "parse_uhd_output",
    "probe_control_plane",
    "scan_hosts",
    "sweep",
]
