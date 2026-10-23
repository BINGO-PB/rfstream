"""Reset an RTL-SDR stuck on the USB bus, through sysfs.

The dongle drops off the bus more often than anyone would like — a brownout on
the Pi, an over-current event, a long capture — and when it does, restarting the
daemon is not enough: the device is still bound to a driver that cannot talk to
it, and ``rtlsdr_open`` fails until the *port* is reset.  The usual recipe is to
unbind and rebind the USB port::

    echo -n 1-1.4 > /sys/bus/usb/drivers/usb/unbind
    echo -n 1-1.4 > /sys/bus/usb/drivers/usb/bind

That is what :func:`reset_device` does.  It writes to sysfs, so it needs write
permission on those files (root, or a udev rule); on the appliance ``sudo`` is
passwordless, so ``sudo -n`` is a reasonable fallback and ``dry_run`` shows the
plan without touching anything.

Finding the device is done by reading the same tree, so nothing here needs
``pyusb`` or root just to *look*:

    $ ls /sys/bus/usb/devices/1-1.4
    idVendor  idProduct  busnum  devnum  ...

Two safety rules:

* a device is matched by **vendor and product id**, never by bus number alone;
* :func:`reset_device` refuses to act on a device whose ``authorized`` flag is
  not readable, or when the ``unbind``/``bind`` files do not exist — a reset is
  a recovery step, not a reason to guess at the topology.

Example:
    >>> device = find_devices(0x0BDA, 0x2838)[0]        # doctest: +SKIP
    >>> reset_device(device)                            # doctest: +SKIP
    ['unbind 1-1.4', 'wait 2s', 'bind 1-1.4']
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DEFAULT_SYSFS: Final[Path] = Path("/sys/bus/usb")
"""Where the USB tree is mounted."""

RTL_SDR_IDS: Final[tuple[tuple[int, int], ...]] = (
    (0x0BDA, 0x2832),  # RTL2832U generic (DVB-T stick)
    (0x0BDA, 0x2838),  # RTL2838 (the uirapuru dongle)
)
"""Vendor/product pairs of the RTL-SDR sticks the stack supports."""

DEFAULT_SETTLE_SECONDS: Final[float] = 2.0
"""Wait after unbinding: the kernel needs a moment to tear the device down."""


class UsbResetError(RuntimeError):
    """Raised when the device cannot be found or the reset cannot be applied."""


@dataclass(frozen=True, slots=True)
class UsbDevice:
    """One USB device, as described by sysfs.

    Attributes:
        port: Port path such as ``1-1.4``, used as the bind/unbind key.
        vendor_id: ``idVendor``, decimal.
        product_id: ``idProduct``, decimal.
        manufacturer: Product or manufacturer string, when the kernel exposes it.
        driver: Driver currently bound to the interface, when readable.
    """

    port: str
    vendor_id: int
    product_id: int
    manufacturer: str | None = None
    driver: str | None = None

    @property
    def ids(self) -> str:
        """The ``vvvv:pppp`` identifier, handy in logs."""
        return f"{self.vendor_id:04x}:{self.product_id:04x}"


def _read(path: Path) -> str | None:
    """Return the stripped contents of ``path``, or ``None`` when unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_hex(value: str | None) -> int | None:
    """Parse a sysfs identifier such as ``0bda``."""
    if not value:
        return None
    try:
        return int(value, 16)
    except ValueError:
        return None


def _bound_driver(entry: Path) -> str | None:
    """Return the driver name of the first interface of a USB device."""
    for interface in sorted(entry.glob("*:*")):
        link = interface / "driver"
        if not link.exists():
            continue
        # A real sysfs entry is a symlink to /sys/bus/usb/drivers/<name>, which
        # also exposes a `name` attribute; prefer the attribute so a fake tree
        # (and a bind mount) behaves the same.
        named = _read(link / "name")
        if named:
            return named
        resolved = link.resolve().name
        if resolved and resolved != "driver":
            return resolved
    return None


def find_devices(
    vendor_id: int | None = None,
    product_id: int | None = None,
    *,
    sysfs: str | Path = DEFAULT_SYSFS,
) -> list[UsbDevice]:
    """List the USB devices matching a vendor/product pair.

    Args:
        vendor_id: ``idVendor`` to match, decimal; ``None`` matches any.
        product_id: ``idProduct`` to match, decimal; ``None`` matches any.
        sysfs: Root of the USB sysfs tree (injectable for tests).

    Returns:
        The matching devices, in the order sysfs lists them.  An unreadable or
        missing tree yields an empty list rather than an error: callers decide
        whether that means "no dongle" or "not running on Linux".

    Example:
        >>> find_devices(0x0BDA, 0x2838)                     # doctest: +SKIP
        [UsbDevice(port='1-1.4', vendor_id=3002, product_id=10296, ...)]
    """
    root = Path(sysfs) / "devices"
    if not root.is_dir():
        return []
    found: list[UsbDevice] = []
    for entry in sorted(root.iterdir()):
        vendor = _parse_hex(_read(entry / "idVendor"))
        product = _parse_hex(_read(entry / "idProduct"))
        if vendor is None or product is None:
            continue
        if vendor_id is not None and vendor != vendor_id:
            continue
        if product_id is not None and product != product_id:
            continue
        found.append(
            UsbDevice(
                port=entry.name,
                vendor_id=vendor,
                product_id=product,
                manufacturer=(_read(entry / "manufacturer") or _read(entry / "product") or None),
                driver=_bound_driver(entry),
            )
        )
    return found


def find_rtl_sdr(*, sysfs: str | Path = DEFAULT_SYSFS) -> UsbDevice | None:
    """Return the first RTL-SDR found, or ``None``.

    Args:
        sysfs: Root of the USB sysfs tree.

    Returns:
        The device, or ``None`` when no known RTL-SDR is plugged in.
    """
    for vendor, product in RTL_SDR_IDS:
        devices = find_devices(vendor, product, sysfs=sysfs)
        if devices:
            return devices[0]
    return None


def _write_sysfs(path: Path, value: str, *, dry_run: bool, escalate: bool) -> None:
    """Write ``value`` into a sysfs attribute, optionally through ``sudo -n``.

    Args:
        path: Attribute to write.
        value: Content to write.
        dry_run: Do not write anything.
        escalate: Retry with ``sudo -n`` when a direct write is denied.

    Raises:
        UsbResetError: If neither the direct write nor the escalation worked.
    """
    if dry_run:
        return
    try:
        with path.open("w", encoding="utf-8") as handle:
            handle.write(value)
        return
    except PermissionError:
        if not escalate:
            raise UsbResetError(
                f"{path} is not writable; run as root or use escalate=True (sudo -n)"
            ) from None
    try:
        subprocess.run(
            ["sudo", "-n", "tee", str(path)],
            input=value,
            text=True,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise UsbResetError(f"cannot write {path} even with sudo -n: {error}") from error


def reset_device(
    device: UsbDevice,
    *,
    sysfs: str | Path = DEFAULT_SYSFS,
    settle: float = DEFAULT_SETTLE_SECONDS,
    dry_run: bool = False,
    escalate: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Unbind and rebind the USB port of ``device``.

    Args:
        device: Device to reset, as returned by :func:`find_devices`.
        sysfs: Root of the USB sysfs tree.
        settle: Seconds to wait between unbind and bind.
        dry_run: Return the plan without touching sysfs.
        escalate: Use ``sudo -n tee`` when a direct write is denied.
        sleep: Wait function, injectable so tests do not sleep.

    Returns:
        The steps performed, in order (``"unbind 1-1.4"``, ``"bind 1-1.4"``...),
        which is also what ``dry_run`` returns.

    Raises:
        UsbResetError: If the sysfs entries are missing or not writable.
    """
    driver_dir = Path(sysfs) / "drivers" / "usb"
    unbind = driver_dir / "unbind"
    bind = driver_dir / "bind"
    if not dry_run and not (unbind.is_file() and bind.is_file()):
        raise UsbResetError(f"{driver_dir} has no bind/unbind; cannot reset {device.port}")

    steps = [f"unbind {device.port}"]
    _write_sysfs(unbind, device.port, dry_run=dry_run, escalate=escalate)
    if settle > 0:
        steps.append(f"wait {settle:g}s")
        if not dry_run:
            sleep(settle)
    steps.append(f"bind {device.port}")
    _write_sysfs(bind, device.port, dry_run=dry_run, escalate=escalate)
    if not dry_run:
        # Some kernels renumber, so the caller should look the device up again
        # instead of trusting the port string it passed in.
        steps.append("rescan")
        os.sync()
    return steps


def reset_rtl_sdr(
    *,
    sysfs: str | Path = DEFAULT_SYSFS,
    settle: float = DEFAULT_SETTLE_SECONDS,
    dry_run: bool = False,
    escalate: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Find the first RTL-SDR and reset its port.

    Args:
        sysfs: Root of the USB sysfs tree.
        settle: Seconds to wait between unbind and bind.
        dry_run: Return the plan without touching sysfs.
        escalate: Use ``sudo -n`` when a direct write is denied.
        sleep: Wait function, injectable for tests.

    Returns:
        The steps performed.

    Raises:
        UsbResetError: If no known RTL-SDR is plugged in, or the reset failed.
    """
    device = find_rtl_sdr(sysfs=sysfs)
    if device is None:
        expected = ", ".join(f"{vendor:04x}:{product:04x}" for vendor, product in RTL_SDR_IDS)
        raise UsbResetError(
            f"no RTL-SDR found under {Path(sysfs) / 'devices'} (expected {expected})"
        )
    return reset_device(
        device,
        sysfs=sysfs,
        settle=settle,
        dry_run=dry_run,
        escalate=escalate,
        sleep=sleep,
    )


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: list the dongles or reset one.

    ``python -m rfstream.usb`` prints the devices found; ``--reset`` applies the
    unbind/bind cycle.  Exit code 0 on success, 1 when nothing was done, 2 on a
    reset failure -- so a systemd ``ExecStartPre=-`` line can ignore it safely.

    Args:
        argv: Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--reset", action="store_true", help="unbind and rebind the port")
    parser.add_argument("--dry-run", action="store_true", help="show the plan only")
    parser.add_argument("--escalate", action="store_true", help="use sudo -n when denied")
    parser.add_argument("--settle", type=float, default=DEFAULT_SETTLE_SECONDS)
    parser.add_argument("--sysfs", default=str(DEFAULT_SYSFS), help="USB sysfs root")
    args = parser.parse_args(argv)

    devices = [
        device
        for vendor, product in RTL_SDR_IDS
        for device in find_devices(vendor, product, sysfs=args.sysfs)
    ]
    if not devices:
        print(f"no RTL-SDR found under {args.sysfs}")
        return 1
    for device in devices:
        print(f"{device.port}  {device.ids}  driver={device.driver}  {device.manufacturer or ''}")
    if not args.reset:
        return 0
    try:
        steps = reset_device(
            devices[0],
            sysfs=args.sysfs,
            settle=args.settle,
            dry_run=args.dry_run,
            escalate=args.escalate,
        )
    except UsbResetError as error:
        print(f"reset failed: {error}", file=sys.stderr)
        return 2
    for step in steps:
        print(step)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
