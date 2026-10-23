"""Tests for :mod:`rfstream.usb`: discovery and the unbind/bind reset.

The real sysfs tree is never touched: each test builds a small fake one, which
is also the only way to exercise the failure paths (no bind/unbind, read-only
attribute) without root.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rfstream.usb import (
    RTL_SDR_IDS,
    UsbDevice,
    UsbResetError,
    find_devices,
    find_rtl_sdr,
    main,
    reset_device,
    reset_rtl_sdr,
)

VENDOR = 0x0BDA
PRODUCT = 0x2838


def make_tree(
    root: Path,
    *,
    ports: tuple[str, ...] = ("1-1.4",),
    vendor: int = VENDOR,
    product: int = PRODUCT,
    with_driver_files: bool = True,
    manufacturer: str | None = "Realtek",
) -> Path:
    """Build a fake ``/sys/bus/usb`` tree and return its root."""
    devices = root / "devices"
    devices.mkdir(parents=True)
    for port in ports:
        entry = devices / port
        entry.mkdir()
        (entry / "idVendor").write_text(f"{vendor:04x}\n", encoding="utf-8")
        (entry / "idProduct").write_text(f"{product:04x}\n", encoding="utf-8")
        if manufacturer is not None:
            (entry / "manufacturer").write_text(f"{manufacturer}\n", encoding="utf-8")
        interface = entry / (port + ":1.0")
        interface.mkdir()
        driver = interface / "driver"
        driver.mkdir()
        (driver / "name").write_text("dvb_usb_rtl28xxu\n", encoding="utf-8")
    driver_dir = root / "drivers" / "usb"
    driver_dir.mkdir(parents=True)
    if with_driver_files:
        (driver_dir / "unbind").write_text("", encoding="utf-8")
        (driver_dir / "bind").write_text("", encoding="utf-8")
    return root


def test_a_dongle_is_found_by_vendor_and_product(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    devices = find_devices(VENDOR, PRODUCT, sysfs=root)

    assert [device.port for device in devices] == ["1-1.4"]
    assert devices[0].ids == "0bda:2838"
    assert devices[0].manufacturer == "Realtek"


def test_the_interface_driver_is_reported(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    assert find_devices(VENDOR, PRODUCT, sysfs=root)[0].driver == "dvb_usb_rtl28xxu"


def test_a_different_vendor_is_ignored(tmp_path: Path) -> None:
    root = make_tree(tmp_path, vendor=0x1234)
    assert find_devices(VENDOR, PRODUCT, sysfs=root) == []


def test_entries_without_ids_are_skipped(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    (root / "devices" / "usb1").mkdir()
    assert len(find_devices(sysfs=root)) == 1


def test_a_missing_tree_yields_no_devices(tmp_path: Path) -> None:
    assert find_devices(sysfs=tmp_path / "absent") == []


def test_find_rtl_sdr_knows_both_ids(tmp_path: Path) -> None:
    for vendor, product in RTL_SDR_IDS:
        root = make_tree(tmp_path / f"{vendor:04x}{product:04x}", vendor=vendor, product=product)
        found = find_rtl_sdr(sysfs=root)
        assert found is not None
        assert (found.vendor_id, found.product_id) == (vendor, product)


def test_no_dongle_means_none(tmp_path: Path) -> None:
    assert find_rtl_sdr(sysfs=make_tree(tmp_path, vendor=0x1234)) is None


def test_the_reset_unbinds_waits_and_binds(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    device = find_devices(VENDOR, PRODUCT, sysfs=root)[0]
    slept: list[float] = []

    steps = reset_device(device, sysfs=root, settle=2.0, sleep=slept.append)

    assert steps == ["unbind 1-1.4", "wait 2s", "bind 1-1.4", "rescan"]
    assert slept == [2.0]


def test_a_dry_run_writes_nothing(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    device = find_devices(VENDOR, PRODUCT, sysfs=root)[0]
    slept: list[float] = []

    steps = reset_device(device, sysfs=root, dry_run=True, sleep=slept.append)

    assert steps == ["unbind 1-1.4", "wait 2s", "bind 1-1.4"]
    assert slept == []
    assert (root / "drivers" / "usb" / "unbind").read_text(encoding="utf-8") == ""


def test_a_zero_settle_skips_the_wait(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    device = find_devices(VENDOR, PRODUCT, sysfs=root)[0]
    assert reset_device(device, sysfs=root, settle=0.0)[:2] == ["unbind 1-1.4", "bind 1-1.4"]


def test_missing_bind_files_are_reported(tmp_path: Path) -> None:
    root = make_tree(tmp_path, with_driver_files=False)
    device = find_devices(VENDOR, PRODUCT, sysfs=root)[0]
    with pytest.raises(UsbResetError, match="no bind/unbind"):
        reset_device(device, sysfs=root)


def test_a_read_only_attribute_is_reported(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    device = find_devices(VENDOR, PRODUCT, sysfs=root)[0]
    target = tmp_path / "readonly"
    target.mkdir()
    (root / "drivers" / "usb" / "unbind").chmod(0o444)

    with pytest.raises(UsbResetError, match="not writable"):
        reset_device(device, sysfs=root, escalate=False)


def test_reset_rtl_sdr_requires_a_dongle(tmp_path: Path) -> None:
    with pytest.raises(UsbResetError, match="no RTL-SDR found"):
        reset_rtl_sdr(sysfs=make_tree(tmp_path, vendor=0x1234))


def test_reset_rtl_sdr_finds_the_device_itself(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    steps = reset_rtl_sdr(sysfs=root, settle=0.0)
    assert steps[0] == "unbind 1-1.4"


def test_a_device_dataclass_is_frozen() -> None:
    import dataclasses

    device = UsbDevice(port="1-1", vendor_id=VENDOR, product_id=PRODUCT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        device.port = "1-2"  # type: ignore[misc]


def test_the_cli_reports_when_no_dongle_is_present(tmp_path: Path, capsys) -> None:
    root = make_tree(tmp_path, vendor=0x1234)
    assert main(["--sysfs", str(root)]) == 1
    assert "no RTL-SDR found" in capsys.readouterr().out


def test_the_cli_lists_without_touching_the_bus(tmp_path: Path, capsys) -> None:
    root = make_tree(tmp_path)
    assert main(["--sysfs", str(root)]) == 0

    out = capsys.readouterr().out
    assert "1-1.4" in out
    assert "0bda:2838" in out
    assert (root / "drivers" / "usb" / "unbind").read_text(encoding="utf-8") == ""


def test_the_cli_dry_run_prints_the_plan(tmp_path: Path, capsys) -> None:
    root = make_tree(tmp_path)
    assert main(["--sysfs", str(root), "--reset", "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "unbind 1-1.4" in out
    assert "bind 1-1.4" in out


def test_the_cli_returns_two_when_the_reset_fails(tmp_path: Path) -> None:
    root = make_tree(tmp_path, with_driver_files=False)
    assert main(["--sysfs", str(root), "--reset"]) == 2
