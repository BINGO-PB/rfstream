"""Discovery: local interfaces, network sweep, ssh inspection and aggregation.

The network sweep is exercised against the real :class:`FakeServer` on loopback,
so the probe speaks the same protocol the daemon does; everything that touches
hardware or another machine is injected.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace

import pytest

from rfstream import discovery
from rfstream.discovery import (
    Credentials,
    DiscoveryConfig,
    DiscoveryError,
    HostInspection,
    HostProbe,
    UhdDevice,
    discover_sources,
    inspect_host,
    iter_hosts,
    local_subnets,
    parse_inspection,
    parse_uhd_output,
    probe_control_plane,
    scan_hosts,
    sweep,
)
from rfstream.fakeserver import FakeServer, reserve_udp_port
from rfstream.usb import UsbDevice

UHD_OUTPUT = """[INFO] [UHD] linux; GNU C++ version 13.3.0
--------------------------------------------------
-- UHD Device 0
--------------------------------------------------
Device Address:
    serial: 30A3B7A
    addr: 192.168.10.50
    name:
    product: B210
    type: b200
"""

UHD_USB_ONLY = """--------------------------------------------------
-- UHD Device 0
--------------------------------------------------
Device Address:
    serial: E3R2XYZ
    type: b200
"""


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Each test starts from an empty discovery cache."""
    discovery.clear_cache()
    yield
    discovery.clear_cache()


@pytest.fixture
def daemon():
    """A fake daemon exposing the real control plane on loopback."""
    server = FakeServer(control_port=0, data_port=reserve_udp_port())
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _closed_port() -> int:
    """Return a TCP port that nothing is listening on."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# -- addresses --------------------------------------------------------------


def test_iter_hosts_skips_network_and_broadcast():
    assert iter_hosts("192.168.10.0/30") == ["192.168.10.1", "192.168.10.2"]


def test_iter_hosts_accepts_a_single_address():
    assert iter_hosts("192.168.10.2/32") == ["192.168.10.2"]


def test_iter_hosts_rejects_garbage():
    with pytest.raises(DiscoveryError):
        iter_hosts("not-a-network")


def test_local_subnets_derives_the_masked_block(monkeypatch):
    monkeypatch.setattr(discovery, "local_ipv4_addresses", lambda: ["192.168.10.100"])
    assert local_subnets() == ["192.168.10.0/24"]


def test_local_subnets_rejects_an_impossible_prefix():
    with pytest.raises(DiscoveryError):
        local_subnets(prefix=99)


def test_local_ipv4_addresses_never_returns_loopback(monkeypatch):
    monkeypatch.setattr(discovery, "_primary_address", lambda: None)
    monkeypatch.setattr(discovery, "_interface_addresses", lambda: ["127.0.0.1"])
    monkeypatch.setattr(
        discovery.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (2, 1, 6, "", ("127.0.1.1", 0)),
        ],
    )
    assert discovery.local_ipv4_addresses() == []


def test_local_ipv4_addresses_sees_a_secondary_interface(monkeypatch):
    """A dedicated instrument adapter has no default route; it must still count."""
    monkeypatch.setattr(discovery, "_primary_address", lambda: "150.165.37.54")
    monkeypatch.setattr(discovery, "_interface_addresses", lambda: ["192.168.10.100"])
    monkeypatch.setattr(discovery.socket, "getaddrinfo", lambda *args, **kwargs: [])
    assert discovery.local_ipv4_addresses() == ["150.165.37.54", "192.168.10.100"]


def test_local_subnets_covers_the_instrument_adapter(monkeypatch):
    monkeypatch.setattr(discovery, "_primary_address", lambda: "150.165.37.54")
    monkeypatch.setattr(discovery, "_interface_addresses", lambda: ["192.168.10.100"])
    monkeypatch.setattr(discovery.socket, "getaddrinfo", lambda *args, **kwargs: [])
    assert local_subnets() == ["150.165.37.0/24", "192.168.10.0/24"]


# -- control plane ----------------------------------------------------------


def test_probe_control_plane_reads_the_daemon_status(daemon):
    status = probe_control_plane("127.0.0.1", daemon.control_port, timeout=2.0)
    assert status is not None
    assert status["protocol"] >= 1
    assert status["format"] == "CU8"


def test_probe_control_plane_ignores_a_closed_port():
    assert probe_control_plane("127.0.0.1", _closed_port(), timeout=0.3) is None


def test_scan_hosts_finds_the_daemon_and_orders_the_result(daemon):
    found = scan_hosts(
        ["127.0.0.1/32"],
        control_port=daemon.control_port,
        timeout=2.0,
        workers=2,
    )
    assert list(found) == ["127.0.0.1"]
    assert found["127.0.0.1"]["streaming"] is False


def test_scan_hosts_without_subnets_returns_empty():
    assert scan_hosts([]) == {}


def test_sweep_checks_both_ports_in_one_pass(daemon, monkeypatch):
    monkeypatch.setattr(discovery, "_port_open", lambda host, port, timeout: True)
    probes = sweep(
        ["127.0.0.1/32"], control_port=daemon.control_port, timeout=2.0, ssh=True
    )
    assert [probe.host for probe in probes] == ["127.0.0.1"]
    assert probes[0].daemon is True
    assert probes[0].ssh_open is True


def test_sweep_skips_port_22_when_ssh_is_off(daemon):
    probes = sweep(["127.0.0.1/32"], control_port=daemon.control_port, timeout=2.0)
    assert probes[0].ssh_open is False
    assert probes[0].daemon is True


# -- ssh inspection ---------------------------------------------------------


def test_parse_inspection_reads_the_snippet_output():
    stdout = (
        "RFSTREAMD=/usr/local/bin/rfstreamd\n"
        "SERVICE=active\n"
        "RTLSDR=/sys/bus/usb/devices/1-1.4/uevent\n"
    )
    inspection = parse_inspection("192.168.10.2", stdout)
    assert inspection.acquisition_host is True
    assert inspection.service == "active"
    assert inspection.rfstreamd == "/usr/local/bin/rfstreamd"
    assert inspection.uhd == ()


def test_parse_inspection_handles_a_bare_host():
    inspection = parse_inspection(
        "192.168.10.9", "RFSTREAMD=-\nSERVICE=unknown\nRTLSDR=\n"
    )
    assert inspection.rfstreamd is None
    assert inspection.service is None
    assert inspection.acquisition_host is False
    assert inspection.useful is False


def test_inspect_host_keeps_the_password_out_of_argv(monkeypatch):
    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="RFSTREAMD=/usr/local/bin/rfstreamd\nSERVICE=active\nRTLSDR=\n",
            stderr="",
        )

    monkeypatch.setattr(discovery.shutil, "which", lambda name: "/usr/bin/sshpass")
    monkeypatch.setattr(discovery.subprocess, "run", fake_run)
    credentials = Credentials(username="uirapuru", password="s3cret")
    inspection = inspect_host("192.168.10.2", credentials)

    assert inspection.rfstreamd == "/usr/local/bin/rfstreamd"
    assert "s3cret" not in " ".join(seen["argv"])
    assert seen["env"]["SSHPASS"] == "s3cret"
    assert "uirapuru@192.168.10.2" in seen["argv"]


def test_inspect_host_reports_a_missing_sshpass(monkeypatch):
    monkeypatch.setattr(discovery.shutil, "which", lambda name: None)
    inspection = inspect_host("192.168.10.2", Credentials(password="s3cret"))
    assert inspection.reachable is False
    assert "sshpass" in str(inspection.error)


def test_inspect_host_surfaces_the_ssh_failure(monkeypatch):
    monkeypatch.setattr(discovery.shutil, "which", lambda name: "/usr/bin/ssh")
    monkeypatch.setattr(
        discovery.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 255, stdout="", stderr="Permission denied (publickey)."
        ),
    )
    inspection = inspect_host("192.168.10.2", Credentials(username="uirapuru"))
    assert inspection.reachable is False
    assert "Permission denied" in str(inspection.error)


def test_inspect_host_reports_a_timeout_without_dumping_the_argv(monkeypatch):
    def slow_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 0))

    monkeypatch.setattr(discovery.subprocess, "run", slow_run)
    inspection = inspect_host("10.0.0.2", Credentials(username="uirapuru"), timeout=3.0)

    assert inspection.reachable is False
    assert "sem resposta" in str(inspection.error)
    assert "BatchMode" not in str(inspection.error)


def test_credentials_repr_hides_the_password():
    assert "s3cret" not in repr(Credentials(username="uirapuru", password="s3cret"))


def test_probe_script_goes_through_stdin_not_argv(monkeypatch):
    """O ssh remoto junta os argumentos numa linha: aspas em ``sh -c`` quebram."""
    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["input"] = kwargs["input"]
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(discovery.subprocess, "run", fake_run)
    inspect_host("10.0.0.2", Credentials(username="uirapuru"))

    assert seen["argv"][-2:] == ["sh", "-s"]
    assert seen["input"] == discovery.PROBE_SCRIPT


def test_probe_script_matches_the_hex_format_sysfs_writes():
    """O sysfs imprime ``PRODUCT=bda/2838/100``; ``0bda`` nunca casava."""
    assert "(0bda|bda)" in discovery.PROBE_SCRIPT
    assert "/283[28]" in discovery.PROBE_SCRIPT


def test_inspect_host_expands_the_tilde_in_the_key(monkeypatch):
    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return subprocess.CompletedProcess(
            argv, 0, stdout="RFSTREAMD=-\nSERVICE=unknown\nRTLSDR=\n", stderr=""
        )

    monkeypatch.setattr(discovery.subprocess, "run", fake_run)
    inspect_host("10.0.0.2", Credentials(username="uirapuru", key_path="~/.ssh/id_rsa"))

    argv = seen["argv"]
    assert os.path.expanduser("~/.ssh/id_rsa") in argv
    assert "~/.ssh/id_rsa" not in argv


# -- UHD devices ------------------------------------------------------------


def test_parse_uhd_output_keeps_address_and_serial_together():
    (device,) = parse_uhd_output(UHD_OUTPUT)
    assert device.name == "B210"
    assert device.address == "192.168.10.50"
    assert device.serial == "30A3B7A"


def test_parse_uhd_output_without_devices_is_empty():
    assert parse_uhd_output("[INFO] [UHD] linux\nNo UHD Devices Found\n") == []


def test_uhd_target_uses_address_for_network_and_serial_for_usb():
    assert UhdDevice("B210", address="192.168.10.50").target == "uhd://192.168.10.50"
    assert UhdDevice("B210", serial="E3R2XYZ").target == "uhd://?args=serial=E3R2XYZ"
    # sem endereço nem serial vale o device padrão; ``uhd://local`` não abria nada
    assert UhdDevice("B210").target == "uhd://"


def test_uhd_cli_reads_the_device_blocks_from_stderr(monkeypatch):
    """UHD 4.x manda o bloco do device para stderr em algumas builds."""
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr=UHD_OUTPUT)

    monkeypatch.setattr(
        discovery.shutil, "which", lambda name: "/usr/bin/uhd_find_devices"
    )
    monkeypatch.setattr(discovery.subprocess, "run", fake_run)

    (device,) = discovery._uhd_via_cli(5.0)
    assert device.address == "192.168.10.50"
    assert calls == [["/usr/bin/uhd_find_devices"]]


def test_uhd_cli_queries_explicit_addresses(monkeypatch):
    """O broadcast não cruza sub-redes: um USRP fora da rede precisa ser endereçado."""
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        stderr = UHD_OUTPUT if "--args" in argv else "No UHD Devices Found\n"
        return subprocess.CompletedProcess(
            argv, 0 if "--args" in argv else 1, "", stderr
        )

    monkeypatch.setattr(
        discovery.shutil, "which", lambda name: "/usr/bin/uhd_find_devices"
    )
    monkeypatch.setattr(discovery.subprocess, "run", fake_run)

    (device,) = discovery._uhd_via_cli(5.0, ("192.168.10.50",))

    assert device.address == "192.168.10.50"
    assert calls[1][1:] == ["--args", "addr=192.168.10.50"]


def test_uhd_executable_is_found_outside_the_path(monkeypatch):
    """O console pode rodar com um PATH que não tem /usr/local/bin."""
    monkeypatch.delenv(discovery.UHD_DEVICE_ENV, raising=False)
    monkeypatch.setattr(discovery.shutil, "which", lambda name: None)
    monkeypatch.setattr(discovery.os, "access", lambda path, mode: True)

    assert discovery._uhd_executable() == discovery.UHD_DEVICE_CANDIDATES[0]


def test_uhd_executable_honours_the_environment_override(monkeypatch):
    monkeypatch.setenv(discovery.UHD_DEVICE_ENV, "/opt/custom/uhd_find_devices")
    monkeypatch.setattr(discovery.os, "access", lambda path, mode: True)

    assert discovery._uhd_executable() == "/opt/custom/uhd_find_devices"


def test_images_dir_prefers_the_environment(monkeypatch, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "usrp_n200_r2_fpga.bin").write_bytes(b"x")
    monkeypatch.setenv("UHD_IMAGES_DIR", str(images))

    assert discovery._images_dir([]) == str(images)


def test_images_dir_falls_back_to_a_populated_install(monkeypatch, tmp_path):
    """Uma build em /usr/local sem imagens não pode esconder as do pacote."""
    images = tmp_path / "images"
    images.mkdir()
    (images / "usrp_n200_r2_fpga.bin").write_bytes(b"x")
    empty = tmp_path / "vazio"
    empty.mkdir()
    monkeypatch.delenv("UHD_IMAGES_DIR", raising=False)

    assert discovery._images_dir([str(empty), str(images)]) == str(images)


def test_images_dir_without_any_image_is_none(monkeypatch, tmp_path):
    empty = tmp_path / "vazio"
    empty.mkdir()
    monkeypatch.delenv("UHD_IMAGES_DIR", raising=False)

    assert discovery._images_dir([str(empty)]) is None


def test_uhd_cli_exports_the_images_dir_when_missing(monkeypatch, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "usrp_n200_r2_fpga.bin").write_bytes(b"x")
    seen: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        seen["env"] = kwargs["env"]
        return subprocess.CompletedProcess(argv, 1, "", "No UHD Devices Found\n")

    monkeypatch.delenv("UHD_IMAGES_DIR", raising=False)
    monkeypatch.setattr(discovery, "UHD_IMAGE_DIRS", (str(images),))
    monkeypatch.setattr(
        discovery.shutil, "which", lambda name: "/usr/bin/uhd_find_devices"
    )
    monkeypatch.setattr(discovery.subprocess, "run", fake_run)

    discovery._uhd_via_cli(5.0)

    assert seen["env"]["UHD_IMAGES_DIR"] == str(images)


# -- IP conflicts -----------------------------------------------------------


ARP_TABLE = """IP address       HW type     Flags       HW address            Mask     Device
192.168.10.2     0x1         0x2         b8:27:eb:d7:ad:a6     *        eth0
192.168.10.150   0x1         0x2         00:08:ee:40:4e:9f     *        eth0
192.168.10.151   0x1         0x0         00:00:00:00:00:00     *        eth0
"""


def test_arp_neighbors_skips_incomplete_entries(tmp_path):
    table = tmp_path / "arp"
    table.write_text(ARP_TABLE, encoding="utf-8")

    neighbours = discovery.arp_neighbors(table)

    assert neighbours == {
        "192.168.10.2": "b8:27:eb:d7:ad:a6",
        "192.168.10.150": "00:08:ee:40:4e:9f",
    }


def test_arp_neighbors_survives_a_missing_table(tmp_path):
    assert discovery.arp_neighbors(tmp_path / "nao-existe") == {}


def test_duplicate_macs_flags_one_mac_on_two_addresses():
    neighbours = {"10.0.0.1": "aa:bb", "10.0.0.2": "aa:bb", "10.0.0.3": "cc:dd"}
    assert discovery.duplicate_macs(neighbours) == {"aa:bb": ["10.0.0.1", "10.0.0.2"]}


def test_conflict_switches_the_usrp_to_the_serial(monkeypatch):
    """USRP no mesmo IP do rfstreamd: `uhd://<ip>` abriria a máquina errada."""
    _scaffold(monkeypatch, hosts={"192.168.10.50": {"protocol": 1, "streaming": False}})
    monkeypatch.setattr(
        discovery,
        "discover_uhd",
        lambda timeout, addrs=(): [
            UhdDevice("X310", address="192.168.10.50", serial="E3R2XYZ")
        ],
    )

    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)

    usrp = [source for source in sources if source.kind == "uhd"]
    assert usrp[0].target == "uhd://?args=serial=E3R2XYZ"
    assert usrp[0].details["conflict"] == "192.168.10.50"


def test_conflict_without_serial_keeps_the_address(monkeypatch):
    _scaffold(monkeypatch, hosts={"192.168.10.50": {"protocol": 1, "streaming": False}})
    monkeypatch.setattr(
        discovery,
        "discover_uhd",
        lambda timeout, addrs=(): [UhdDevice("X310", address="192.168.10.50")],
    )

    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)

    usrp = next(source for source in sources if source.kind == "uhd")
    assert usrp.target == "uhd://192.168.10.50"
    assert usrp.details["conflict"] == "192.168.10.50"


def test_diagnose_reports_interfaces_arp_and_sources(monkeypatch):
    _scaffold(monkeypatch, hosts={})
    monkeypatch.setattr(discovery, "local_ipv4_addresses", lambda: ["192.168.10.100"])
    monkeypatch.setattr(
        discovery,
        "arp_neighbors",
        lambda path="/proc/net/arp": {"192.168.10.150": "00:08:ee:40:4e:9f"},
    )
    monkeypatch.setattr(discovery, "discover_uhd", lambda timeout, addrs=(): [])
    monkeypatch.setattr(
        discovery, "_uhd_executable", lambda: "/usr/bin/uhd_find_devices"
    )

    report = "\n".join(discovery.diagnose(DiscoveryConfig(ssh=False)))

    assert "192.168.10.100" in report
    assert "00:08:ee:40:4e:9f" in report
    assert "nenhum USRP visível" in report
    assert "fake fake://" in report


def test_parse_inspection_collects_the_remote_usrp():
    stdout = (
        "RFSTREAMD=-\nSERVICE=unknown\nRTLSDR=\nUHD_BEGIN\n" + UHD_OUTPUT + "UHD_END\n"
    )
    inspection = parse_inspection("192.168.10.60", stdout)

    assert inspection.acquisition_host is False
    assert inspection.useful is True
    (device,) = inspection.uhd
    assert device.address == "192.168.10.50"


def test_parse_inspection_ignores_empty_uhd_markers():
    inspection = parse_inspection(
        "10.0.0.9", "RFSTREAMD=-\nSERVICE=unknown\nRTLSDR=\nUHD_BEGIN\nUHD_END\n"
    )
    assert inspection.uhd == ()
    assert inspection.useful is False


# -- aggregation ------------------------------------------------------------


def _scaffold(monkeypatch, *, hosts, inspection=None, ssh_open=False):
    """Replace hardware access with deterministic answers."""
    monkeypatch.setattr(discovery, "local_subnets", lambda prefix=24: ["10.0.0.0/30"])
    monkeypatch.setattr(
        discovery,
        "find_rtl_sdr",
        lambda: UsbDevice(port="1-1.4", vendor_id=0x0BDA, product_id=0x2838),
    )
    monkeypatch.setattr(
        discovery,
        "discover_uhd",
        lambda timeout, addrs=(): [UhdDevice("B210", address="192.168.10.50")],
    )
    probes = [
        HostProbe(host=host, status=status, ssh_open=ssh_open)
        for host, status in hosts.items()
    ]
    monkeypatch.setattr(discovery, "sweep", lambda *args, **kwargs: probes)
    monkeypatch.setattr(discovery, "_port_open", lambda host, port, timeout: True)
    if inspection is not None:
        monkeypatch.setattr(
            discovery, "inspect_host", lambda host, credentials, timeout: inspection
        )


def test_discover_sources_groups_the_families(monkeypatch):
    _scaffold(monkeypatch, hosts={"10.0.0.2": {"protocol": 1, "streaming": False}})
    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)

    assert [source.kind for source in sources] == [
        "fake",
        "rtlsdr-local",
        "uhd",
        "rtlsdr-host",
    ]
    assert sources[0].target == "fake://"
    assert sources[1].target == "tcp://127.0.0.1:50001"
    assert sources[2].target == "uhd://192.168.10.50"
    assert sources[3].target == "tcp://10.0.0.2:50001"


def test_discover_sources_skips_the_dongle_without_one(monkeypatch):
    _scaffold(monkeypatch, hosts={})
    monkeypatch.setattr(discovery, "find_rtl_sdr", lambda: None)
    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)
    assert [source.kind for source in sources] == ["fake", "uhd"]


def test_discover_sources_adds_a_host_found_only_over_ssh(monkeypatch):
    _scaffold(
        monkeypatch,
        hosts={"10.0.0.2": None},
        ssh_open=True,
        inspection=HostInspection(
            host="10.0.0.2", rfstreamd="/usr/local/bin/rfstreamd", service="active"
        ),
    )
    config = DiscoveryConfig(
        subnets=("10.0.0.2/32",),
        credentials=Credentials(username="uirapuru", key_path="~/.ssh/id_ed25519"),
    )
    sources = discover_sources(config, use_cache=False)
    remote = [source for source in sources if source.kind == "rtlsdr-host"]
    assert len(remote) == 1
    assert remote[0].host == "10.0.0.2"
    assert remote[0].details["ssh"] is True


def test_discover_sources_ignores_an_ssh_host_without_hardware(monkeypatch):
    _scaffold(
        monkeypatch,
        hosts={"10.0.0.2": None},
        ssh_open=True,
        inspection=HostInspection(host="10.0.0.2"),
    )
    config = DiscoveryConfig(
        subnets=("10.0.0.2/32",),
        credentials=Credentials(username="uirapuru", key_path="~/.ssh/id_ed25519"),
    )
    sources = discover_sources(config, use_cache=False)
    assert [source.kind for source in sources] == ["fake", "rtlsdr-local", "uhd"]


def test_discover_sources_reports_a_remote_usrp_as_uhd(monkeypatch):
    """USRP atrás de outro host sai como ``uhd://``, não como ``tcp://``."""
    _scaffold(
        monkeypatch,
        hosts={"10.0.0.2": None},
        ssh_open=True,
        inspection=HostInspection(
            host="10.0.0.2",
            uhd=(UhdDevice("B210", address="192.168.10.51"),),
        ),
    )
    config = DiscoveryConfig(
        subnets=("10.0.0.0/30",),
        credentials=Credentials(username="uirapuru"),
    )

    sources = discover_sources(config, use_cache=False)

    # o scaffolding também simula um USRP local: aqui interessa o remoto
    usrp = [
        source
        for source in sources
        if source.kind == "uhd" and source.details.get("via")
    ]
    assert len(usrp) == 1
    assert usrp[0].target == "uhd://192.168.10.51"
    assert usrp[0].details["via"] == "10.0.0.2"
    # o host não tem daemon nem dongle: não pode virar ``tcp://``
    assert not [source for source in sources if source.kind == "rtlsdr-host"]


def test_discover_sources_reports_both_daemon_and_usrp_on_one_host(monkeypatch):
    """O mesmo host pode servir o daemon do dongle e um USRP."""
    _scaffold(
        monkeypatch,
        hosts={"10.0.0.2": None},
        ssh_open=True,
        inspection=HostInspection(
            host="10.0.0.2",
            rfstreamd="/usr/local/bin/rfstreamd",
            uhd=(UhdDevice("B210", serial="E3R2XYZ"),),
        ),
    )
    config = DiscoveryConfig(
        subnets=("10.0.0.0/30",),
        credentials=Credentials(username="uirapuru"),
    )

    sources = discover_sources(config, use_cache=False)
    kinds = [source.kind for source in sources]

    assert "rtlsdr-host" in kinds
    assert "uhd" in kinds
    remote = [
        source.target
        for source in sources
        if source.kind == "uhd" and source.details.get("via") == "10.0.0.2"
    ]
    assert remote == ["uhd://?args=serial=E3R2XYZ"]


def test_discover_sources_survives_a_broken_family(monkeypatch):
    """Uma família quebrada não pode esconder as outras."""
    _scaffold(monkeypatch, hosts={"10.0.0.2": {"protocol": 1, "streaming": False}})

    def explode(timeout, addrs=()):
        raise RuntimeError("uhd quebrado")

    monkeypatch.setattr(discovery, "discover_uhd", explode)

    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)

    assert [source.kind for source in sources] == [
        "fake",
        "rtlsdr-local",
        "rtlsdr-host",
    ]


def test_discover_sources_deduplicates_by_target(monkeypatch):
    _scaffold(monkeypatch, hosts={"10.0.0.2": {"protocol": 1, "streaming": False}})
    monkeypatch.setattr(
        discovery,
        "discover_uhd",
        lambda timeout, addrs=(): [
            UhdDevice("B210", address="192.168.10.50"),
            UhdDevice("B210", address="192.168.10.50"),
        ],
    )

    sources = discover_sources(DiscoveryConfig(ssh=False), use_cache=False)

    targets = [source.target for source in sources]
    assert len(targets) == len(set(targets))


def test_max_ssh_hosts_caps_the_inspections(monkeypatch):
    calls = []

    def counting_inspect(host, credentials, timeout):
        calls.append(host)
        return HostInspection(host=host, rtlsdr=True)

    _scaffold(
        monkeypatch,
        hosts={"10.0.0.1": None, "10.0.0.2": None},
        ssh_open=True,
    )
    monkeypatch.setattr(discovery, "inspect_host", counting_inspect)
    config = DiscoveryConfig(
        subnets=("10.0.0.0/30",),
        credentials=Credentials(username="uirapuru"),
        max_ssh_hosts=1,
    )

    sources = discover_sources(config, use_cache=False)

    assert calls == ["10.0.0.1"]
    assert sum(1 for source in sources if source.kind == "rtlsdr-host") == 1


def test_discover_sources_reuses_the_cache(monkeypatch):
    calls = []

    def counting_sweep(*args, **kwargs):
        calls.append(1)
        return []

    _scaffold(monkeypatch, hosts={})
    monkeypatch.setattr(discovery, "sweep", counting_sweep)
    config = DiscoveryConfig(ssh=False)

    discover_sources(config)
    discover_sources(config)
    assert len(calls) == 1

    discover_sources(config, use_cache=False)
    assert len(calls) == 2


def test_discover_sources_cache_is_keyed_by_config(monkeypatch):
    calls = []

    def counting_sweep(*args, **kwargs):
        calls.append(1)
        return []

    _scaffold(monkeypatch, hosts={})
    monkeypatch.setattr(discovery, "sweep", counting_sweep)

    discover_sources(DiscoveryConfig(ssh=False))
    discover_sources(replace(DiscoveryConfig(ssh=False), control_port=50999))
    assert len(calls) == 2


def test_discover_sources_cache_invalidates_when_the_password_changes(monkeypatch):
    """Trocar a senha refaz a varredura, mas a senha não entra na chave."""
    calls = []

    def counting_sweep(*args, **kwargs):
        calls.append(1)
        return []

    _scaffold(monkeypatch, hosts={})
    monkeypatch.setattr(discovery, "sweep", counting_sweep)
    antiga = DiscoveryConfig(
        credentials=Credentials(
            username="uirapuru", password="senha-antiga-do-appliance"
        )
    )
    nova = replace(
        antiga,
        credentials=Credentials(
            username="uirapuru", password="senha-nova-do-appliance"
        ),
    )

    discover_sources(antiga)
    discover_sources(antiga)  # cache quente: não varre de novo
    assert len(calls) == 1

    discover_sources(nova)  # senha diferente: a resposta não pode ser reaproveitada
    assert len(calls) == 2

    discover_sources(nova)  # e a nova senha também tem cache
    assert len(calls) == 2

    assert "senha-antiga-do-appliance" not in discovery._cache_key(antiga)
