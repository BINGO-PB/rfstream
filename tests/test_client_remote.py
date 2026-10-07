"""End-to-end tests against the loopback fake daemon (control + UDP)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rfstream.client import ClientState, RFClient, RFClientStateError
from rfstream.control import RFControlClient, RFControlError
from rfstream.fakeserver import FakeServer
from rfstream.observation import Observation


def remote_client(server: FakeServer) -> RFClient:
    """Build a client pointed at a running fake daemon."""
    return RFClient(
        "127.0.0.1",
        control_port=server.control_port,
        data_port=server.data_port,
        stream_timeout=5.0,
    )


def test_control_plane_probe(fake_server: FakeServer) -> None:
    control = RFControlClient("127.0.0.1", fake_server.control_port)
    status = control.status()
    assert status["ok"] is True
    assert status["streaming"] is False
    assert status["format"] == "CU8"
    assert status["protocol"] == 1


def test_client_full_cycle(fake_server: FakeServer) -> None:
    client = remote_client(fake_server)
    with client:
        assert client.state is ClientState.CONNECTED
        status = client.configure(
            center_frequency=1_420_405_751.0,
            sample_rate=2.4e6,
            gain="auto",
        )
        assert status.sample_rate == 2.4e6
        assert status.center_frequency == 1_420_405_751.0
        assert status.data_port == fake_server.data_port
        assert fake_server.status()["gain"] == "auto"

        client.start()
        assert fake_server.status()["streaming"] is True
        block = client.read(16_384)
        assert block.nsamples >= 16_384
        assert block.sample_rate == 2.4e6
        assert block.center_frequency == 1_420_405_751.0
        assert block.lost_packets == 0

        client.stop()
        assert fake_server.status()["streaming"] is False
    assert client.state is ClientState.DISCONNECTED


def test_observe_over_udp_records_valid_observation(
    fake_server: FakeServer, tmp_path: Path
) -> None:
    client = remote_client(fake_server)
    with client:
        client.configure(sample_rate=2.4e6, center_frequency=1_420_405_751.0, gain=40)
        client.start()
        observation = client.observe(duration=0.05, output=tmp_path / "udp_001")
        client.stop()

    assert observation.metadata.source == "udp"
    # UDP blocks always contain whole datagrams, so the client can overshoot the
    # requested sample count by at most one payload.
    assert 120_000 <= observation.sample_count < 120_000 + fake_server.payload_samples
    assert observation.metadata.extra["target"] == "127.0.0.1"

    reopened = Observation.from_path(tmp_path / "udp_001.cu8")
    assert reopened.sample_count == observation.sample_count
    blocks = list(reopened.iter_blocks(16_384))
    assert sum(block.nsamples for block in blocks) == observation.sample_count


def test_daemon_settings_are_applied_on_start(fake_server: FakeServer) -> None:
    client = remote_client(fake_server)
    with client:
        client.configure(sample_rate=1.2e6, center_frequency=1_420_000_000.0, gain=20.0)
        client.start()
        block = client.read(4096)
        client.stop()
    assert block.sample_rate == 1.2e6
    assert block.center_frequency == 1_420_000_000.0
    assert fake_server.status()["gain"] == 20.0


def test_reconfigure_after_stop(fake_server: FakeServer) -> None:
    client = remote_client(fake_server)
    with client:
        client.configure(sample_rate=2.4e6)
        client.start()
        client.read(4096)
        client.stop()
        status = client.configure(sample_rate=1.2e6)
        assert status.sample_rate == 1.2e6
        client.start()
        block = client.read(4096)
        client.stop()
    assert block.sample_rate == 1.2e6


def test_unknown_command_reports_error(fake_server: FakeServer) -> None:
    control = RFControlClient("127.0.0.1", fake_server.control_port)
    with pytest.raises(RFControlError, match="unknown command"):
        control.request("launch")


def test_unreachable_daemon_raises() -> None:
    client = RFClient("127.0.0.1", control_port=1, timeout=0.5)
    with pytest.raises(RFControlError):
        client.connect()
    assert client.state is ClientState.DISCONNECTED


def test_stop_requires_streaming_state(fake_server: FakeServer) -> None:
    client = remote_client(fake_server)
    with client:
        client.configure(sample_rate=2.4e6)
        with pytest.raises(RFClientStateError):
            client.stop()
