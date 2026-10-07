"""Shared pytest fixtures for the rfstream test suite."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from rfstream.client import RFClient
from rfstream.fakeserver import FakeServer, reserve_udp_port


@pytest.fixture
def fake_server() -> Iterator[FakeServer]:
    """Run a loopback fake daemon on ephemeral ports."""
    server = FakeServer(control_port=0, data_port=reserve_udp_port(), seed=7)
    server.start()
    try:
        yield server
    finally:
        server.stop(timeout=2.0)


@pytest.fixture
def radio_client() -> Iterator[RFClient]:
    """A configured, streaming fake client."""
    client = RFClient.fake(seed=23, signal_frequency=1_420_405_751.0)
    client.configure(center_frequency=1_420_405_751.0, sample_rate=240_000.0, gain=40)
    client.start()
    try:
        yield client
    finally:
        client.stop()
        client.disconnect()
