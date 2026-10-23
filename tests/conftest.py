"""Shared pytest fixtures for the rfstream test suite."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from rfstream.client import RFClient
from rfstream.fakeserver import FakeServer, reserve_udp_port


@pytest.fixture(scope="session", autouse=True)
def _offline_iers() -> None:
    """Keep the astropy IERS table usable on a host without network access.

    The LSRK tests ask astropy for Earth rotation data.  With no network the
    ``IERS_Auto`` table cannot be refreshed, so every ephemeris look-up raises
    ``ValueError: interpolating from IERS_Auto using predictive values that are
    more than 30.0 days old``.  Tests only need *some* consistent rotation model,
    not the latest one: the bundled table plus ``auto_max_age = None`` gives a
    deterministic answer.  The library itself never touches this configuration.
    """
    try:
        from astropy.utils import iers
    except ImportError:  # astropy is an optional extra
        return
    iers.conf.auto_download = False
    iers.conf.auto_max_age = None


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
