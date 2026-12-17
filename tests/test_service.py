"""Exercise the real fake pipeline and the worker's lifecycle under failure."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("xarray")

from rfstream import (
    ClientState,
    ObservationService,
    ObservationSettings,
    RFClient,
    RFClientStateError,
)
from rfstream.analysis import Spectrometer


@pytest.fixture
def settings():
    return ObservationSettings(sample_rate=8192, fft_size=64, integration=0.125)


def test_fake_lifecycle_xarray_and_restart(settings):
    owners = []

    def factory():
        owners.append(threading.get_ident())
        return RFClient.fake(seed=17)

    with ObservationService(client_factory=factory, history_rows=3) as service:
        assert service.connect().result(2).state is ClientState.CONNECTED
        configured = service.configure(settings).result(2)
        assert configured.gain == 40
        assert service.start().result(2).state is ClientState.STREAMING
        first = service.spectra.get(timeout=3)
        assert first.power.dims == ("time", "frequency")
        assert first.sizes["frequency"] == 64
        assert 1 <= first.sizes["time"] <= 3
        assert first.timestamp.min() > 1_700_000_000
        assert np.all(np.diff(first.frequency.values) > 0)
        assert first.attrs["lost_packets"] == 0
        np.testing.assert_allclose(first.time, first.sample / settings.sample_rate)
        stopped = service.stop().result(2)
        assert stopped.state is ClientState.CONFIGURED
        assert service.stop().result(2).state is ClientState.CONFIGURED
        # The in-process fake must not produce minutes of data in a fraction of a second.
        assert stopped.samples_received < settings.sample_rate * 2
        service.start().result(2)
        restarted = service.spectra.get(timeout=3)
        assert restarted.attrs["session"] == 2
        assert restarted.sample.values[0] == 0
        assert service.disconnect().result(2).state is ClientState.DISCONNECTED
    assert owners[0] != threading.get_ident()
    with pytest.raises(RuntimeError, match="closed"):
        service.start()
    service.close()


def test_live_spectra_match_batch_and_clients_only_run_on_worker(settings):
    blocks = []
    owners = []

    class RecordingClient(RFClient):
        def read(self, nsamples):
            owners.append(threading.get_ident())
            block = super().read(nsamples)
            blocks.append(block)
            return block

    with ObservationService(client_factory=lambda: RecordingClient.fake(seed=7)) as service:
        service.configure(settings).result(2)
        service.start().result(2)
        snapshot = service.spectra.get(timeout=3)
        service.stop().result(2)
    expected = Spectrometer(nfft=64, integration=0.125).process(blocks)
    count = snapshot.sizes["time"]
    np.testing.assert_allclose(snapshot.power, expected.power[:count], rtol=1e-5)
    assert set(owners) != {threading.get_ident()}


def test_invalid_commands_do_not_kill_worker(settings):
    with ObservationService() as service:
        with pytest.raises(RFClientStateError, match="configure"):
            service.start().result(2)
        service.configure(settings).result(2)
        service.start().result(2)
        with pytest.raises(RFClientStateError, match="stop"):
            service.configure(settings).result(2)
        service.spectra.get(timeout=3)
        assert service.stop().result(2).state is ClientState.CONFIGURED


def test_bounded_history_and_slow_consumer_do_not_block_stop(settings):
    with ObservationService(history_rows=2, queue_size=2, publish_hz=10) as service:
        service.configure(settings).result(2)
        service.start().result(2)
        # Synchronise with production, then deliberately leave both output queues unread.
        service.spectra.get(timeout=3)
        threading.Event().wait(0.7)
        started = time.monotonic()
        service.stop().result(2)
        assert time.monotonic() - started < 1
        assert service.spectra.qsize() == 2
        assert service.events.qsize() <= 2
        newest = service.spectra.get_nowait()
        assert newest.sizes["time"] <= 2
        assert newest.sample.values[0] > 0


def test_close_interrupts_long_fake_pacing(settings):
    settings = replace(settings, sample_rate=10, fft_size=2)
    service = ObservationService()
    service.configure(settings).result(2)
    service.start().result(2)
    started = time.monotonic()
    service.close(timeout=1)
    assert time.monotonic() - started < 1
    assert any(event.kind == "closed" for event in list(service.events.queue))


def test_command_overflow_cancellation_and_pending_shutdown(settings):
    entered = threading.Event()
    release = threading.Event()

    def factory():
        entered.set()
        assert release.wait(3)
        return RFClient.fake()

    service = ObservationService(client_factory=factory, queue_size=2)
    try:
        first = service.connect()
        assert entered.wait(2)
        cancelled = service.configure(settings)
        assert cancelled.cancel()
        barrier = service.stop()
        with pytest.raises(queue.Full):
            service.stop()
        release.set()
        first.result(2)
        barrier.result(2)
        # A cancelled configure must not take effect.
        with pytest.raises(RFClientStateError, match="configure"):
            service.start().result(2)
    finally:
        release.set()
        service.close()


def test_shutdown_fails_pending_commands(settings):
    entered = threading.Event()
    release = threading.Event()

    def factory():
        entered.set()
        assert release.wait(3)
        return RFClient.fake()

    service = ObservationService(client_factory=factory)
    try:
        first = service.connect()
        assert entered.wait(2)
        pending = service.configure(settings)
        with pytest.raises(TimeoutError):
            service.close(timeout=0.01)
        release.set()
        first.result(2)
        with pytest.raises(RuntimeError, match="closed"):
            pending.result(2)
    finally:
        release.set()
        service.close()


def test_read_error_disconnects_and_allows_reconfiguration(settings):
    fail = threading.Event()
    failed = threading.Event()

    class FailingClient(RFClient):
        def read(self, nsamples):
            if fail.is_set():
                fail.clear()
                failed.set()
                raise TimeoutError("no IQ arrived")
            return super().read(nsamples)

    with ObservationService(client_factory=FailingClient.fake) as service:
        service.configure(settings).result(2)
        fail.set()
        service.start().result(2)
        assert failed.wait(2)
        # FIFO acknowledgement ensures the worker has finished error cleanup.
        assert service.stop().result(2).state is ClientState.DISCONNECTED
        events = list(service.events.queue)
        assert any(e.kind == "error" and "no IQ arrived" in e.message for e in events)
        service.configure(settings).result(2)
        service.start().result(2)
        assert service.spectra.get(timeout=3).attrs["session"] == 2


def test_start_failure_after_hardware_activation_releases_client(settings):
    class StartFailureClient(RFClient):
        fail = True

        def start(self):
            status = super().start()
            if self.fail:
                self.fail = False
                raise RuntimeError("start acknowledgement lost")
            return status

    with ObservationService(client_factory=StartFailureClient.fake) as service:
        service.configure(settings).result(2)
        with pytest.raises(RuntimeError, match="acknowledgement lost"):
            service.start().result(2)
        assert service.stop().result(2).state is ClientState.DISCONNECTED
        service.configure(settings).result(2)
        service.start().result(2)
        service.spectra.get(timeout=3)


@pytest.mark.parametrize("lost", [False, True])
def test_gaps_reset_integration_without_splicing_samples(settings, lost):
    class GapClient(RFClient):
        calls = 0

        def read(self, nsamples):
            block = super().read(nsamples)
            self.calls += 1
            return replace(
                block,
                sample_index=block.sample_index + (64 if self.calls >= 2 else 0),
                lost_packets=int(lost and self.calls == 2),
            )

    with ObservationService(client_factory=GapClient.fake) as service:
        service.configure(settings).result(2)
        service.start().result(2)
        snapshot = service.spectra.get(timeout=3)
        service.stop().result(2)
        request = int(settings.sample_rate * 0.05)
        assert snapshot.sample.values[0] == request * (2 if lost else 1) + 64
        assert snapshot.attrs["lost_packets"] == int(lost)
        assert snapshot.attrs["discarded_samples"] >= request
        assert any(e.kind == "gap" for e in list(service.events.queue))


@pytest.mark.parametrize(
    "change",
    [
        {"center_frequency": float("nan")},
        {"sample_rate": float("inf")},
        {"gain": -1},
        {"fft_size": 1},
        {"fft_size": 4.5},
        {"integration": 0},
        {"window": "invalid"},
    ],
)
def test_settings_validate_before_hardware(change):
    with pytest.raises(ValueError, match=r"must|unknown window"):
        ObservationSettings(**change)


@pytest.mark.parametrize("change", [{"history_rows": 0}, {"queue_size": 0}, {"publish_hz": 11}])
def test_service_rejects_unbounded_or_invalid_configuration(change):
    with pytest.raises(ValueError, match=r"positive|between"):
        ObservationService(**change)


def test_remote_service_uses_applied_settings_and_stops(fake_server):
    def factory():
        return RFClient(
            "127.0.0.1",
            control_port=fake_server.control_port,
            data_port=fake_server.data_port,
            timeout=0.5,
            stream_timeout=0.1,
        )

    with ObservationService(client_factory=factory) as service:
        settings = ObservationSettings(
            sample_rate=240_000.5, center_frequency=1_419_905_751.5, integration=0.1
        )
        applied = service.configure(settings).result(2)
        service.start().result(2)
        snapshot = service.spectra.get(timeout=3)
        assert snapshot.attrs["sample_rate"] == applied.sample_rate == 240_000
        assert snapshot.attrs["center_frequency"] == applied.center_frequency == 1_419_905_751
        assert snapshot.attrs["source"] == "udp"
        started = time.monotonic()
        assert service.stop().result(2).state is ClientState.CONFIGURED
        assert time.monotonic() - started < 1
        assert fake_server.streaming is False


def test_remote_timeout_does_not_leave_worker_or_daemon_streaming(fake_server):
    def factory():
        # Send to the server's reserved port but listen on a different ephemeral
        # socket: control remains available, while this receiver gets no IQ.
        return RFClient(
            "127.0.0.1",
            control_port=fake_server.control_port,
            data_port=0,
            timeout=0.5,
            stream_timeout=0.1,
        )

    with ObservationService(client_factory=factory) as service:
        service.configure(ObservationSettings(sample_rate=240_000)).result(2)
        service.start().result(2)
        deadline = time.monotonic() + 2
        while True:
            event = service.events.get(timeout=max(0.01, deadline - time.monotonic()))
            if event.kind == "error":
                break
            assert time.monotonic() < deadline
        assert "acquisition" in event.message
        assert event.status.state is ClientState.DISCONNECTED
        assert fake_server.streaming is False
        assert service.stop().result(2).streaming is False


def test_nonzero_sample_origin_uses_relative_time(settings):
    class OffsetClient(RFClient):
        def read(self, nsamples):
            block = super().read(nsamples)
            return replace(block, sample_index=block.sample_index + 1_000_000)

    with ObservationService(client_factory=OffsetClient.fake) as service:
        service.configure(settings).result(2)
        service.start().result(2)
        snapshot = service.spectra.get(timeout=3)
        assert snapshot.sample.values[0] == 1_000_000
        assert snapshot.time.values[0] == 0


def test_publication_is_throttled_independently_of_integration(settings):
    settings = replace(settings, integration=0.01)
    with ObservationService(publish_hz=1) as service:
        service.configure(settings).result(2)
        service.start().result(2)
        service.spectra.get(timeout=3)
        started = time.monotonic()
        with pytest.raises(queue.Empty):
            service.spectra.get(timeout=0.25)
        service.spectra.get(timeout=2)
        assert time.monotonic() - started >= 0.8


# -- read sizing ------------------------------------------------------------


def test_request_samples_keeps_one_datagram_for_the_daemon():
    """O daemon já devolve um datagrama por pedido; pedir mais só soma latência."""
    from rfstream.service import request_samples

    assert request_samples("udp", 2.4e6) == 1


def test_request_samples_asks_for_a_block_from_backends_that_honour_it():
    """Pedir 1 amostra num USRP nunca fecha uma integração."""
    from rfstream.service import MAX_BLOCK_SAMPLES, request_samples

    assert request_samples("uhd", 2.4e6) == MAX_BLOCK_SAMPLES
    assert request_samples("fake", 100e3) == 5000  # 50 ms
    assert request_samples("file", 0) == 1  # nunca zero nem negativo
