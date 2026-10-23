"""Tests for :mod:`rfstream.recovery`: journal, policy, retry and verdicts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rfstream.core import CU8_SAMPLE_BYTES, StreamBlock
from rfstream.observation import ObservationMetadata, Recorder, utc_now
from rfstream.recovery import (
    JOURNAL_SUFFIX,
    RecoveryError,
    RestartPolicy,
    SessionJournal,
    find_sessions,
    inspect_session,
    retry,
)


def block(offset: int, samples: int) -> StreamBlock:
    """Return a synthetic CU8 block of ``samples`` complex samples."""
    return StreamBlock(
        samples=np.zeros((samples, 2), dtype=np.uint8),
        sample_index=offset,
        sample_rate=240_000.0,
        center_frequency=1.42e9,
        metadata={"source": "fake"},
    )


def write_recording(path: Path, *, samples: int, closed: bool = True) -> Path:
    """Write a payload of ``samples`` samples plus its sidecar."""
    payload = path.with_suffix(".cu8")
    payload.write_bytes(b"\x00" * (samples * CU8_SAMPLE_BYTES))
    metadata = ObservationMetadata(
        source="fake",
        sample_rate=240_000.0,
        center_frequency=1.42e9,
        start=utc_now(),
        stop=utc_now() if closed else None,
        sample_count=samples,
        data_file=payload.name,
        data_bytes=payload.stat().st_size,
    )
    path.with_suffix(".json").write_text(json.dumps(metadata.as_dict()), encoding="utf-8")
    return payload


def test_create_writes_a_running_journal(tmp_path: Path) -> None:
    journal = SessionJournal.create(
        "hi_scan", tmp_path, target="fake://", output=tmp_path / "x.cu8"
    )

    on_disk = json.loads((tmp_path / f"hi_scan{JOURNAL_SUFFIX}").read_text(encoding="utf-8"))
    assert on_disk["schema"] == "rfstream.session"
    assert journal.state == "running"
    assert journal.attempts == 1
    assert journal.output == tmp_path / "x.cu8"


def test_update_advance_and_fail_are_persisted(tmp_path: Path) -> None:
    journal = SessionJournal.create("scan", tmp_path)
    journal.advance(1024).update(note="warming up")
    journal.fail("usb transfer failed")

    reloaded = SessionJournal.load(journal.path)
    assert reloaded.samples == 1024
    assert reloaded.state == "failed"
    assert reloaded.last_error == "usb transfer failed"
    assert reloaded.as_dict()["note"] == "warming up"


def test_retry_increments_the_attempt_and_clears_the_error(tmp_path: Path) -> None:
    journal = SessionJournal.create("scan", tmp_path).fail("boom")
    journal.retry(error="boom")

    assert journal.attempts == 2
    assert journal.state == "running"
    assert journal.last_error == "boom"  # kept for the record


def test_finish_marks_the_session_complete(tmp_path: Path) -> None:
    journal = SessionJournal.create("scan", tmp_path).advance(10).finish(samples=99)
    assert journal.state == "completed"
    assert journal.samples == 99
    assert SessionJournal.load(journal.path).state == "completed"


def test_the_journal_write_is_atomic(tmp_path: Path) -> None:
    journal = SessionJournal.create("scan", tmp_path)
    journal.advance(5)
    assert not list(tmp_path.glob("*.tmp")), "the temporary file must be renamed away"


def test_a_foreign_json_is_not_a_journal(tmp_path: Path) -> None:
    path = tmp_path / "x.session.json"
    path.write_text('{"schema": "something-else"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an rfstream session journal"):
        SessionJournal.load(path)


def test_find_sessions_returns_the_newest_first(tmp_path: Path) -> None:
    first = SessionJournal.create("a", tmp_path)
    second = SessionJournal.create("b", tmp_path)
    second.update(note="newer")

    found = find_sessions(tmp_path)
    assert {path.name for path in found} == {first.path.name, second.path.name}
    assert find_sessions(tmp_path / "missing") == []


def test_the_policy_grows_by_backoff_up_to_the_ceiling() -> None:
    policy = RestartPolicy(attempts=5, delay=1.0, backoff=3.0, max_delay=10.0)
    assert list(policy.delays()) == [1.0, 3.0, 9.0, 10.0]


def test_the_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        RestartPolicy(attempts=0)
    with pytest.raises(ValueError, match="non-negative"):
        RestartPolicy(delay=-1)


def test_retry_returns_the_first_success_without_sleeping() -> None:
    slept: list[float] = []
    calls = iter([RuntimeError("a"), RuntimeError("b"), 42])

    def flaky() -> int:
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    assert retry(flaky, RestartPolicy(attempts=3, delay=0.5), sleep=slept.append) == 42
    assert slept == [0.5, 1.0]


def test_retry_re_raises_the_last_error_when_attempts_run_out() -> None:
    attempts: list[int] = []

    def always_fails() -> None:
        attempts.append(1)
        raise RuntimeError("still broken")

    with pytest.raises(RuntimeError, match="still broken"):
        retry(always_fails, RestartPolicy(attempts=2, delay=0), sleep=lambda _: None)
    assert len(attempts) == 2


def test_retry_calls_on_retry_before_each_attempt() -> None:
    seen: list[tuple[int, str]] = []

    def always_fails() -> None:
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        retry(
            always_fails,
            RestartPolicy(attempts=3, delay=0),
            sleep=lambda _: None,
            on_retry=lambda attempt, error: seen.append((attempt, str(error))),
        )
    assert seen == [(1, "nope"), (2, "nope")]


def test_a_closed_recording_is_complete(tmp_path: Path) -> None:
    payload = write_recording(tmp_path / "obs", samples=100)
    verdict = inspect_session(payload)

    assert verdict.action == "complete"
    assert verdict.samples_on_disk == 100
    assert not verdict.resumable


def test_an_interrupted_recording_is_resumable(tmp_path: Path) -> None:
    payload = write_recording(tmp_path / "obs", samples=100, closed=False)
    verdict = inspect_session(payload)

    assert verdict.action == "resume"
    assert verdict.resumable
    assert "100 samples" in verdict.reason


def test_a_missing_recording_means_restart(tmp_path: Path) -> None:
    verdict = inspect_session(tmp_path / "nothing")
    assert verdict.action == "restart"
    assert verdict.samples_on_disk == 0


def test_a_payload_without_sidecar_is_a_conflict(tmp_path: Path) -> None:
    payload = tmp_path / "orphan.cu8"
    payload.write_bytes(b"\x00" * (10 * CU8_SAMPLE_BYTES))
    assert inspect_session(payload).action == "conflict"


def test_a_sidecar_that_claims_more_than_exists_is_a_conflict(tmp_path: Path) -> None:
    """A sidecar ahead of the payload means the file was truncated or replaced."""
    payload = write_recording(tmp_path / "obs", samples=1_000, closed=False)
    payload.write_bytes(b"\x00" * (100 * CU8_SAMPLE_BYTES))  # sidecar still claims 1000

    verdict = inspect_session(payload)
    assert verdict.action == "conflict"
    assert "refusing to guess" in verdict.reason


def test_a_lagging_sidecar_is_still_resumable(tmp_path: Path) -> None:
    """The sidecar is flushed every 16 MiB, so it normally lags after a crash."""
    payload = write_recording(tmp_path / "obs", samples=100, closed=False)
    payload.write_bytes(b"\x00" * (5_000 * CU8_SAMPLE_BYTES))

    verdict = inspect_session(payload)
    assert verdict.action == "resume"
    assert verdict.samples_on_disk == 5_000


def test_an_abandoned_session_is_a_conflict(tmp_path: Path) -> None:
    payload = write_recording(tmp_path / "obs", samples=100, closed=False)
    journal = SessionJournal.create("obs", tmp_path).update(state="abandoned")
    assert inspect_session(payload, journal=journal).action == "conflict"


def test_a_corrupt_sidecar_is_reported(tmp_path: Path) -> None:
    payload = write_recording(tmp_path / "obs", samples=100)
    payload.with_suffix(".json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RecoveryError, match="cannot read the sidecar"):
        inspect_session(payload)


def test_a_resumed_recorder_continues_from_the_bytes_on_disk(tmp_path: Path) -> None:
    """The write path used by crash recovery: reopen, do not truncate."""
    path = tmp_path / "obs.cu8"
    crashed = Recorder(path, source="fake", sample_rate=240_000.0, center_frequency=1.42e9)
    crashed.write(block(0, 10))
    # Emulate `kill -9`: the payload is on disk, the sidecar was never finalised.
    crashed._handle.flush()
    crashed._handle.close()

    verdict = inspect_session(path)
    assert verdict.action == "resume"

    with Recorder(
        path, source="fake", sample_rate=240_000.0, center_frequency=1.42e9, resume=True
    ) as rec:
        assert rec.metadata.sample_count == 10
        rec.write(block(10, 5))
        finished = rec.close()

    assert finished.sample_count == 15
    assert path.stat().st_size == 15 * CU8_SAMPLE_BYTES
    assert inspect_session(path).action == "complete"


def test_resume_refuses_a_missing_recording(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cannot resume"):
        Recorder(
            tmp_path / "gone.cu8",
            source="fake",
            sample_rate=240_000.0,
            center_frequency=1.42e9,
            resume=True,
        )


def test_resume_and_overwrite_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        Recorder(
            tmp_path / "x.cu8",
            source="fake",
            sample_rate=240_000.0,
            center_frequency=1.42e9,
            resume=True,
            overwrite=True,
        )


def test_the_journal_follows_a_completed_acquisition(radio_client, tmp_path: Path) -> None:
    output = tmp_path / "obs.cu8"
    journal = SessionJournal.create("obs", tmp_path, output=output)

    observation = radio_client.observe(max_samples=4096, output=output, journal=journal)

    reloaded = SessionJournal.load(journal.path)
    assert reloaded.state == "completed"
    assert reloaded.samples == 4096
    assert observation.sample_count == 4096
    assert inspect_session(output).action == "complete"


def test_a_failed_acquisition_is_marked_and_resumable(
    radio_client, tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "obs.cu8"
    journal = SessionJournal.create("obs", tmp_path, output=output)
    backend_type = type(radio_client._backend)

    def broken_read(self, nsamples):
        raise OSError("usb transfer failed")

    monkeypatch.setattr(backend_type, "read", broken_read)

    with pytest.raises(OSError, match="usb transfer failed"):
        radio_client.observe(max_samples=4096, output=output, journal=journal)

    assert SessionJournal.load(journal.path).state == "failed"
    assert inspect_session(output, journal=journal).action == "resume"


def test_restart_continues_the_same_payload(radio_client, tmp_path: Path, monkeypatch) -> None:
    """One USB dropout must not throw away the samples already written."""
    output = tmp_path / "obs.cu8"
    journal = SessionJournal.create("obs", tmp_path, output=output)
    backend_type = type(radio_client._backend)
    original = backend_type.read
    failures = {"left": 1}

    def flaky_read(self, nsamples):
        if failures["left"]:
            failures["left"] -= 1
            raise OSError("usb transfer failed")
        return original(self, nsamples)

    monkeypatch.setattr(backend_type, "read", flaky_read)

    observation = radio_client.observe(
        max_samples=8192,
        output=output,
        block_samples=1024,
        journal=journal,
        restart=RestartPolicy(attempts=2, delay=0.0),
    )

    assert observation.sample_count == 8192
    assert output.stat().st_size == 8192 * CU8_SAMPLE_BYTES
    assert SessionJournal.load(journal.path).attempts == 2
    assert SessionJournal.load(journal.path).state == "completed"
