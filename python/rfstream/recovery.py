"""Crash recovery: a session journal, a restart policy and a resume verdict.

An acquisition that dies — the dongle drops off the bus, the Pi browns out, the
notebook is closed — leaves a partial ``*.cu8`` plus a sidecar that may lag
behind it.  Two independent things are needed to survive that:

**A journal** (:class:`SessionJournal`) written *before* the recording starts and
updated as it progresses, recording what was being attempted, where the data is
going and how many attempts have failed.  It is written atomically (temp file
plus ``os.replace``), so a ``kill -9`` never leaves half a JSON document.

**A policy** (:class:`RestartPolicy`) that says how many times to retry and how
long to wait.  :func:`retry` applies it to a callable, logs each attempt and
re-raises the last error when the attempts are exhausted — it never retries
forever and never swallows the exception.

:func:`inspect_session` then decides what to do with what is on disk:

``"complete"``
    the payload and sidecar agree and the recording was closed;
``"resume"``
    the payload holds samples but the recording never finished — reopen it with
    ``Recorder(..., resume=True)``;
``"restart"``
    nothing usable is on disk;
``"conflict"``
    the sidecar disagrees with the payload by more than a block (a truncated or
    replaced file): do not touch it automatically, ask the operator.

Example:
    >>> journal = SessionJournal.create("hi_scan", Path("observations"))
    >>> journal.update(samples=1024)
    >>> journal.fail("usb transfer failed")
    >>> journal.state
    'failed'
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from .core import CU8_SAMPLE_BYTES
from .logs import get_logger
from .observation import ObservationMetadata, data_path_for, utc_now

logger = get_logger(__name__)

JOURNAL_SCHEMA: Final[str] = "rfstream.session"
"""Identifier stored in every session journal."""

JOURNAL_SCHEMA_VERSION: Final[int] = 1
"""Version of the journal schema."""

JOURNAL_SUFFIX: Final[str] = ".session.json"
"""File suffix of a journal."""

SESSION_STATES: Final[tuple[str, ...]] = ("running", "completed", "failed", "abandoned")
"""States a session can be in."""

T = TypeVar("T")


class RecoveryError(RuntimeError):
    """Raised when a session cannot be inspected or resumed safely."""


class SessionJournal:
    """Atomic, append-only-ish record of one acquisition attempt.

    Every mutation rewrites the file: the file is small (a few hundred bytes) and
    a torn write is worse than the cost.

    Attributes:
        path: Location of the journal file.
        session_id: Name the session was created under.
        state: One of :data:`SESSION_STATES`.
    """

    def __init__(self, path: str | Path, payload: Mapping[str, Any]) -> None:
        """Wrap an existing journal file.

        Args:
            path: Journal location.
            payload: Parsed journal contents.

        Raises:
            ValueError: If the payload is not a supported journal.
        """
        if payload.get("schema") != JOURNAL_SCHEMA:
            raise ValueError(f"not an rfstream session journal: {payload.get('schema')!r}")
        self.path = Path(path)
        self._data: dict[str, Any] = dict(payload)

    @classmethod
    def create(
        cls,
        session_id: str,
        directory: str | Path,
        *,
        target: str | None = None,
        output: str | Path | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> SessionJournal:
        """Write a fresh journal and return it.

        Args:
            session_id: Name of the session; also the file stem.
            directory: Directory receiving the journal (created if missing).
            target: Source URI being acquired from, for the record.
            output: Destination of the acquisition.
            extra: Free-form annotations copied verbatim.

        Returns:
            The new journal, already on disk in the ``running`` state.
        """
        folder = Path(directory).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{session_id}{JOURNAL_SUFFIX}"
        journal = cls(
            path,
            {
                "schema": JOURNAL_SCHEMA,
                "schema_version": JOURNAL_SCHEMA_VERSION,
                "session_id": session_id,
                "state": "running",
                "attempts": 1,
                "started": utc_now().isoformat(),
                "updated": utc_now().isoformat(),
                "target": target,
                "output": None if output is None else str(output),
                "samples": 0,
                "last_error": None,
                "extra": dict(extra or {}),
            },
        )
        journal._flush()
        logger.info(
            "session started",
            extra={"session_id": session_id, "journal": str(path), "target": target},
        )
        return journal

    @classmethod
    def load(cls, path: str | Path) -> SessionJournal:
        """Read a journal from disk.

        Args:
            path: Journal location.

        Returns:
            The journal.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a session journal.
        """
        location = Path(path)
        with location.open("r", encoding="utf-8") as handle:
            return cls(location, json.load(handle))

    @property
    def state(self) -> str:
        """Current state of the session."""
        return str(self._data["state"])

    @property
    def attempts(self) -> int:
        """Number of attempts made so far."""
        return int(self._data.get("attempts", 0))

    @property
    def samples(self) -> int:
        """Samples recorded when the journal was last written."""
        return int(self._data.get("samples", 0))

    @property
    def output(self) -> Path | None:
        """Destination of the acquisition, when recorded."""
        value = self._data.get("output")
        return None if value is None else Path(value)

    @property
    def last_error(self) -> str | None:
        """Error message of the last failure, if any."""
        value = self._data.get("last_error")
        return None if value is None else str(value)

    def as_dict(self) -> dict[str, Any]:
        """Return a copy of the journal contents."""
        return json.loads(json.dumps(self._data))

    def update(self, **fields: Any) -> SessionJournal:
        """Merge ``fields`` into the journal and rewrite it.

        Args:
            **fields: Values to merge; ``updated`` is set automatically.

        Returns:
            The journal itself, for chaining.
        """
        self._data.update(fields)
        return self._touch()

    def advance(self, samples: int) -> SessionJournal:
        """Record progress: absolute sample count.

        Args:
            samples: Total samples written so far by this session.

        Returns:
            The journal itself.
        """
        self._data["samples"] = int(samples)
        return self._touch()

    def retry(self, *, error: BaseException | str | None = None) -> SessionJournal:
        """Start a new attempt, keeping the previous error for the record.

        Args:
            error: Error that forced the retry.

        Returns:
            The journal itself.
        """
        self._data["attempts"] = self.attempts + 1
        self._data["state"] = "running"
        self._data["last_error"] = None if error is None else str(error)
        return self._touch()

    def finish(self, *, samples: int | None = None) -> SessionJournal:
        """Mark the session completed.

        Args:
            samples: Final sample count, when known.

        Returns:
            The journal itself.
        """
        if samples is not None:
            self._data["samples"] = int(samples)
        self._data["state"] = "completed"
        self._data["last_error"] = None
        journal = self._touch()
        logger.info(
            "session completed",
            extra={"session_id": self._data["session_id"], "samples": self.samples},
        )
        return journal

    def fail(self, error: BaseException | str) -> SessionJournal:
        """Mark the session failed, keeping the error message.

        Args:
            error: What went wrong.

        Returns:
            The journal itself.
        """
        self._data["state"] = "failed"
        self._data["last_error"] = str(error)
        journal = self._touch()
        logger.error(
            "session failed",
            extra={"session_id": self._data["session_id"], "reason": str(error)},
        )
        return journal

    def _touch(self) -> SessionJournal:
        """Update the timestamp and rewrite the file."""
        self._data["updated"] = utc_now().isoformat()
        self._flush()
        return self

    def _flush(self) -> None:
        """Write the journal atomically."""
        text = json.dumps(self._data, indent=2, sort_keys=False)
        temporary = self.path.parent / (self.path.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, self.path)


@dataclass(frozen=True, slots=True)
class RestartPolicy:
    """How many times to retry, and how long to wait in between.

    Attributes:
        attempts: Total number of attempts, including the first one.
        delay: Seconds to wait before the second attempt.
        backoff: Multiplier applied to ``delay`` after each failure.
        max_delay: Ceiling for the wait, in seconds.

    Raises:
        ValueError: If ``attempts`` is below one or a delay is negative.
    """

    attempts: int = 3
    delay: float = 1.0
    backoff: float = 2.0
    max_delay: float = 60.0

    def __post_init__(self) -> None:
        """Validate the policy."""
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts}")
        if self.delay < 0 or self.backoff <= 0 or self.max_delay < 0:
            raise ValueError("delay/max_delay must be non-negative and backoff positive")

    def delays(self) -> Iterator[float]:
        """Yield the wait before each retry.

        Yields:
            ``attempts - 1`` delays, growing by ``backoff`` up to ``max_delay``.
        """
        pause = self.delay
        for _ in range(self.attempts - 1):
            yield min(pause, self.max_delay)
            pause *= self.backoff

    def should_retry(self, attempt: int) -> bool:
        """Return whether attempt number ``attempt`` (1-based) may be retried.

        Args:
            attempt: Attempt that just failed, 1-based.

        Returns:
            ``True`` while ``attempt < attempts``.
        """
        return attempt < self.attempts


def retry(
    operation: Callable[[], T],
    policy: RestartPolicy | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException], None] | None = None,
    description: str = "operation",
) -> T:
    """Call ``operation`` under ``policy``, re-raising the last error.

    Args:
        operation: Callable to run; called again after each failure.
        policy: Retry policy; a single attempt by default.
        sleep: Wait function, injectable so tests do not actually sleep.
        on_retry: Called with ``(attempt, error)`` before each retry.
        description: What is being retried, used in the log messages.

    Returns:
        Whatever ``operation`` returned on the successful attempt.

    Raises:
        Exception: The last error, when every attempt failed.
    """
    plan = policy or RestartPolicy(attempts=1)
    waits = iter(plan.delays())
    attempt = 1
    while True:
        try:
            return operation()
        except Exception as error:
            if not plan.should_retry(attempt):
                logger.error(
                    "%s failed after %d attempt(s)",
                    description,
                    attempt,
                    extra={"attempts": attempt, "error": str(error)},
                )
                raise
            wait = next(waits, 0.0)
            logger.warning(
                "%s failed, retrying in %.1fs",
                description,
                wait,
                extra={"attempt": attempt, "error": str(error)},
            )
            if on_retry is not None:
                on_retry(attempt, error)
            if wait:
                sleep(wait)
            attempt += 1


@dataclass(frozen=True, slots=True)
class SessionInspection:
    """What is on disk for a session, and what to do about it.

    Attributes:
        action: ``"complete"``, ``"resume"``, ``"restart"`` or ``"conflict"``.
        output: Destination of the acquisition.
        samples_on_disk: Complete samples present in the payload.
        samples_in_sidecar: What the sidecar claims.
        reason: Human readable explanation.
    """

    action: str
    output: Path
    samples_on_disk: int
    samples_in_sidecar: int
    reason: str

    @property
    def resumable(self) -> bool:
        """Whether the recording can be continued from disk."""
        return self.action == "resume"


def inspect_session(
    output: str | Path, *, journal: SessionJournal | None = None
) -> SessionInspection:
    """Decide whether a session is complete, resumable or unusable.

    The payload is authoritative: bytes present divided by the sample size.  A
    sidecar that disagrees by more than one sample is tolerated (the sidecar is
    flushed periodically); a *large* disagreement means the two files do not
    belong together and the decision is left to the operator.

    Args:
        output: Payload or sidecar path of the acquisition.
        journal: Journal of the session, when available; used only for logging
            and to spot a session the operator abandoned.

    Returns:
        The verdict.

    Raises:
        RecoveryError: If the sidecar exists but cannot be parsed.
    """
    payload = data_path_for(output)
    sidecar = payload.with_suffix(".json")
    samples_on_disk = 0
    if payload.is_file():
        samples_on_disk = payload.stat().st_size // CU8_SAMPLE_BYTES
    if not sidecar.is_file():
        action = "restart" if samples_on_disk == 0 else "conflict"
        return SessionInspection(
            action=action,
            output=payload,
            samples_on_disk=samples_on_disk,
            samples_in_sidecar=0,
            reason="no sidecar to describe the payload",
        )
    try:
        metadata: ObservationMetadata = ObservationMetadata.from_path(payload)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise RecoveryError(f"cannot read the sidecar of {payload}: {error}") from error

    recorded = metadata.sample_count
    # The sidecar is rewritten every `flush_interval_samples`, so after a crash it
    # normally *lags* the payload: that is expected and resumable.  A sidecar that
    # claims more samples than the file holds is the opposite -- a truncated or
    # replaced payload -- and then guessing would destroy data.
    if recorded > samples_on_disk + 1:
        return SessionInspection(
            action="conflict",
            output=payload,
            samples_on_disk=samples_on_disk,
            samples_in_sidecar=recorded,
            reason=(
                f"the sidecar claims {recorded} samples but the payload holds "
                f"{samples_on_disk}; refusing to guess"
            ),
        )
    state = None if journal is None else journal.state
    if state == "abandoned":
        return SessionInspection(
            action="conflict",
            output=payload,
            samples_on_disk=samples_on_disk,
            samples_in_sidecar=recorded,
            reason="the session was marked abandoned",
        )
    if state in ("running", "failed"):
        # The sidecar can look closed -- the recorder is finalised when the loop
        # stops -- but the session never reached its target, so this is a partial.
        return SessionInspection(
            action="resume",
            output=payload,
            samples_on_disk=samples_on_disk,
            samples_in_sidecar=recorded,
            reason=f"session {state} with {samples_on_disk} samples on disk",
        )
    if metadata.stop is not None:
        return SessionInspection(
            action="complete",
            output=payload,
            samples_on_disk=samples_on_disk,
            samples_in_sidecar=recorded,
            reason="the recording was closed cleanly",
        )
    return SessionInspection(
        action="resume",
        output=payload,
        samples_on_disk=samples_on_disk,
        samples_in_sidecar=recorded,
        reason=f"interrupted with {samples_on_disk} samples already on disk",
    )


def find_sessions(directory: str | Path) -> list[Path]:
    """Return the journals under ``directory``, most recent first.

    Args:
        directory: Directory to scan; a missing directory yields an empty list.

    Returns:
        Paths to ``*.session.json`` files.
    """
    folder = Path(directory).expanduser()
    if not folder.is_dir():
        return []
    found = list(folder.glob(f"*{JOURNAL_SUFFIX}"))
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)
