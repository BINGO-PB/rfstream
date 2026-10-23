"""Session policy: how a failed attempt is retried and what a partial means.

Pure decisions, no filesystem: a policy that says how many attempts to make and
how long to wait, the ``retry`` runner that applies it, and the verdict returned
by :func:`rfstream.recovery.inspect_session`.  The journal that records a session
in progress is infrastructure and lives in :mod:`rfstream.recovery`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

SESSION_STATES: Final[tuple[str, ...]] = ("running", "completed", "failed", "abandoned")
"""States a session can be in."""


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
