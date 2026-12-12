"""Brute-force protection for login.

Counts FAILED logins in a sliding time window at two levels:

* per (client IP, email): after `max_failures` failures that pair is blocked.
  Stops password guessing against one account. Keying on IP + email means an
  attacker can't lock a real user out from their own machine just by typing
  their email wrong elsewhere. A successful login clears this counter.
* per client IP (any email): after `ip_max_failures` failures the IP is
  blocked. Stops one client spraying a few passwords across many accounts.
  A successful login does NOT clear it, or one valid account would let an
  attacker reset the counter at will. Keep it generous: users behind one
  proxy/NAT share an IP.

A blocked caller is told how long to wait (the later of the two limits).

Memory stays bounded by the number of keys with failures inside the window:
expired keys are swept whenever the table doubles in size.

Limitation: counters live in process memory. With several server processes
(or after a restart) each has its own counters; a shared store such as Redis
would be needed for that setup.
"""

import threading
import time
from collections import deque

_ANY_EMAIL = ""  # key suffix for the per-IP counter
_MIN_SWEEP_AT = 1024


class LoginRateLimiter:
    def __init__(
        self,
        max_failures: int,
        window_seconds: int,
        clock=time.monotonic,
        ip_max_failures: int | None = None,
    ) -> None:
        self.max_failures = max_failures
        self.ip_max_failures = ip_max_failures if ip_max_failures is not None else max_failures * 10
        self.window_seconds = window_seconds
        self._clock = clock
        self._failures: dict[tuple[str, str], deque[float]] = {}
        self._sweep_at = _MIN_SWEEP_AT
        self._lock = threading.Lock()

    def _prune(self, key: tuple[str, str], now: float) -> deque[float]:
        attempts = self._failures.get(key)
        if attempts is None:
            return deque()
        while attempts and now - attempts[0] >= self.window_seconds:
            attempts.popleft()
        if not attempts:
            del self._failures[key]
        return attempts

    def _sweep(self, now: float) -> None:
        """Drop every expired key; amortized O(1) because it runs on doubling."""
        for key in list(self._failures):
            self._prune(key, now)
        self._sweep_at = max(_MIN_SWEEP_AT, 2 * len(self._failures))

    def _wait(self, key: tuple[str, str], limit: int, now: float) -> int:
        attempts = self._prune(key, now)
        if len(attempts) < limit:
            return 0
        # Blocked until enough old failures leave the window to drop below limit.
        oldest_relevant = attempts[len(attempts) - limit]
        return max(1, int(oldest_relevant + self.window_seconds - now) + 1)

    def retry_after(self, client: str, email: str) -> int:
        """Seconds until another attempt is allowed; 0 if allowed now."""
        with self._lock:
            now = self._clock()
            return max(
                self._wait((client, email), self.max_failures, now),
                self._wait((client, _ANY_EMAIL), self.ip_max_failures, now),
            )

    def record_failure(self, client: str, email: str) -> None:
        with self._lock:
            now = self._clock()
            for key in ((client, email), (client, _ANY_EMAIL)):
                self._failures.setdefault(key, deque()).append(now)
            if len(self._failures) > self._sweep_at:
                self._sweep(now)

    def reset(self, client: str, email: str) -> None:
        """Clear the per-account counter after a successful login (not the per-IP one)."""
        with self._lock:
            self._failures.pop((client, email), None)

    def __len__(self) -> int:
        return len(self._failures)
