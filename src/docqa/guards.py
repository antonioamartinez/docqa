"""Request guards for the HTTP API: an optional API key and an optional per-client rate limit.

Both are off unless configured (`DOCQA_API_KEY`, `DOCQA_RATE_LIMIT_PER_MINUTE`), so local runs
and tests behave as before. The rate limit is held in memory per process: with several workers
or replicas each one counts on its own, and behind a proxy the client address is the proxy's
unless uvicorn's `FORWARDED_ALLOW_IPS` names that proxy.
"""

from __future__ import annotations

import secrets
import time
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status
from fastapi.security import APIKeyHeader

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
WINDOW_S = 60.0


def check_api_key(expected: str | None, supplied: str | None) -> None:
    """Raise 401 unless no key is configured or the supplied one matches."""
    if expected is None:
        return
    if supplied is None or not secrets.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


class RateLimiter:
    """Allows `limit` requests per client in any rolling `window_s` seconds."""

    def __init__(
        self,
        limit: int,
        window_s: float = WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self.max_clients = max_clients
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def check(self, client: str) -> None:
        """Record one request from `client`, or raise 429 if it is over the limit."""
        now = self._clock()
        cutoff = now - self.window_s
        hits = self._hits.setdefault(client, deque())
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= self.limit:
            retry_after = max(1, int(hits[0] - cutoff) + 1)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )
        hits.append(now)
        if len(self._hits) > self.max_clients:
            self._forget_idle(cutoff)

    def _forget_idle(self, cutoff: float) -> None:
        for key in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
            del self._hits[key]


def client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"
