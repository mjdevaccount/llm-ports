"""A single-use, time-limited approval store: a tool's proposed write waits here for a person.

A tool that proposes a change it must not make on its own stages the change and hands back a
token; a person approves (the consumer pops the token and commits) or lets it lapse. The token
crosses requests, so an agent runtime's own pause-and-resume approval (one run, held open) does
not cover it.

    store = ApprovalStore(ttl_s=600)
    token = store.stage({"setting": "x", "to": 3})
    ...                                   # a later request, after a person said yes
    payload = store.pop(token)            # None: expired, evicted, already used, or never staged

Events (through `on_event`, else the stdlib logger `llm_ports.tools`): `approval_staged` with the
token prefix and the payload, at stage time, so a proposal that lapses is still reconstructable
from the log; `approval_missing` with the token prefix when a pop finds nothing. A prefix is
enough to match a log line to a proposal and not enough to approve one.

Invariants:
    - A token pops at most once.
    - An entry is served while `clock() < staged_at + ttl_s`.
    - At most `maxsize` entries are held; past it the oldest staged goes first.
    - State is in-process: a token is resolvable only by the process that staged it. A shared
      store is another implementation of the same `stage`/`pop`/`peek` surface.
    - No method raises.

Rationale: ADR-0046.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from llm_ports.observability import EventHook, guarded_events

#: Characters of a token an event carries.
TOKEN_PREFIX = 8


class ApprovalStore:
    """Stage a payload for a token; pop it once, or peek, until it expires.

    Attributes:
        ttl_s: Seconds an entry is served after it is staged.
        maxsize: The most entries held.
    """

    ttl_s: float
    maxsize: int

    def __init__(
        self,
        ttl_s: float = 600.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        maxsize: int = 256,
        on_event: EventHook | None = None,
    ) -> None:
        """Create an empty store.

        Args:
            ttl_s: Seconds an entry is served.
            clock: A monotonic clock in seconds (inject one in tests).
            maxsize: The most entries held.
            on_event: The event hook; the stdlib logger `llm_ports.tools` when None.

        Raises:
            ValueError: When `ttl_s` is not positive or `maxsize` is below 1.
        """
        if ttl_s <= 0 or maxsize < 1:
            raise ValueError("ttl_s must be positive and maxsize at least 1")
        self.ttl_s = ttl_s
        self.maxsize = maxsize
        self._clock = clock
        self._emit = guarded_events(on_event, "llm_ports.tools")
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def stage(self, payload: Mapping[str, Any]) -> str:
        """Hold a copy of `payload` and return its token. Never raises."""
        self._expire()
        token = secrets.token_hex(16)
        self._store[token] = (self._clock(), dict(payload))
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        self._emit(logging.INFO, "approval_staged", {"token_prefix": token[:TOKEN_PREFIX], "payload": dict(payload)})
        return token

    def pop(self, token: str) -> dict[str, Any] | None:
        """Return the payload and forget it; None when it is missing or expired. Never raises."""
        self._expire()
        entry = self._store.pop(token, None)
        if entry is None:
            self._emit(logging.INFO, "approval_missing", {"token_prefix": token[:TOKEN_PREFIX]})
            return None
        return entry[1]

    def peek(self, token: str) -> dict[str, Any] | None:
        """Return the payload without forgetting it; None when missing or expired. Never raises."""
        self._expire()
        entry = self._store.get(token)
        return None if entry is None else entry[1]

    def __len__(self) -> int:
        """Return the number of live entries."""
        self._expire()
        return len(self._store)

    def _expire(self) -> None:
        now = self._clock()
        while self._store:
            token, (staged_at, _) = next(iter(self._store.items()))
            if now < staged_at + self.ttl_s:
                return
            del self._store[token]


__all__ = ["TOKEN_PREFIX", "ApprovalStore"]
