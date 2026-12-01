"""What a call is doing while it runs: an in-flight registry, and one conversation turn's timing.

A tracer records a call when it ends, so a call that is still running is invisible to it. Two
consumer-side measurements fill that gap:

- `InFlight`: every call currently running, with its labels and its age. A status page or a
  "live" light reads `snapshot()`; it works with every tracer switched off, because it is not a
  sink.
- `TurnClock`: the facts only the caller of a streamed turn can measure. `first_event_s` is the
  time from the call to the first event the caller delivered (time to first token, or to the
  first tool call); `cache_hit_share` is `usage_cache_read / usage_input` from the turn's result
  metadata. `meta(held)` merges both into the metadata a trace hook writes as the generation ends.

Invariants:
    - No I/O. `InFlight.track` removes its entry on every exit, an exception and a cancel included.
    - Unknown is never zero: `first_event_s` is None when no event preceded the end, and
      `cache_hit_share` is None when either count is unmeasured or the input is zero.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

#: Decimal places of `elapsed_s` in an `InFlight` snapshot.
ELAPSED_DIGITS = 1
#: Decimal places of `TurnClock.first_event_s` and of `cache_hit_share`.
_FIRST_EVENT_DIGITS = 3
_SHARE_DIGITS = 4


class InFlight:
    """A registry of the calls running right now.

    Args:
        clock: Monotonic seconds; injectable for tests.

    Invariants:
        - An entry exists exactly while its `track` block runs.
        - `snapshot` never reads a sink and never raises.
    """

    __slots__ = ("_clock", "_live", "_seq")

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._live: dict[int, tuple[dict[str, str], float]] = {}
        self._seq = itertools.count(1)

    @contextmanager
    def track(self, **labels: str) -> Iterator[int]:
        """Register one running call with `labels` (`category`, `model`, ...) for the block's duration.

        Yields:
            The entry's id, unique within this registry.
        """
        key = next(self._seq)
        self._live[key] = (dict(labels), self._clock())
        try:
            yield key
        finally:
            self._live.pop(key, None)

    def snapshot(self) -> list[dict[str, Any]]:
        """Return every running call: its labels plus `elapsed_s`, oldest first."""
        now = self._clock()
        return [
            {**labels, "elapsed_s": round(now - started, ELAPSED_DIGITS)} for labels, started in self._live.values()
        ]

    def __len__(self) -> int:
        """Return how many calls are running."""
        return len(self._live)


@dataclass
class TurnClock:
    """One streamed turn's caller-side timing, read by a trace hook as the generation ends.

    Attributes:
        started: The loop time the turn was called at, on the clock the caller passes to `seen`.
        first_event_s: Seconds from `started` to the first delivered event; None until one is seen.
    """

    started: float
    first_event_s: float | None = None

    def seen(self, now: float) -> None:
        """Mark an event delivered at loop time `now`; only the first one counts."""
        if self.first_event_s is None:
            self.first_event_s = round(now - self.started, _FIRST_EVENT_DIGITS)

    def meta(self, held: Mapping[str, Any] | None) -> dict[str, Any]:
        """Return `held` (the turn's result metadata) plus `first_event_s` and `cache_hit_share`. Pure.

        `cache_hit_share` is `held["usage_cache_read"] / held["usage_input"]`, None when either is
        not an int or the input is zero: a provider that reports no cache split is not 0% cached.
        """
        held = held or {}
        cache, total = held.get("usage_cache_read"), held.get("usage_input")
        share: float | None = None
        if isinstance(cache, int) and isinstance(total, int) and total > 0:
            share = round(cache / total, _SHARE_DIGITS)
        return {**held, "first_event_s": self.first_event_s, "cache_hit_share": share}


__all__ = ["ELAPSED_DIGITS", "InFlight", "TurnClock"]
