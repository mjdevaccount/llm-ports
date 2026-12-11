"""`MemorySlotStore`: the `SlotStore` contract in one process, for tests and as the reference.

A consumer's real store (a table, a key-value server) is checked against the same conformance
case this one passes (`conformance.check_slot_store`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class _Entry:
    rank: int
    since: int
    expires: float
    held: bool = False


class MemorySlotStore:
    """A `SlotStore` held in a dict. Not shared between processes.

    Args:
        clock: The store's clock, in seconds; `time.monotonic` by default. A test passes its own
            to make a lease lapse without waiting.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._groups: dict[str, dict[str, _Entry]] = {}
        self._seq = 0

    def _live(self, group: str) -> dict[str, _Entry]:
        now = self._clock()
        live = {h: e for h, e in self._groups.get(group, {}).items() if e.expires > now}
        self._groups[group] = live
        return live

    async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
        """Join or stay in the queue; take a slot when it is this holder's turn."""
        live = self._live(group)
        me = live.get(holder)
        if me is None:
            self._seq += 1
            me = live[holder] = _Entry(rank, self._seq, 0.0)
        me.expires = self._clock() + lease_s
        if not me.held:
            taken = sum(e.held for e in live.values())
            ahead = any(not e.held and (e.rank, e.since) < (me.rank, me.since) for e in live.values())
            me.held = taken < size and not ahead
        return me.held

    async def renew(self, group: str, holder: str, *, lease_s: float) -> bool:
        """Refresh a held slot's lease; False when it lapsed."""
        me = self._live(group).get(holder)
        if me is None or not me.held:
            return False
        me.expires = self._clock() + lease_s
        return True

    async def release(self, group: str, holder: str) -> None:
        """Drop the holder's entry."""
        self._groups.get(group, {}).pop(holder, None)

    async def load(self, group: str) -> tuple[int, int]:
        """Return `(held, waiting)`."""
        live = self._live(group).values()
        held = sum(e.held for e in live)
        return held, len(live) - held


__all__ = ["MemorySlotStore"]
