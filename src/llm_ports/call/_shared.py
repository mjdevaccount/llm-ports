"""`SharedLimiter`: one slot count for every process that shares a `SlotStore`.

A model server with three slots serves whoever asks first. With many processes in front of it, each
counting only its own calls, the count that matters is kept nowhere: the server (or a gateway)
sheds the overflow, every shed caller retries on its own clock, and which one gets the next free
slot is chance. A background fill then starves a person waiting on a reply.

`SharedLimiter` keeps the count in a store all the processes can reach. A call joins the group's
queue with its priority class, polls until it is at the head with a slot free, holds the slot
under a lease it keeps refreshing, and releases it on the way out.

Invariants:
    - The store's clock is the only clock leases are read on; this module never compares its own
      time with the store's.
    - A slot is released when the block exits, by return, exception or cancellation. A process
      that dies holds its slot for at most `lease_s`.
    - A store that raises, or does not answer within `store_timeout_s`, never blocks a call: the
      call goes ahead without a shared slot, and the event `slot_store_failed` says so (the server
      or gateway in front of the model is then the only cap, as it was before). Its place in the
      queue is dropped, so the calls behind it are not held up by an entry nobody refreshes.
    - A caller's cancellation is never swallowed here.
    - No vendor import: the store is a port.

Rationale: ADR-0088.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import Priority, SlotStore, SlotWaitExceeded, priority_rank


def group_slots(slots: Mapping[str, tuple[str | None, int | None]]) -> dict[str, int]:
    """Per-model facts, model key to `(group, slots)`, as limiter groups and their counts.

    A model's group is its `group`, else its key; a group's count is the smallest any of its models
    states. A model that states no slots adds nothing, so its group is unlimited unless another names it.
    """
    out: dict[str, int] = {}
    for key, (group, n) in slots.items():
        if n is not None:
            g = group or key
            out[g] = min(out.get(g, n), n)
    return out


class SharedLimiter:
    """The cross-process `Limiter`: at most `slots[group]` calls at once per group, across a `SlotStore`.

    Args:
        store: Where the slots are counted.
        slots: Group to its slot count. Every process sharing the store states the same counts.
        default: Slots for a group not in `slots`; None leaves such a group unlimited.
        max_wait_s: The longest a call waits for a slot; past it, `SlotWaitExceeded`. None waits
            as long as the caller's deadline allows.
        lease_s: How long an entry lives in the store without a refresh. A held slot is refreshed
            every third of it.
        poll_s: The first wait between two looks at the queue; it doubles up to `poll_max_s`.
        poll_max_s: The longest wait between two looks.
        store_timeout_s: The longest one store call may take before it counts as failed; capped at
            a third of the lease.
        on_event: Where `slot_store_failed` and `slot_lost` go; None logs them.

    Raises:
        ValueError: A slot count below 1, or a lease, poll interval or store timeout that is not
            positive, or a poll interval not shorter than a third of the lease.

    Rationale: ADR-0088.
    """

    def __init__(
        self,
        store: SlotStore,
        slots: Mapping[str, int],
        *,
        default: int | None = None,
        max_wait_s: float | None = None,
        lease_s: float = 30.0,
        poll_s: float = 0.25,
        poll_max_s: float = 2.0,
        store_timeout_s: float = 5.0,
        on_event: EventHook | None = None,
    ) -> None:
        if any(n < 1 for n in slots.values()) or (default is not None and default < 1):
            raise ValueError("SharedLimiter: a slot count must be >= 1")
        if lease_s <= 0 or poll_s <= 0 or poll_max_s < poll_s or store_timeout_s <= 0:
            raise ValueError("SharedLimiter: need lease_s > 0, 0 < poll_s <= poll_max_s and store_timeout_s > 0")
        if poll_max_s >= lease_s / 3:
            raise ValueError("SharedLimiter: poll_max_s must be under a third of lease_s, or a waiter lapses")
        self._store = store
        self._slots = dict(slots)
        self._default = default
        self._max_wait_s = max_wait_s
        self._lease_s = lease_s
        self._poll_s = poll_s
        self._poll_max_s = poll_max_s
        self._store_s = min(store_timeout_s, lease_s / 3)
        self._dropping: set[asyncio.Task[None]] = set()
        self._emit = guarded_events(on_event, "llm_ports.call")
        self._failed = 0
        self._lost = 0

    def size(self, group: str) -> int | None:
        """The slot count of `group`; None when it is unlimited."""
        return self._slots.get(group, self._default)

    def stats(self) -> dict[str, int]:
        """Counts since construction: calls that ran without a shared slot, and leases that lapsed."""
        return {"slot_store_failed": self._failed, "slot_lost": self._lost}

    @asynccontextmanager
    async def slot(self, group: str, priority: Priority = "standard") -> AsyncIterator[float]:
        """Hold one slot of `group` across every process on the store; yields the seconds waited.

        Raises:
            SlotWaitExceeded: No slot came free within `max_wait_s`.
            ValueError: `priority` is not a known class.
        """
        rank = priority_rank(priority)
        size = self.size(group)
        if size is None:
            yield 0.0
            return
        loop = asyncio.get_running_loop()
        holder = uuid.uuid4().hex
        started = loop.time()
        entered = True  # False once the store failed and the entry was already dropped
        try:
            try:
                async with asyncio.timeout(self._max_wait_s):
                    entered = await self._wait(group, holder, size, rank)
            except TimeoutError:
                raise SlotWaitExceeded(group, loop.time() - started) from None
            beat = asyncio.create_task(self._beat(group, holder)) if entered else None
            try:
                yield loop.time() - started
            finally:
                if beat is not None:
                    beat.cancel()
                    await asyncio.wait([beat])  # not `await beat`: that would eat the caller's own cancel
        finally:
            if entered:
                await asyncio.shield(self._release(group, holder))

    async def _wait(self, group: str, holder: str, size: int, rank: int) -> bool:
        """Poll until the slot is held; False when the store failed and the call goes on without one."""
        pause = self._poll_s
        while True:
            try:
                async with asyncio.timeout(self._store_s):
                    if await self._store.claim(group, holder, size=size, rank=rank, lease_s=self._lease_s):
                        return True
            except Exception as exc:
                self._failed += 1
                self._event("slot_store_failed", group, exc)
                drop = asyncio.create_task(self._release(group, holder))  # not awaited: the call goes on now
                self._dropping.add(drop)
                drop.add_done_callback(self._dropping.discard)
                return False
            await asyncio.sleep(pause)
            pause = min(pause * 2, self._poll_max_s)

    async def _beat(self, group: str, holder: str) -> None:
        while True:
            await asyncio.sleep(self._lease_s / 3)
            try:
                async with asyncio.timeout(self._store_s):
                    kept = await self._store.renew(group, holder, lease_s=self._lease_s)
                if not kept:
                    self._lost += 1
                    self._event("slot_lost", group, None)
                    return
            except Exception as exc:
                self._event("slot_store_failed", group, exc)

    async def _release(self, group: str, holder: str) -> None:
        try:
            async with asyncio.timeout(self._store_s):
                await self._store.release(group, holder)
        except Exception as exc:
            self._event("slot_store_failed", group, exc)

    def _event(self, name: str, group: str, exc: BaseException | None) -> None:
        fields: dict[str, Any] = {"group": group}
        if exc is not None:
            fields["error"] = type(exc).__name__
        self._emit(logging.WARNING, name, fields)


__all__ = ["SharedLimiter", "group_slots"]
