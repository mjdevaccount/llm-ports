"""Cached control reads: a last-known value, and the per-category gate `call.generate` admits by.

A control plane (a global work switch, a per-category switchboard with call caps) lives in the
consumer's store. Reading it on every call is too slow and a failed read must not flip a working
pipeline off, so both reads are cached for `ttl_s` and a failed read serves the last known value.

`GateCache.admit` has the signature of `call.Hooks.admit`, so a switched-off category returns
`gated` before any trace opens. The consumer's boot reads the gates once:

    gates = GateCache(read_gates, window="daily")
    await gates.refresh()
    hooks = call.Hooks(admit=gates.admit, trace=call.tracer_trace(tracer))

Invariants:
    - `LastKnown.get` and `GateCache.refresh` never raise: a failed read keeps the last known value,
      is emitted as `market_read_failed` (WARNING), and still marks the value fresh, so the next
      read waits one TTL instead of retrying in a hot loop.
    - One read at a time: callers that find a value stale together share one read (`get`,
      `ensure`, `kick`, `latest`). The read runs as its own task, so a caller that is cancelled
      or times out does not cancel it for the others.
    - `GateCache.check` and `admit` never read the store: they judge the last cached gates. An
      unknown category is admitted.
    - A gate that was never read is not a gate. Until one read succeeds, a category is refused as
      `gate_unread` (the gate fails closed); a cache built `fail_open=True` admits instead. Either
      way, each judgement from nothing emits `market_gate_unread` (WARNING) with `serving`
      `closed` or `open`. A failed boot read keeps the gate closed until a later `refresh`
      succeeds, and nothing here reads on its own: the consumer calls `refresh` at boot and on a
      schedule.
    - A cap is enforced against the cached use count, so a burst can overshoot it by up to one TTL.

Rationale: ADR-0018, ADR-0080.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from llm_ports.call.roles import Role
from llm_ports.observability import EventHook, guarded_events

#: The reason prefix of a switched-off category (machine-readable: a managed skip, not an error).
CATEGORY_DISABLED = "category_disabled"
#: The reason prefix of a category over its call cap.
CATEGORY_CAPPED = "category_capped"
#: The reason prefix of a category judged before the gates were ever read.
GATE_UNREAD = "gate_unread"


class LastKnown[T]:
    """A value read through `read` at most once per `ttl_s`, serving the last known one on a failure.

    Args:
        read: The store read.
        initial: The value served until a read succeeds.
        name: Names the value in `market_read_failed`.
        ttl_s: Seconds a read (or a failed read) stays fresh.
        clock: Monotonic seconds; injectable for tests.
        on_event: Receives `market_read_failed`; without one, the stdlib logger `llm_ports.market`.
    """

    __slots__ = ("_clock", "_emit", "_flight", "_fresh_until", "_initial", "_known", "_read", "_value", "name", "ttl_s")

    def __init__(
        self,
        read: Callable[[], Awaitable[T]],
        initial: T,
        *,
        name: str = "value",
        ttl_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventHook | None = None,
    ) -> None:
        self.name: str = name
        self.ttl_s: float = ttl_s
        self._read = read
        self._initial = initial
        self._value = initial
        self._clock = clock
        self._emit = guarded_events(on_event, "llm_ports.market")
        self._fresh_until: float | None = None
        self._known = False
        self._flight: asyncio.Task[T] | None = None

    @property
    def known(self) -> bool:
        """Whether a read has ever succeeded (or a value was primed): False means `value` is `initial`."""
        return self._known

    @property
    def value(self) -> T:
        """The last known value, without a read."""
        return self._value

    @property
    def fresh(self) -> bool:
        """Whether the last read (or failed read) is younger than `ttl_s`."""
        return self._fresh_until is not None and self._clock() < self._fresh_until

    async def get(self) -> T:
        """The value: cached while fresh, else read; the last known one when the read fails. Never raises.

        Callers that find the value stale at the same time share ONE read.
        """
        if self.fresh:
            return self._value
        return await asyncio.shield(self._shared(asyncio.get_running_loop()))

    async def ensure(self) -> bool:
        """Wait for the first read instead of judging from nothing; True once a read has succeeded.

        Free once known. Callers before the first read share one read. False means that read
        failed: the value is still `initial`, and the next call after `ttl_s` reads again.
        """
        if not self._known:
            await self.get()
        return self._known

    def kick(self) -> bool:
        """Start one background read when the value is stale; True when one is running.

        For a caller that cannot wait: a sync check on a running loop. False without a running
        loop, and False while the value is fresh.
        """
        if self.fresh:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self._shared(loop)
        return True

    async def latest(self, *, cold_wait_s: float = 0.0) -> T:
        """The last known value at once, with one background read started when it is stale.

        A caller on a deadline (a metrics scrape) never waits on the store once a read has
        succeeded. Before that it waits up to `cold_wait_s` for the first read, then gets
        `initial`; the read keeps running.
        """
        if self.fresh:
            return self._value
        task = self._shared(asyncio.get_running_loop())
        if not self._known and cold_wait_s > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), cold_wait_s)
        return self._value

    def _shared(self, loop: asyncio.AbstractEventLoop) -> asyncio.Task[T]:
        """The read in flight on `loop`, started when there is none.

        A task left on another loop (an earlier `asyncio.run`) is never awaited: a new one starts.
        """
        task = self._flight
        if task is None or task.done() or task.get_loop() is not loop:
            task = self._flight = loop.create_task(self._load())
        return task

    async def _load(self) -> T:
        try:
            self._value = await self._read()
            self._known = True
        except Exception as exc:
            self._emit(
                logging.WARNING,
                "market_read_failed",
                {"value": self.name, "reason": f"{type(exc).__name__}: {exc}"[:200], "serving": "last_known"},
            )
        self._fresh_until = self._clock() + self.ttl_s
        return self._value

    def prime(self, value: T) -> None:
        """Set the value and mark it fresh (a warm start, a test)."""
        self._value = value
        self._known = True
        self._fresh_until = self._clock() + self.ttl_s

    def invalidate(self) -> None:
        """Mark the value stale; the next `get` reads."""
        self._fresh_until = None

    def forget(self) -> None:
        """Back to the state at construction: `initial`, never read (`known` False), stale."""
        self._value = self._initial
        self._known = False
        self._fresh_until = None
        self._flight = None


@dataclass(frozen=True)
class Gate:
    """One category's switch.

    Attributes:
        enabled: False switches the category off.
        call_cap: The most calls admitted per window; None for no cap.
        used: Calls already admitted this window, as of the read; None when unknown (the cap is
            then not enforced by the cached check).
        usd_cap: The most spend per window, in USD; None for no cap. Judged by `SpendBook.judge`
            against the usage ledger, never by `GateCache.check` (which reads no ledger).
    """

    enabled: bool = True
    call_cap: int | None = None
    used: int | None = None
    usd_cap: float | None = None


_EMPTY: Mapping[str, Gate] = MappingProxyType({})


class GateCache:
    """The per-category switchboard, cached: `refresh` reads it, `check` and `admit` judge it.

    Args:
        read: Returns every seeded category's `Gate`.
        window: Names the cap's window in the refusal (`"daily"`); None leaves it out.
        ttl_s: Seconds a read stays fresh.
        clock: Monotonic seconds; injectable for tests.
        on_event: Receives `market_read_failed` and `market_gate_unread`; without one, the stdlib
            logger `llm_ports.market`.
        fail_open: Admit while the gates have never been read, instead of refusing as
            `gate_unread`. Each judgement from never-read gates emits `market_gate_unread`, with
            `serving` `open` or `closed`.
    """

    __slots__ = ("_cached", "_emit", "_fail_open", "_window")

    def __init__(
        self,
        read: Callable[[], Awaitable[Mapping[str, Gate]]],
        *,
        window: str | None = None,
        ttl_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventHook | None = None,
        fail_open: bool = False,
    ) -> None:
        self._emit = guarded_events(on_event, "llm_ports.market")
        self._fail_open = fail_open
        self._cached: LastKnown[Mapping[str, Gate]] = LastKnown(
            read, _EMPTY, name="gates", ttl_s=ttl_s, clock=clock, on_event=on_event
        )
        self._window = f"{window} " if window else ""

    @property
    def known(self) -> bool:
        """Whether a read has ever succeeded (or gates were primed).

        False means `check` refuses as `gate_unread` (or admits, when built `fail_open`). A consumer
        reads it to start a refresh before judging, or to report a switchboard nobody consulted.
        """
        return self._cached.known

    @property
    def gates(self) -> Mapping[str, Gate]:
        """The last cached gates, without a read."""
        return self._cached.value

    async def refresh(self) -> Mapping[str, Gate]:
        """The gates, read when the cache is stale. Never raises."""
        return await self._cached.get()

    async def ensure(self) -> bool:
        """Wait for the first read of the gates; True once they are known.

        A process with no boot read calls this before its first `check`, so its first call is
        judged and not refused as `gate_unread`. Free once known; first callers share one read.
        """
        return await self._cached.ensure()

    def kick(self) -> bool:
        """Start one background read when the cache is stale; True when one is running.

        For the sync path: `check` refused as `gate_unread`, and the caller cannot await.
        """
        return self._cached.kick()

    def prime(self, gates: Mapping[str, Gate]) -> None:
        """Set the cached gates and mark them fresh (a warm start, a test)."""
        self._cached.prime(dict(gates))

    def invalidate(self) -> None:
        """Mark the cache stale; the next `refresh` reads."""
        self._cached.invalidate()

    def forget(self) -> None:
        """Back to a fresh process: no gates, never read, stale (a test, a re-seeded switchboard)."""
        self._cached.forget()

    def check(self, category: str | None) -> str | None:
        """Judge `category` against the cached gates: the refusal reason, or None to admit. Never raises.

        No category, or an unknown one, is admitted. Before any read has succeeded, a category is
        refused as `gate_unread` (or admitted, when built `fail_open`), and `market_gate_unread`
        names which.
        """
        if not category:
            return None
        if not self._cached.known:
            serving = "open" if self._fail_open else "closed"
            self._emit(logging.WARNING, "market_gate_unread", {"category": category, "serving": serving})
            return (
                None
                if self._fail_open
                else f"{GATE_UNREAD}: {category} judged before the gates were ever read; refresh() at boot"
            )
        gate = self._cached.value.get(category)
        if gate is None:
            return None
        if not gate.enabled:
            return f"{CATEGORY_DISABLED}: {category} is switched off"
        if gate.call_cap is not None and gate.used is not None and gate.used >= gate.call_cap:
            return f"{CATEGORY_CAPPED}: {category} hit its {self._window}call cap ({gate.call_cap})"
        return None

    def admit(self, role: Role) -> str | None:
        """`call.Hooks.admit`: judge the role's category (`check`). Never raises."""
        return self.check(role.category)


__all__ = ["CATEGORY_CAPPED", "CATEGORY_DISABLED", "GATE_UNREAD", "Gate", "GateCache", "LastKnown"]
