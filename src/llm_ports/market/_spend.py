"""A per-category spend cap: the usage ledger read, cached, and a named verdict against a USD cap.

A call cap is judged against a count the consumer's own store keeps. A spend cap is not: its
"spent" comes from the tracing backend's usage ledger (`ports.UsageLedger`), which can be dark,
behind, or partly unpriced. So the verdict is never a bare "under/over". It says which of those
it was, and a cap that cannot be evaluated refuses rather than reading as "$0 spent":

    book = SpendBook(lambda: ledger.by_name(hours=24), window="daily")
    verdict = await book.judge("summaries", 2.0, admitted=calls_today)
    if verdict.refused:
        ...  # verdict.reason names the cap and why

Outcomes (`SpendVerdict.outcome`):
    - `under`: every call priced, the sum below the cap. Admitted.
    - `under_lower_bound`: the priced sum is below the cap but some calls carry no cost, so the
      sum is a lower bound and the cap is unenforceable, not met. Admitted; the consumer can say
      so rather than claim "under budget".
    - `over`: the priced sum is at or over the cap. A lower bound at or over is a proven overrun,
      whatever the unpriced calls cost. Refused.
    - `unknown`: the ledger is unreadable, or shows no calls for a name the consumer admitted
      `traffic_evidence` or more calls for (a dark ledger wearing a zero), or the sum or cap is
      not a finite number. Refused.

Invariants:
    - Unknown spend is never zero: an unreadable read, a read that raised, a non-finite sum and an
      empty-while-traffic name all refuse.
    - `SpendBook.judge`, `SpendBook.spend` and `judge_spend` never raise.
    - An unreadable read is remembered for `dark_ttl_s` (short), a readable one for `ttl_s`, so a
      backend blip costs one short window of refusals and no read per call while it lasts.
    - Concurrent callers on one event loop share ONE in-flight read: a slow ledger gets one read,
      not one per call, and an older read can never land after a newer one.
    - A row with a negative or non-finite cost or unpriced count makes the whole read unreadable:
      no sum holds it, and a negative row would lower the spend.
    - Empty-while-traffic re-reads once per name per `refetch_s` before calling the spend unknown,
      in case the cached read predates the calls.

Rationale: ADR-0044.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from llm_ports.market._gate import CATEGORY_CAPPED
from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import NameUsage

#: The verdicts a spend cap can reach; see the module docstring.
SpendOutcome = Literal["under", "under_lower_bound", "over", "unknown"]

#: Admitted calls at or above which a ledger with no calls for the name reads as dark, not quiet.
TRAFFIC_EVIDENCE = 5


@dataclass(frozen=True)
class Spend:
    """One name's spend as the ledger read it.

    Attributes:
        cost_usd: The priced calls' cost; a lower bound when `n_unpriced` > 0. None when unknown.
        n_unpriced: Calls the ledger could not price.
    """

    cost_usd: float | None
    n_unpriced: int = 0


#: The spend of a readable ledger that holds no calls for a name (and no traffic says otherwise).
NO_CALLS = Spend(0.0, 0)
#: The spend that could not be read.
UNKNOWN = Spend(None, 0)


@dataclass(frozen=True)
class SpendVerdict:
    """A spend cap's verdict for one name.

    Attributes:
        name: The category judged.
        cap: The USD cap.
        outcome: See `SpendOutcome`.
        spend: What the ledger read (`UNKNOWN` when it could not).
        reason: The refusal reason (`category_capped: ...`), or None when admitted.
    """

    name: str
    cap: float
    outcome: SpendOutcome
    spend: Spend
    reason: str | None

    @property
    def refused(self) -> bool:
        """Whether the cap refuses the call (`over` or `unknown`)."""
        return self.reason is not None


def _amount(x: object) -> bool:
    """Whether `x` is a finite, non-negative real number (a bool is not an amount)."""
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def judge_spend(name: str, cap: float, spend: Spend, *, window: str | None = None) -> SpendVerdict:
    """Judge one name's spend against its USD cap. Pure; never raises.

    Args:
        name: The category.
        cap: The USD cap. A cap that is not a finite, non-negative number (None included) refuses
            as `unknown`: a cap nothing could meet or exceed is not a cap.
        spend: The ledger's read for the name.
        window: Names the cap's window in the refusal (`"daily"`); None leaves it out.

    Returns:
        The verdict; `reason` is set exactly when it refuses.
    """
    win = f"{window} " if window else ""
    cost = spend.cost_usd
    cap_ok = _amount(cap)
    if not cap_ok or cost is None or not math.isfinite(cost):
        why = "its spend is unknown" if cap_ok else "the cap is not a finite amount"
        return SpendVerdict(name, cap, "unknown", spend, f"{CATEGORY_CAPPED}: {name} has a {win}USD cap and {why}")
    if cost >= cap:
        return SpendVerdict(name, cap, "over", spend, f"{CATEGORY_CAPPED}: {name} hit its {win}USD cap (${cap:.2f})")
    return SpendVerdict(name, cap, "under_lower_bound" if spend.n_unpriced else "under", spend, None)


class SpendBook:
    """The usage ledger's per-name spend, cached, judged against USD caps.

    Args:
        read: Returns the ledger's per-name usage for the cap's window (for example
            `lambda: ledger.by_name(hours=24)`), or None when unreadable. A raise counts as None.
        window: Names the cap's window in refusals (`"daily"`); None leaves it out.
        ttl_s: Seconds a readable read stays cached.
        dark_ttl_s: Seconds an unreadable read is remembered.
        refetch_s: Seconds between empty-while-traffic re-reads of one name.
        traffic_evidence: Admitted calls at or above which a name missing from the ledger is dark.
        clock: Monotonic seconds; injectable for tests.
        on_event: Receives `market_spend_unreadable` (the read failed), `market_spend_dark` (a name
            missing while traffic says otherwise) and `market_spend_unknown_refused` (a cap refused
            on unknown spend), all WARNING; without one, the stdlib logger `llm_ports.market`.
    """

    __slots__ = (
        "_by_name",
        "_clock",
        "_dark_until",
        "_emit",
        "_fresh_until",
        "_gen",
        "_inflight",
        "_read",
        "_refetched",
        "dark_ttl_s",
        "refetch_s",
        "traffic_evidence",
        "ttl_s",
        "window",
    )

    def __init__(
        self,
        read: Callable[[], Awaitable[Iterable[NameUsage] | None]],
        *,
        window: str | None = None,
        ttl_s: float = 300.0,
        dark_ttl_s: float = 30.0,
        refetch_s: float = 60.0,
        traffic_evidence: int = TRAFFIC_EVIDENCE,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventHook | None = None,
    ) -> None:
        self.window: str | None = window
        self.ttl_s: float = ttl_s
        self.dark_ttl_s: float = dark_ttl_s
        self.refetch_s: float = refetch_s
        self.traffic_evidence: int = traffic_evidence
        self._read = read
        self._clock = clock
        self._emit = guarded_events(on_event, "llm_ports.market")
        self._by_name: dict[str, Spend] | None = None
        self._fresh_until: float | None = None
        self._dark_until: float | None = None
        self._refetched: dict[str, float] = {}
        self._inflight: asyncio.Task[None] | None = None
        self._gen = 0

    def forget(self) -> None:
        """Drop every cached read, dark mark and refetch mark (a test, a re-seeded ledger).

        A read already in flight still finishes for its callers, but nothing it read is cached.
        """
        self._gen += 1
        self._inflight = None
        self._by_name = None
        self._fresh_until = self._dark_until = None
        self._refetched.clear()

    async def _load(self, gen: int) -> None:
        """One ledger read into the table. Never raises: a read started before `forget` is dropped."""
        try:
            rows = await self._read()
            got: dict[str, Spend] | None = None
            if rows is not None:
                got = {}
                for u in rows:
                    if not (_amount(u.cost_usd) and _amount(u.n_unpriced)):
                        raise ValueError(f"a row with cost {u.cost_usd!r} and n_unpriced {u.n_unpriced!r}")
                    if u.name is not None:
                        prev = got.get(u.name, NO_CALLS)
                        cost = None if prev.cost_usd is None else prev.cost_usd + float(u.cost_usd)
                        got[u.name] = Spend(cost, prev.n_unpriced + int(u.n_unpriced))
            reason = "the ledger read returned None"
        except Exception as exc:
            got, reason = None, f"{type(exc).__name__}: {exc}"[:200]
        if gen != self._gen:
            return
        try:
            now = self._clock()
        except Exception as exc:  # an injected clock: nothing cached, the next call reads again
            self._by_name = self._fresh_until = self._dark_until = None
            self._emit(logging.WARNING, "market_spend_unreadable", {"reason": f"{type(exc).__name__}: {exc}"[:200]})
            return
        if got is None:
            self._by_name, self._fresh_until, self._dark_until = None, None, now + self.dark_ttl_s
            self._emit(logging.WARNING, "market_spend_unreadable", {"reason": reason})
        else:
            self._by_name, self._fresh_until, self._dark_until = got, now + self.ttl_s, None

    async def _reload(self) -> dict[str, Spend] | None:
        """Join this loop's in-flight read, or start one; the table it left."""
        loop = asyncio.get_running_loop()
        task = self._inflight
        if task is None or task.done() or task.get_loop() is not loop:
            task = self._inflight = loop.create_task(self._load(self._gen))
        await asyncio.shield(task)
        return self._by_name

    async def _table(self) -> dict[str, Spend] | None:
        now = self._clock()
        if self._dark_until is not None and now < self._dark_until:
            return None
        if self._by_name is None or self._fresh_until is None or now >= self._fresh_until:
            return await self._reload()
        return self._by_name

    async def spend(self, name: str, *, admitted: int) -> Spend:
        """The ledger's spend for `name`, cached. Never raises.

        Args:
            name: The category.
            admitted: Calls the consumer's own store admitted for `name` in the window: the
                evidence that a ledger with no calls for it is dark rather than quiet. Required, so
                the guard cannot be skipped by leaving it out; a value that is not a non-negative
                int reads as `UNKNOWN`.

        Returns:
            The spend; `UNKNOWN` when the ledger is unreadable or dark for this name, `NO_CALLS`
            when it is readable and holds none (with too little traffic to say otherwise).
        """
        if isinstance(admitted, bool) or not isinstance(admitted, int) or admitted < 0:
            return UNKNOWN
        try:
            table = await self._table()
            if table is None:
                return UNKNOWN
            if name not in table and admitted >= self.traffic_evidence:
                now = self._clock()
                last = self._refetched.get(name)
                if last is None or now - last >= self.refetch_s:
                    self._refetched[name] = now
                    table = await self._reload()
                    if table is None:
                        return UNKNOWN
                if name not in table:
                    self._emit(logging.WARNING, "market_spend_dark", {"name": name, "admitted": admitted})
                    return UNKNOWN
            return table.get(name, NO_CALLS)
        except Exception as exc:  # an injected clock that raises: unknown, never zero
            self._emit(logging.WARNING, "market_spend_unreadable", {"reason": f"{type(exc).__name__}: {exc}"[:200]})
            return UNKNOWN

    async def judge(self, name: str, cap: float, *, admitted: int) -> SpendVerdict:
        """Judge `name` against `cap` from the cached ledger (`spend`, then `judge_spend`). Never raises.

        Args:
            name: The category.
            cap: The USD cap.
            admitted: Calls admitted for `name` in the window (see `spend`).

        Returns:
            The verdict; an `unknown` refusal also emits `market_spend_unknown_refused`.
        """
        verdict = judge_spend(name, cap, await self.spend(name, admitted=admitted), window=self.window)
        if verdict.outcome == "unknown":
            self._emit(logging.WARNING, "market_spend_unknown_refused", {"name": name, "cap": cap})
        return verdict


__all__ = [
    "NO_CALLS",
    "TRAFFIC_EVIDENCE",
    "UNKNOWN",
    "Spend",
    "SpendBook",
    "SpendOutcome",
    "SpendVerdict",
    "judge_spend",
]
