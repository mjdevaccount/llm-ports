"""A batch of model calls: a few at once, and an outage defers the rest instead of failing it.

Example:
    async def one(row: Row) -> Generated[Fields]:
        return await generate(ROLE, prompt=render(row), output=Fields, generator=gen)

    got = await batch.run(one, rows, concurrency=2)
    for ran in got.done: store(ran.item, ran.result.value)
    for ran in got.failed: charge(ran.item, ran.result.reason)     # the item's own fault
    got.deferred                                                    # untouched: the next run asks again
    got.stopped                                                     # why the run ended early, or None

A producer that runs one role over many items needs three things from the loop, and each was being
written by hand: a bound on how many calls run at once; the difference between an item that failed
(charge it, do not ask again) and an item the backend never served (leave it for the next run);
and a stop, so a dead server does not turn every remaining item into a wasted call.

`run` pulls items one at a time, so an item not yet started when the run stops was never sent.
Calls already on the wire finish and are sorted like any other.

Invariants:
    - Every item lands in exactly one of `done`, `failed`, `deferred`, each in the order given.
    - An item is in `failed` only when its call says the item was at fault (`fate`).
    - A deferred item was never sent, or was answered `not_the_input`; it is never counted against
      the failure budget.
    - No I/O of its own; an exception from `call` cancels the calls in flight and propagates as
      itself (the first one raised; the task group that carried it is its `__cause__`).
    - A run never ends early in silence: `stopped` says why whenever an unsent item is deferred.
    - Unknown is never zero: `tokens_in` / `tokens_out` are None once any sent call was unmeasured.

Rationale: ADR-0087.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from llm_ports.call.resilience import FailureBudget
from llm_ports.ports import Generated, measured_tokens, not_the_input, strict_sum

#: What one call's result says about its item: it landed, the item was at fault, or the backend
#: (or the gate, or the caller's own code) was, and the item is untouched.
Fate = Literal["done", "failed", "outage"]
#: What a run does when a call comes back `outage`: stop and defer the rest, or go on.
OnOutage = Literal["defer", "continue"]
#: `Batch.stopped` when a call ended cancelled although nothing cancelled the run.
NO_RESULT = "a call ended cancelled without a result"


def fate(res: Generated[Any]) -> Fate:
    """Return the fate of one `Generated`: `done` on `ok`, `outage` when `not_the_input`, else `failed`."""
    if res.outcome == "ok":
        return "done"
    return "outage" if not_the_input(res) else "failed"


@dataclass(frozen=True, slots=True)
class Ran[I, R]:
    """One item with the result its call returned.

    Attributes:
        item: The item as given.
        result: What `call(item)` returned.
    """

    item: I
    result: R


@dataclass(frozen=True, slots=True)
class Deferred[I, R]:
    """One item the run left for later.

    Attributes:
        item: The item as given.
        result: The `outage` result when the item was sent; None when it never was.
    """

    item: I
    result: R | None = None


@dataclass(frozen=True, slots=True)
class Batch[I, R]:
    """What a run did with every item.

    Attributes:
        done: Items whose call landed.
        failed: Items whose call says the item was at fault.
        deferred: Items never sent, and items the backend did not serve.
        stopped: Why the run stopped pulling items, as one line; None when it ran every item.
        tokens_in: Input tokens over every sent call; None once any of them was unmeasured.
        tokens_out: Output tokens, the same way.
        unmeasured: Sent calls that reported no complete usage.
    """

    done: tuple[Ran[I, R], ...] = ()
    failed: tuple[Ran[I, R], ...] = ()
    deferred: tuple[Deferred[I, R], ...] = ()
    stopped: str | None = None
    tokens_in: int | None = 0
    tokens_out: int | None = 0
    unmeasured: int = 0

    @property
    def sent(self) -> int:
        """Items whose call was made."""
        return len(self.done) + len(self.failed) + sum(d.result is not None for d in self.deferred)

    def fields(self) -> dict[str, Any]:
        """The run as flat fields for a log line or a ledger row."""
        return {
            "done": len(self.done),
            "failed": len(self.failed),
            "deferred": len(self.deferred),
            "sent": self.sent,
            "stopped": self.stopped,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "unmeasured": self.unmeasured,
        }


def _tokens(res: object) -> tuple[int | None, int | None]:
    return measured_tokens(res) if isinstance(res, Generated) else (None, None)


def _fate(res: object) -> Fate:
    if not isinstance(res, Generated):
        raise TypeError(f"batch.run: pass judge= for a call that returns {type(res).__name__}, not Generated")
    return fate(res)


async def run[I, R](
    call: Callable[[I], Awaitable[R]],
    items: Iterable[I],
    *,
    concurrency: int,
    on_outage: OnOutage = "defer",
    budget: FailureBudget | None = None,
    judge: Callable[[R], Fate] | None = None,
    tokens: Callable[[R], tuple[int | None, int | None]] | None = None,
) -> Batch[I, R]:
    """Run `call` over `items`, at most `concurrency` at once, and sort every item by its fate.

    Args:
        call: One item's work; it returns its result and does not raise for a failed call.
        items: The items, pulled one at a time as a worker comes free.
        concurrency: Calls at once.
        on_outage: `defer` stops pulling at the first `outage` result and defers what is left;
            `continue` defers that item alone and goes on.
        budget: Counts `done` and `failed` results; once exhausted the run stops and defers the
            rest. None sets no bound on failures.
        judge: The fate of one result. None reads a `Generated` with `fate`.
        tokens: `(input, output)` of one result, None for an unmeasured side. None reads a
            `Generated` with `measured_tokens` and counts anything else unmeasured.

    Returns:
        The `Batch`.

    Raises:
        ValueError: `concurrency` is below 1.
        TypeError: `judge` is None and a result is not a `Generated`.
        Exception: Whatever `call` raised, as itself.
    """
    if concurrency < 1:
        raise ValueError("batch.run: concurrency must be >= 1")
    judged = _fate if judge is None else judge
    counted = _tokens if tokens is None else tokens
    todo = list(items)
    fates: dict[int, tuple[Fate, R]] = {}
    stopped: list[str] = []
    feed = iter(range(len(todo)))

    async def worker() -> None:
        for i in feed:
            if stopped:
                return
            try:
                res = await call(todo[i])
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    raise  # the run itself is being cancelled
                # `call` ended cancelled and nobody cancelled the run: the item has no result.
                if not stopped:
                    stopped.append(NO_RESULT)
                return
            how = judged(res)
            fates[i] = (how, res)
            if how == "outage":
                if on_outage == "defer" and not stopped:
                    stopped.append(_outage_line(res))
                continue
            if budget is not None:
                budget.record(how == "done")
                if budget.reason is not None and not stopped:
                    stopped.append(f"failure budget: {budget.reason}")

    try:
        async with asyncio.TaskGroup() as tg:
            for _ in range(min(concurrency, len(todo))):
                tg.create_task(worker())
    except BaseExceptionGroup as group:
        # The caller wrote a plain loop's `except SomeError`; hand it the error, not the group.
        raise group.exceptions[0] from group

    done: list[Ran[I, R]] = []
    failed: list[Ran[I, R]] = []
    deferred: list[Deferred[I, R]] = []
    t_in: int | None = 0
    t_out: int | None = 0
    unmeasured = 0
    for i, item in enumerate(todo):
        got = fates.get(i)
        if got is None:
            deferred.append(Deferred(item))
            continue
        how, res = got
        a, b = counted(res)
        unmeasured += a is None or b is None
        t_in, t_out = strict_sum(t_in, a), strict_sum(t_out, b)
        if how == "done":
            done.append(Ran(item, res))
        elif how == "failed":
            failed.append(Ran(item, res))
        else:
            deferred.append(Deferred(item, res))
    return Batch(
        done=tuple(done),
        failed=tuple(failed),
        deferred=tuple(deferred),
        stopped=stopped[0] if stopped else None,
        tokens_in=t_in,
        tokens_out=t_out,
        unmeasured=unmeasured,
    )


def _outage_line(res: object) -> str:
    if isinstance(res, Generated):
        return f"outage: {res.outcome}" + (f" ({res.reason})" if res.reason else "")
    return "outage"


__all__ = ["NO_RESULT", "Batch", "Deferred", "Fate", "OnOutage", "Ran", "fate", "run"]
