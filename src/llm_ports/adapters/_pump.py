"""The consumer side of a chat adapter's event queue.

A chat adapter runs its call in a task that puts events on a queue, `Finished` last, and its
`stream` hands them to the consumer. A task that ends without putting `Finished` (it was cancelled
from outside, or raised past its own handlers) would leave a consumer that waits on the queue alone
waiting forever. `drained` waits on the queue and the task together and ends the stream with one
`Finished` either way.

Invariants:
    - Every event the task put is yielded, in order, before the stream ends.
    - The stream ends after exactly one `Finished`: the task's own, else an `internal` failure
      that names how the task ended.
    - When the consumer stops early or is cancelled, the task is cancelled and awaited.

Rationale: ADR-0068.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from llm_ports.ports import Answered, Finished, Generated, StreamEvent, failure


async def _next(queue: asyncio.Queue[StreamEvent], task: asyncio.Task[None]) -> StreamEvent | None:
    """The next queued event, or None when the task is over and the queue is empty."""
    if not queue.empty():
        return queue.get_nowait()
    getter = asyncio.ensure_future(queue.get())
    try:
        await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        getter.cancel()
        raise
    if getter.done():
        return getter.result()
    getter.cancel()  # an event the task put as it ended stays on the queue: `Queue.get` took nothing yet
    return None if queue.empty() else queue.get_nowait()


async def drained(
    queue: asyncio.Queue[StreamEvent], task: asyncio.Task[None], model: str
) -> AsyncGenerator[StreamEvent]:
    """Yield the task's events as they are queued and stop after `Finished`.

    Args:
        queue: The queue the task puts its events on.
        task: The task that runs the call.
        model: The requested model id, for the result of a call whose task ended without one.

    Raises:
        asyncio.CancelledError: The consumer was cancelled; the task is cancelled first.
    """
    try:
        while True:
            ev = await _next(queue, task)
            if ev is None:
                got = failure("internal", reason=_why(task))
                yield Finished(
                    Generated(
                        value=None, outcome=got.outcome, model=model, answered=Answered(requested=model), failure=got
                    )
                )
                return
            yield ev
            if isinstance(ev, Finished):
                return
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})


def _why(task: asyncio.Task[None]) -> str:
    if task.cancelled():
        return "the call's task was cancelled before it finished"
    exc = task.exception()
    if exc is None:
        return "the call's task ended without a result"
    return f"the call's task raised {type(exc).__name__} before it finished"


__all__: list[str] = []
