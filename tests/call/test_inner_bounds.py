"""The bounds inside a call's deadline: one wire request, and a streamed reply's first event (ADR-0068).

A tier names them by ladder rung, a role may override them in seconds, and the facade passes them
down on the request's `Deadline` with the call's own start and total. The chat facade ends a
`Chat` that runs past the deadline, and a chat adapter's stream ends when its task does.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, ClassVar

import pytest

from llm_ports import call
from llm_ports.adapters._pump import drained
from llm_ports.call import roles
from llm_ports.call._generate import DEADLINE_GRACE_S
from llm_ports.call.models import TableInvalid
from llm_ports.ports import ChatRequest, Finished, Generated, GenRequest, Message, Part, StreamEvent, TextDelta
from llm_ports.testing import StubChat, StubGenerator, Turn

RAW: dict[str, Any] = {
    "schema_version": 2,
    "ladder": {"total_s": 30.0, "attempt_s": 8.0, "first_s": 3.0},
    "providers": {"local": {"kind": "openai_compatible", "base_url": "local"}},
    "models": {"chat": {"id": "small-chat", "provider": "local", "supports": ["tools", "stream", "json_schema"]}},
    "tiers": {
        "plain": {"model": "chat", "timeout": "total_s"},
        "bounded": {
            "model": "chat",
            "timeout": "total_s",
            "attempt_timeout": "attempt_s",
            "first_event_timeout": "first_s",
        },
    },
}
TABLE = roles.load_tiers(RAW)


class R(roles.Role):
    TIERS: ClassVar = TABLE.tiers


def _user(text: str) -> Message:
    return Message("user", (Part("text", text=text),))


# -- the table and the role -----------------------------------------------------------------------


def test_a_tier_names_its_inner_bounds_by_rung_and_a_role_overrides_them() -> None:
    tier = TABLE.tiers["bounded"]
    assert (tier.timeout_s, tier.attempt_timeout_s, tier.first_event_timeout_s) == (30.0, 8.0, 3.0)
    plain = TABLE.tiers["plain"]
    assert (plain.attempt_timeout_s, plain.first_event_timeout_s) == (None, None)
    role = R("b.role", tier="bounded", attempt_timeout_s=2.0)
    assert (role.resolved_attempt_timeout_s, role.resolved_first_event_timeout_s) == (2.0, 3.0)
    assert R("b.plain", tier="plain").resolved_attempt_timeout_s is None


@pytest.mark.parametrize("key", ["attempt_timeout", "first_event_timeout"])
def test_an_inner_bound_that_names_no_rung_is_refused_by_path(key: str) -> None:
    raw = {**RAW, "tiers": {"plain": {"model": "chat", "timeout": "total_s", key: "nope"}}}
    with pytest.raises(TableInvalid) as caught:
        roles.load_tiers(raw)
    assert caught.value.path == f"tiers.plain.{key}"


def test_a_table_that_names_no_inner_bound_keeps_its_fingerprint_and_one_that_does_changes_it() -> None:
    plain_only = {**RAW, "tiers": {"plain": RAW["tiers"]["plain"]}}
    with_bound = {**RAW, "tiers": {"plain": {**RAW["tiers"]["plain"], "attempt_timeout": "attempt_s"}}}
    before = roles.load_tiers(plain_only)
    assert before.fingerprint() != roles.load_tiers(with_bound).fingerprint()
    assert before.fingerprint() == roles.load_tiers(dict(plain_only)).fingerprint()


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan"), True])
def test_a_role_or_tier_refuses_a_bound_that_is_not_a_positive_number(bad: Any) -> None:
    with pytest.raises(ValueError, match="attempt_timeout_s"):
        R("b.bad", tier="plain", attempt_timeout_s=bad)
    with pytest.raises(ValueError, match="first_event_timeout_s"):
        roles.Tier("t", "m", 30.0, first_event_timeout_s=bad)


# -- the facade passes them down ------------------------------------------------------------------


async def test_generate_sends_the_inner_bounds_on_the_calls_own_deadline_and_streams_for_a_first_event() -> None:
    gen = StubGenerator(["ok"])
    seen: list[GenRequest] = []
    real = gen.generate

    async def recorder(req: GenRequest, *a: Any, **kw: Any) -> Generated[Any]:
        seen.append(req)
        return await real(req, *a, **kw)

    gen.generate = recorder  # type: ignore[method-assign]
    await call.generate(R("b.gen", tier="bounded"), prompt="p", generator=gen)
    await call.generate(R("b.gen2", tier="plain"), prompt="p", generator=gen)
    bounded, plain = (r.deadline for r in seen)
    assert bounded is not None and plain is not None
    assert (bounded.total_s, bounded.attempt_s, bounded.first_event_s) == (30.0, 8.0, 3.0)
    assert bounded.started is not None, "the facade's started deadline, not a fresh one"
    assert (plain.attempt_s, plain.first_event_s) == (None, None)
    assert seen[0].stream_internally and not seen[1].stream_internally, "a first-event bound is a bound on a stream"


async def test_chat_sends_the_inner_bounds_on_the_calls_own_deadline() -> None:
    stub = StubChat([Turn.reply("hi")])
    seen: list[ChatRequest] = []
    real = stub.stream

    def recorder(req: ChatRequest, *a: Any, **kw: Any) -> Any:
        seen.append(req)
        return real(req, *a, **kw)

    stub.stream = recorder  # type: ignore[method-assign]
    res = await call.chat(R("b.chat", tier="bounded", first_event_timeout_s=1.5), messages=[_user("q")], chat=stub)
    clocks = seen[0].deadline
    assert res.outcome == "ok" and clocks is not None
    assert (clocks.total_s, clocks.attempt_s, clocks.first_event_s, clocks.started is not None) == (
        30.0,
        8.0,
        1.5,
        True,
    )


# -- a Chat that ignores the deadline is ended by the facade ---------------------------------------


class _Deaf:
    """A `Chat` that yields one delta and then never ends, whatever the deadline says."""

    def __init__(self) -> None:
        self.closed = False

    async def stream(self, req: ChatRequest, output: type[Any] = str, **_kw: Any) -> AsyncGenerator[StreamEvent]:
        try:
            yield TextDelta("partial")
            await asyncio.Event().wait()
        finally:
            self.closed = True


async def test_the_chat_facade_ends_a_chat_that_runs_past_the_deadline() -> None:
    deaf = _Deaf()
    loop = asyncio.get_running_loop()
    began = loop.time()
    events = [
        ev
        async for ev in call.stream(R("b.deaf", tier="plain", timeout_s=0.2), messages=[_user("q")], chat=deaf)  # type: ignore[arg-type]
    ]
    took = loop.time() - began
    assert isinstance(events[0], TextDelta) and isinstance(events[-1], Finished)
    got = events[-1].result.failure
    assert got is not None and (got.kind, got.phase) == ("timeout", "total")
    assert 0.2 <= took < 0.2 + DEADLINE_GRACE_S + 1.0 and deaf.closed, "ended at the deadline, and the Chat was closed"


# -- a chat adapter's stream ends when its task does ----------------------------------------------


async def _drain(task: asyncio.Task[None], queue: asyncio.Queue[StreamEvent]) -> list[StreamEvent]:
    async with asyncio.timeout(2):  # a stream that waited on the queue alone would hang here
        return [ev async for ev in drained(queue, task, "small-chat")]


async def test_a_task_that_dies_without_finished_ends_the_stream_with_an_internal_failure() -> None:
    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()

    async def dies() -> None:
        queue.put_nowait(TextDelta("a"))
        await asyncio.sleep(0)
        raise RuntimeError("boom")

    task = asyncio.create_task(dies())
    events = await _drain(task, queue)
    assert isinstance(events[0], TextDelta) and isinstance(events[-1], Finished) and len(events) == 2
    got = events[-1].result.failure
    assert got is not None and got.kind == "internal" and "RuntimeError" in got.reason and "boom" not in got.reason
    assert events[-1].result.model == "small-chat"


async def test_a_task_cancelled_from_outside_ends_the_stream() -> None:
    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
    task = asyncio.create_task(asyncio.Event().wait())  # type: ignore[arg-type]
    asyncio.get_running_loop().call_later(0.05, task.cancel)
    events = await _drain(task, queue)  # type: ignore[arg-type]
    assert len(events) == 1 and isinstance(events[0], Finished)
    assert events[0].result.failure is not None and "cancelled" in events[0].result.failure.reason


async def test_events_put_as_the_task_ends_are_all_delivered_before_its_own_finished() -> None:
    queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
    done = Finished(Generated(value="x", outcome="ok", model="small-chat"))

    async def runs() -> None:
        await asyncio.sleep(0.01)
        queue.put_nowait(TextDelta("a"))
        queue.put_nowait(TextDelta("b"))
        queue.put_nowait(done)

    events = await _drain(asyncio.create_task(runs()), queue)
    assert [type(e) for e in events] == [TextDelta, TextDelta, Finished] and events[-1] is done
