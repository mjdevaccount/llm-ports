"""`call.conversation.converse`: one ending, one recovery, and a history only a finished turn enters."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from typing import Any

import pytest

from llm_ports.call.context import SessionHistory, Turn
from llm_ports.call.conversation import Attempted, TurnDone, TurnFailed, as_messages, converse
from llm_ports.ports import Finished, Generated, StreamEvent, TextDelta, ToolCallStarted, failure
from tests.market._events import Events

Script = Callable[[str | None, Sequence[Turn]], list[StreamEvent | Exception]]


def _ok(text: str | None = "hello", **stamp: Any) -> Finished[Any]:
    return Finished(Generated(value=text, outcome="ok", stamp=stamp))


def _bad(kind: Any = "server", **kw: Any) -> Finished[Any]:
    f = failure(kind, **kw)
    return Finished(Generated(value=None, outcome=f.outcome, failure=f))


def _lost(res: Generated[Any]) -> bool:
    return res.failure is not None and res.failure.provider_code == "gone"


class _Backend:
    """Plays a script per attempt and records what each was opened with and whether it was closed."""

    def __init__(self, script: Script) -> None:
        self.script = script
        self.opened: list[tuple[str | None, tuple[Turn, ...]]] = []
        self.closed = 0

    async def __call__(self, resume: str | None, earlier: Sequence[Turn]) -> AsyncGenerator[StreamEvent]:
        self.opened.append((resume, tuple(earlier)))
        try:
            for ev in self.script(resume, earlier):
                if isinstance(ev, Exception):
                    raise ev
                yield ev
        finally:
            self.closed += 1


def _ring(sid: str = "s1") -> SessionHistory:
    ring = SessionHistory(8)
    ring.append(sid, "q0", "a0")
    return ring


PAST: tuple[Turn, ...] = ({"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"})


async def _all(backend: _Backend, **kw: Any) -> list[Any]:
    return [ev async for ev in converse(backend, **{"user": "q1", **kw})]


async def test_a_stateless_backend_is_resent_the_history_and_the_exchange_is_kept() -> None:
    ring, backend = _ring(), _Backend(lambda *_: [TextDelta("hel"), TextDelta("lo"), _ok()])
    out = await _all(backend, session_id="s1", history=ring)
    assert backend.opened == [(None, PAST)] and backend.closed == 1
    assert out[:2] == [TextDelta("hel"), TextDelta("lo")]
    assert isinstance(out[-1], TurnDone) and (out[-1].session_id, out[-1].text) == ("s1", "hello")
    assert ring.get("s1")[-2:] == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "hello"}]


async def test_a_new_stateless_conversation_gets_an_id_that_continues_it() -> None:
    ring = SessionHistory(8)
    out = await _all(_Backend(lambda *_: [_ok()]), history=ring)
    assert out[0] == TextDelta("hello")  # a reply that was never streamed is still shown
    assert out[-1].session_id and len(ring.get(out[-1].session_id)) == 2


async def test_a_kept_session_is_resumed_by_id_and_not_resent() -> None:
    backend = _Backend(lambda *_: [TextDelta("x"), _ok("x", session_id="s2")])
    out = await _all(backend, session_id="s1", history=_ring(), lost=_lost)
    assert backend.opened == [("s1", ())]
    assert out[-1].session_id == "s2"


async def test_a_backend_that_names_no_session_keeps_the_one_it_resumed() -> None:
    out = await _all(_Backend(lambda *_: [_ok()]), session_id="s1", lost=_lost)
    assert out[-1].session_id == "s1"
    out = await _all(_Backend(lambda *_: [_ok()]), lost=_lost)
    assert out[-1].session_id is None


async def test_a_lost_session_runs_once_more_fresh_with_the_earlier_turns() -> None:
    ring, events, attempts = _ring(), Events(), list[Attempted]()
    backend = _Backend(
        lambda resume, _: [_bad(provider_code="gone")] if resume else [TextDelta("back"), _ok("back", session_id="s2")]
    )
    out = await _all(
        backend, session_id="s1", history=ring, lost=_lost, on_event=events, on_attempt=attempts.append, label="chat"
    )
    assert backend.opened == [("s1", ()), (None, PAST)]
    assert [type(e) for e in out] == [TextDelta, TurnDone] and out[-1].session_id == "s2"
    assert [(a.resumed, a.earlier, a.recovering) for a in attempts] == [("s1", (), True), (None, PAST, False)]
    ((_, name, fields),) = events.seen
    assert name == "conversation_session_lost"
    assert (fields["label"], fields["session_id"], fields["earlier_turns"]) == ("chat", "s1", 2)
    assert len(ring.get("s2")) == 2


async def test_a_second_loss_is_a_failure_not_a_loop() -> None:
    backend = _Backend(lambda *_: [_bad(provider_code="gone")])
    out = await _all(backend, session_id="s1", lost=_lost)
    assert len(backend.opened) == 2 and [type(e) for e in out] == [TurnFailed]


@pytest.mark.parametrize("shown", [TextDelta("half"), ToolCallStarted("c1", "t", {})])
async def test_a_session_lost_after_something_was_shown_is_not_run_again(shown: StreamEvent) -> None:
    backend = _Backend(lambda *_: [shown, _bad(provider_code="gone")])
    out = await _all(backend, session_id="s1", history=_ring(), lost=_lost)
    assert len(backend.opened) == 1 and [type(e) for e in out] == [type(shown), TurnFailed]


async def test_a_failure_that_is_not_a_loss_ends_the_turn_and_enters_no_history() -> None:
    ring, events = _ring(), Events()
    out = await _all(_Backend(lambda *_: [_bad("timeout")]), session_id="s1", history=ring, lost=_lost, on_event=events)
    assert isinstance(out[-1], TurnFailed) and out[-1].result is not None
    assert len(ring.get("s1")) == 2
    ((_, name, fields),) = events.seen
    assert name == "conversation_turn_failed" and fields["kind"] == "timeout"


@pytest.mark.parametrize(
    ("script", "named"),
    [([TextDelta("half")], "NoFinished"), ([TextDelta("half"), RuntimeError("blew up")], "RuntimeError: blew up")],
)
async def test_a_broken_attempt_still_ends_the_turn(script: list[Any], named: str) -> None:
    events, backend = Events(), _Backend(lambda *_: script)
    out = await _all(backend, on_event=events)
    assert out[0] == TextDelta("half") and len(out) == 2
    assert isinstance(out[-1], TurnFailed) and named in out[-1].reason and out[-1].result is None
    assert events.seen[0][1] == "conversation_turn_failed" and backend.closed == 1


async def test_an_empty_reply_is_done_shows_nothing_and_enters_no_history() -> None:
    ring = _ring()
    for empty in (None, "", "  "):
        out = await _all(_Backend(lambda *_, e=empty: [_ok(e)]), session_id="s1", history=ring)  # type: ignore[misc]
        assert isinstance(out[-1], TurnDone)
    assert len(ring.get("s1")) == 2


async def test_a_ledger_that_raises_is_reported_and_the_turn_finishes() -> None:
    def boom(_: Attempted) -> None:
        raise RuntimeError("sink down")

    events = Events()
    out = await _all(_Backend(lambda *_: [_ok()]), on_attempt=boom, on_event=events)
    assert isinstance(out[-1], TurnDone)
    assert events.seen[0][1] == "llm_hook_failed" and events.seen[0][2]["hook"] == "on_attempt"


async def test_closing_the_turn_closes_the_attempt() -> None:
    backend = _Backend(lambda *_: [TextDelta("a"), TextDelta("b"), _ok()])
    async with aclosing(converse(backend, user="q")) as turn:
        assert await anext(turn) == TextDelta("a")
    assert backend.closed == 1


async def test_cancellation_is_not_an_ending() -> None:
    async def hang(_: str | None, __: Sequence[Turn]) -> AsyncGenerator[StreamEvent]:
        yield TextDelta("a")
        await asyncio.sleep(30)

    seen: list[Any] = []

    async def consume() -> None:
        async for ev in converse(hang, user="q"):
            seen.append(ev)

    task = asyncio.create_task(consume())
    while not seen:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen == [TextDelta("a")]


def test_as_messages_keeps_roles_and_order() -> None:
    assert [(m.role, m.text) for m in as_messages(PAST)] == [("user", "q0"), ("assistant", "a0")]
