"""One turn of a continued conversation: its session, its memory, and exactly one ending.

`call.stream` and a `Chat` adapter run one call over the messages they are given. A conversation
has more to it: which session the turn belongs to, where the earlier turns come from, what happens
when the backend lost the session, and what the screen is told at the end. `converse` is that part,
the same for both kinds of backend:

- A STATELESS backend (a chat-completions endpoint) needs the earlier turns resent. `converse`
  reads them from a `SessionHistory` and appends the finished exchange.
- A backend that KEEPS the session (an agent runtime that resumes by id) needs only the id. When it
  no longer has that session (`lost` says so), the turn runs once more as a fresh session with the
  earlier turns from the history, so the thread survives.

The consumer gives an `Attempt`, a function that opens one stream for a session to resume and the
earlier turns to resend; the events are the `Chat` port's, ending in `TurnDone` or `TurnFailed`.

Invariants:
    - The last event is exactly one `TurnDone` or `TurnFailed`, and `converse` never raises: a bug
      in the attempt, or a stream that ends without its `Finished`, is a `TurnFailed`. Only
      cancellation propagates.
    - A lost session is tried again at most once, and only when the first attempt had yielded
      nothing: no output is ever shown twice.
    - A `TurnDone` whose reply has text always follows at least one `TextDelta`.
    - Only a finished exchange enters the history, under the id the next turn will name.

Example:
    ```{.python test="skip"}
    def attempt(resume, earlier):
        return call.stream(ROLE, messages=(*as_messages(earlier), user), chat=chat)

    async for ev in converse(attempt, user=text, session_id=sid, history=ring):
        ...
    ```

Rationale: ADR-0090.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from llm_ports.call.context import SessionHistory, Turn
from llm_ports.observability import EventHook, guarded_events, hook_failed
from llm_ports.ports import (
    Finished,
    Generated,
    Message,
    Part,
    ReasoningDelta,
    StepFinished,
    StreamEvent,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
)
from llm_ports.ports.outcomes import failure_reason

#: Opens one stream: `(session id to resume or None, earlier turns to resend)` to a `Chat` stream.
Attempt = Callable[[str | None, Sequence[Turn]], AsyncGenerator[StreamEvent]]
#: Whether a finished attempt failed because the backend no longer has the session it was told to resume.
LostSession = Callable[[Generated[Any]], bool]


@dataclass(frozen=True, slots=True)
class TurnDone:
    """The turn's ending when the model replied.

    Attributes:
        session_id: The id that continues this conversation; None when the backend named none.
        text: The reply's text.
        result: The call's result.
    """

    session_id: str | None
    text: str
    result: Generated[Any]


@dataclass(frozen=True, slots=True)
class TurnFailed:
    """The turn's ending when it did not finish.

    Attributes:
        reason: One line naming what happened.
        result: The call's result, its `failure` included; None when the attempt itself broke.
    """

    reason: str
    result: Generated[Any] | None = None


#: One event of a conversation turn. The last one is `TurnDone` or `TurnFailed`.
TurnEvent = TextDelta | ReasoningDelta | ToolCallStarted | ToolCallFinished | StepFinished | TurnDone | TurnFailed


@dataclass(frozen=True, slots=True)
class Attempted:
    """One attempt of a turn, for a ledger or a trace.

    Attributes:
        result: The attempt's result.
        resumed: The session id it was told to resume; None for a fresh one.
        earlier: The earlier turns it resent.
        recovering: True when the session was lost and the turn now runs again: expected after a
            backend restart, not a failed turn.
        duration_s: How long the attempt ran.
    """

    result: Generated[Any]
    resumed: str | None
    earlier: tuple[Turn, ...]
    recovering: bool
    duration_s: float


class NoFinished(RuntimeError):
    """The attempt's stream ended without its one `Finished`."""


@dataclass(slots=True)
class _Seen:
    """What one attempt showed, read after its stream is closed."""

    result: Generated[Any] | None = None
    anything: bool = False
    text: bool = False


async def _run(attempt: Attempt, resume: str | None, earlier: Sequence[Turn], seen: _Seen) -> AsyncGenerator[TurnEvent]:
    async with aclosing(attempt(resume, earlier)) as events:
        async for ev in events:
            if isinstance(ev, Finished):
                seen.result = ev.result
                return
            seen.anything = True
            seen.text = seen.text or (isinstance(ev, TextDelta) and bool(ev.text))
            yield ev


def as_messages(turns: Sequence[Turn]) -> tuple[Message, ...]:
    """Return history turns as the messages of a `ChatRequest`, oldest first. Pure."""
    return tuple(
        Message("assistant" if t["role"] == "assistant" else "user", (Part("text", text=t["content"]),)) for t in turns
    )


async def converse(
    attempt: Attempt,
    *,
    user: str,
    session_id: str | None = None,
    history: SessionHistory | None = None,
    lost: LostSession | None = None,
    on_attempt: Callable[[Attempted], None] | None = None,
    on_event: EventHook | None = None,
    label: str = "conversation",
) -> AsyncGenerator[TurnEvent]:
    """Run one turn and yield its events as they happen, ending in one `TurnDone` or `TurnFailed`.

    Args:
        attempt: Opens the turn's stream.
        user: The user's text as the history should hold it (without any context the attempt adds).
        session_id: The conversation this turn continues; None starts one.
        history: Where earlier turns are read from and the finished exchange is appended; None keeps none.
        lost: Given for a backend that keeps its sessions: recognises a lost one. None means a
            stateless backend, which is sent the history on every turn and whose new session id is
            made here.
        on_attempt: Receives each attempt once, after its stream closed. One that raises is reported
            and ignored.
        on_event: Receives `conversation_session_lost` and `conversation_turn_failed`; without one,
            the stdlib logger `llm_ports.conversation`.
        label: Names the conversation's kind on those events.

    Yields:
        The `Chat` port's events without `Finished`, then the ending. Never raises; only
        cancellation propagates.
    """
    emit = guarded_events(on_event, "llm_ports.conversation")
    try:
        async with aclosing(_turn(attempt, user, session_id, history, lost, on_attempt, emit, label)) as events:
            async for ev in events:
                yield ev
    except Exception as exc:
        reason = failure_reason(exc)
        fields = {"label": label, "outcome": "internal", "error_type": type(exc).__name__, "reason": reason}
        emit(logging.WARNING, "conversation_turn_failed", fields)
        yield TurnFailed(reason)


async def _turn(
    attempt: Attempt,
    user: str,
    session_id: str | None,
    history: SessionHistory | None,
    lost: LostSession | None,
    on_attempt: Callable[[Attempted], None] | None,
    emit: EventHook,
    label: str,
) -> AsyncGenerator[TurnEvent]:
    clock = asyncio.get_running_loop().time
    past: tuple[Turn, ...] = tuple(history.get(session_id)) if history is not None and session_id else ()
    keeps = lost is not None
    sid = session_id or (None if keeps else uuid.uuid4().hex)
    resume = sid if keeps else None
    earlier = () if resume else past
    while True:
        seen, started = _Seen(), clock()
        async with aclosing(_run(attempt, resume, earlier, seen)) as events:
            async for ev in events:
                yield ev
        res = seen.result
        if res is None:
            raise NoFinished("the attempt's stream ended without a Finished event")
        failed = res.outcome != "ok" and not seen.anything
        recovering = failed and resume is not None and lost is not None and lost(res)
        if on_attempt is not None:
            try:
                on_attempt(Attempted(res, resume, earlier, recovering, clock() - started))
            except Exception as exc:
                hook_failed(emit, "on_attempt", exc)
        if not recovering:
            break
        lost_fields = {"label": label, "session_id": resume, "earlier_turns": len(past), "reason": res.reason}
        emit(logging.WARNING, "conversation_session_lost", lost_fields)
        sid, resume, earlier = None, None, past
    if res.outcome != "ok":
        f = res.failure
        fields = {
            "label": label,
            "outcome": res.outcome,
            "kind": f.kind if f else None,
            "in_stream": f.in_stream if f else None,
            "provider_code": f.provider_code if f else None,
            "steps": res.steps,
            "reason": res.reason,
        }
        emit(logging.INFO if res.outcome == "gated" else logging.WARNING, "conversation_turn_failed", fields)
        yield TurnFailed(res.reason or res.outcome, res)
        return
    text = "" if res.value is None else str(res.value)
    if text and not seen.text:
        yield TextDelta(text)
    if keeps:  # the backend names the session; one it did not name is the one it resumed
        sid = res.stamp.get("session_id") or sid
    if history is not None and sid and text.strip():
        history.append(sid, user, text)
    yield TurnDone(sid, text, res)


__all__ = [
    "Attempt",
    "Attempted",
    "LostSession",
    "NoFinished",
    "TurnDone",
    "TurnEvent",
    "TurnFailed",
    "as_messages",
    "converse",
]
