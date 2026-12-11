"""Context variables naming the running LLM category, whose traffic it is, and what it belongs to.

Every plane reads them: the tracer, the category switchboard, a cost ledger, a work row. None of
those planes owns the category tag, so it lives here rather than in tracing. The session and the
prompt link are read by whoever opens an observation (`observe(session_id=current_session())`);
`caller_hint` names the call site of a call that carries no category.

Invariants:
    - Every tag propagates through async/await and nests (the inner block wins).
    - Leaving a block never raises, even when the block is torn down in another `Context`.
"""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from pathlib import PurePath
from typing import Any

_feature_var: ContextVar[str | None] = ContextVar("llm_feature", default=None)


@contextmanager
def llm_feature(name: str) -> Iterator[None]:
    """Tag every LLM generation emitted within this block with the category `name`.

    Propagates through async/await and nests (the inner block wins). Costs nothing when tracing
    is disabled.

    Safe around async generators. `ContextVar.reset(token)` raises `ValueError` when the token was
    created in a different `Context`, which happens when the block wraps a body that yields and
    the generator is closed or garbage-collected outside the task that entered it (a streaming
    response that consumes an async generator, for example). On that error the variable is cleared
    instead, so a stale category never leaks into whatever runs next.
    """
    token = _feature_var.set(name)
    try:
        yield
    finally:
        try:
            _feature_var.reset(token)
        except ValueError:
            _feature_var.set(None)


def current_feature() -> str | None:
    """Return the active category, or None outside any `llm_feature` block."""
    return _feature_var.get()


# ── traffic source: live calls vs an eval replay ───────────────────────────────────────────────
#: The source of a generation that no `llm_source` block tagged: the role's own live traffic.
LIVE_SOURCE = "live"
_source_var: ContextVar[str | None] = ContextVar("llm_source", default=None)


@contextmanager
def llm_source(name: str) -> Iterator[None]:
    """Tag every generation inside this block as traffic of `name`.

    An eval harness sets e.g. `"prompt_eval"` around a golden replay, so its failed graders write
    no live gauge and a rate alert on the live series never reads a replay as a live failure.
    Teardown follows `llm_feature`: a token from another `Context` is cleared, not reset.
    """
    token = _source_var.set(name)
    try:
        yield
    finally:
        try:
            _source_var.reset(token)
        except ValueError:
            _source_var.set(None)


def current_source() -> str:
    """Return the active traffic source: `LIVE_SOURCE` unless an `llm_source` block says otherwise.

    Never None, so a metric label is always set.
    """
    return _source_var.get() or LIVE_SOURCE


# ── what a generation belongs to: one batch run, one managed prompt ─────────────────────────────
_session_var: ContextVar[str | None] = ContextVar("llm_session", default=None)
_prompt_var: ContextVar[tuple[str, int | None] | None] = ContextVar("llm_prompt", default=None)


def _leave(var: ContextVar[Any], token: Token[Any]) -> None:
    """Reset `var`; clear it when the token came from another `Context` (see `llm_feature`)."""
    try:
        var.reset(token)
    except ValueError:
        var.set(None)


@contextmanager
def llm_session(name: str) -> Iterator[str]:
    """Group every generation opened inside this block under one session, and yield its id.

    The id is `name` and eight random hex characters, so two runs of one batch are two sessions.
    Nothing reads it by itself: the code that opens an observation passes
    `session_id=current_session()`.
    """
    sid = f"{name}-{uuid.uuid4().hex[:8]}"
    token = _session_var.set(sid)
    try:
        yield sid
    finally:
        _leave(_session_var, token)


def current_session() -> str | None:
    """Return the active session id, or None outside any `llm_session` block."""
    return _session_var.get()


@contextmanager
def llm_prompt(name: str, version: int | None = None) -> Iterator[None]:
    """Name the managed prompt every generation opened inside this block was rendered from.

    `version` is kept beside the name for a consumer that records it. A sink that links a prompt
    by label reads the name only.
    """
    token = _prompt_var.set((name, version))
    try:
        yield
    finally:
        _leave(_prompt_var, token)


def current_prompt() -> tuple[str, int | None] | None:
    """Return the active `(name, version)`, or None outside any `llm_prompt` block."""
    return _prompt_var.get()


# ── who made a call that carries no category ────────────────────────────────────────────────────
#: What `caller_hint` returns when no frame qualifies or the stack cannot be read.
UNKNOWN_CALLER = "unknown"
_OWN = "llm_ports/"


def caller_hint(skip: Sequence[str] = (), *, limit: int = 25) -> str:
    """Return `dir/file.py:function` for the nearest caller outside this package and `skip`.

    For a call that reached a tracer with no category: the category says nobody claimed the call,
    and this names the site to go and tag.

    Args:
        skip: Path fragments, with `/` separators, of files that are never the answer: the
            consumer's own tracing facade and its transport adapters, which are on every call's
            stack. Matched as substrings of the frame's file path.
        limit: The most frames to walk.

    Returns:
        The first frame's last directory, file name and function, or `UNKNOWN_CALLER`.

    Invariants:
        - Never raises: it runs while a call is in flight, and a failure here must not become the
          call's failure.
        - A frame of this package is never returned.
    """
    try:
        frame = inspect.currentframe()
        for _ in range(limit):
            frame = frame.f_back if frame is not None else None
            if frame is None:
                break
            path = frame.f_code.co_filename.replace(chr(92), "/")
            if _OWN in path or any(fragment in path for fragment in skip):
                continue
            return f"{'/'.join(PurePath(path).parts[-2:])}:{frame.f_code.co_name}"
    except Exception:  # telemetry for a call in flight: any failure is "unknown"
        return UNKNOWN_CALLER
    return UNKNOWN_CALLER


__all__ = [
    "LIVE_SOURCE",
    "UNKNOWN_CALLER",
    "caller_hint",
    "current_feature",
    "current_prompt",
    "current_session",
    "current_source",
    "llm_feature",
    "llm_prompt",
    "llm_session",
    "llm_source",
]
