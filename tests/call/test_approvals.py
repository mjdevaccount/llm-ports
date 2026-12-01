"""`call.tools.ApprovalStore`: single-use, time-limited, bounded, never raises."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pytest

from llm_ports.call.tools import TOKEN_PREFIX, ApprovalStore


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _Events:
    def __init__(self) -> None:
        self.seen: list[tuple[int, str, dict[str, Any]]] = []

    def __call__(self, level: int, event: str, fields: Mapping[str, Any]) -> None:
        self.seen.append((level, event, dict(fields)))


def test_stage_then_pop_returns_the_payload_once() -> None:
    s = ApprovalStore(clock=_Clock())
    tok = s.stage({"setting": "a", "to": {"b": 1.0}})
    assert s.pop(tok) == {"setting": "a", "to": {"b": 1.0}}
    assert s.pop(tok) is None


def test_peek_is_non_destructive() -> None:
    s = ApprovalStore(clock=_Clock())
    tok = s.stage({"x": 1})
    assert s.peek(tok) == s.peek(tok) == {"x": 1}
    assert s.pop(tok) == {"x": 1}


def test_an_entry_is_served_until_its_ttl_and_not_at_it() -> None:
    clk = _Clock()
    s = ApprovalStore(ttl_s=600, clock=clk)
    tok = s.stage({"x": 1})
    clk.t = 599.9
    assert s.peek(tok) == {"x": 1}
    clk.t = 600
    assert (s.peek(tok), s.pop(tok), len(s)) == (None, None, 0)


def test_unknown_tokens_are_none_and_tokens_are_unique() -> None:
    s = ApprovalStore(clock=_Clock())
    assert (s.pop("deadbeef"), s.peek("deadbeef")) == (None, None)
    assert len({s.stage({"i": i}) for i in range(50)}) == 50


def test_past_maxsize_the_oldest_staged_goes_first() -> None:
    s = ApprovalStore(clock=_Clock(), maxsize=2)
    first, second, third = (s.stage({"i": i}) for i in range(3))
    assert (s.peek(first), s.peek(second), s.peek(third)) == (None, {"i": 1}, {"i": 2})


def test_the_store_holds_a_copy() -> None:
    s = ApprovalStore(clock=_Clock())
    payload = {"x": 1}
    tok = s.stage(payload)
    payload["x"] = 2
    assert s.pop(tok) == {"x": 1}


def test_events_carry_a_token_prefix_never_the_token() -> None:
    ev = _Events()
    s = ApprovalStore(clock=_Clock(), on_event=ev)
    tok = s.stage({"knob": 1})
    s.pop("missing-token")
    (lvl, staged, fields), (_, missing, miss_fields) = ev.seen
    assert (lvl, staged, fields["payload"], missing) == (
        logging.INFO,
        "approval_staged",
        {"knob": 1},
        "approval_missing",
    )
    assert tok.startswith(fields["token_prefix"])
    assert len(fields["token_prefix"]) == TOKEN_PREFIX
    assert tok not in repr(ev.seen)
    assert miss_fields["token_prefix"] == "missing-"


def test_a_hook_that_raises_does_not_fail_the_stage(caplog: pytest.LogCaptureFixture) -> None:
    def boom(level: int, event: str, fields: Mapping[str, Any]) -> None:
        raise RuntimeError("sink down")

    s = ApprovalStore(clock=_Clock(), on_event=boom)
    with caplog.at_level(logging.WARNING, logger="llm_ports.tools"):
        tok = s.stage({"x": 1})
    assert s.pop(tok) == {"x": 1}
    assert "llm_hook_failed" in caplog.text


@pytest.mark.parametrize(("ttl", "size"), [(0, 1), (1, 0)])
def test_bad_bounds_are_refused(ttl: float, size: int) -> None:
    with pytest.raises(ValueError, match="ttl_s"):
        ApprovalStore(ttl, maxsize=size)
