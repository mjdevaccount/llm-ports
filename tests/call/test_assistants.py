"""`call.assistants`: no silent fallback, and one broken assistant never fails the health read."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from llm_ports.call.assistants import Assistant, Assistants


class _One:
    def __init__(self, id: str, *, sees: bool = False, fault: str = "") -> None:
        self.id = id
        self.sees = sees
        self.fault = fault

    async def describe(self) -> Mapping[str, Any]:
        if self.fault == "raise":
            raise RuntimeError("token abc")
        if self.fault == "hang":
            await asyncio.sleep(30)
        return {"id": self.id, "available": True}


def test_the_default_answers_a_request_that_names_none_and_an_unknown_id_is_none() -> None:
    a, b = _One("a"), _One("b")
    both = Assistants([a, b], default="b")
    assert isinstance(a, Assistant)
    assert list(both) == ["a", "b"] and len(both) == 2 and both["a"] is a
    assert both.default is b and both.pick(None) is b and both.pick("") is b and both.pick("a") is a
    assert both.pick("c") is None


def test_able_tries_the_preferred_one_first_and_is_none_when_none_can() -> None:
    a, b, c = _One("a"), _One("b", sees=True), _One("c", sees=True)
    all_ = Assistants([a, b, c], default="a")
    assert all_.able(lambda x: x.sees) is b
    assert all_.able(lambda x: x.sees, prefer=c) is c
    assert all_.able(lambda x: x.sees, prefer=a) is b
    assert all_.able(lambda x: x.id == "z") is None


def test_a_shared_id_or_an_absent_default_is_refused() -> None:
    with pytest.raises(ValueError, match="'a'"):
        Assistants([_One("a"), _One("a")], default="a")
    with pytest.raises(ValueError, match="default"):
        Assistants([_One("a")], default="b")


async def test_a_broken_or_hanging_assistant_is_a_row_and_its_message_is_not_shown() -> None:
    got = await Assistants([_One("a"), _One("b", fault="raise"), _One("c", fault="hang")], default="a").health(
        timeout_s=0.01
    )
    assert [(d["id"], d["available"]) for d in got] == [("a", True), ("b", False), ("c", False)]
    assert got[1]["reason"] == "describe raised RuntimeError" and "ran past" in got[2]["reason"]
