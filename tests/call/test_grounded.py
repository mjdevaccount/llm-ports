"""call.grounded: one call, then prune, render and belt, ending in a named verdict."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from llm_ports.call import GROUNDED_SCORES, Grounded, grounded, settle
from llm_ports.grounding import Problem
from llm_ports.ports import Generated
from llm_ports.ports.outcomes import REASON_MAX
from llm_ports.testing import StubGenerator
from tests.conftest import Role

ROLE = Role("test.grounded", tier="local")


class Card(BaseModel):
    lines: list[str]


def _audit(card: Card) -> list[Problem]:
    return [Problem(f"lines.{i}", "a number the source does not hold") for i, x in enumerate(card.lines) if "9" in x]


def _prune(raw: dict[str, Any], problems: Sequence[Problem]) -> tuple[list[str] | None, int]:
    bad = {int(p.path.split(".")[1]) for p in problems}
    kept = [x for i, x in enumerate(raw["lines"]) if i not in bad]
    return (kept or None), len(bad)


def _render(kept: list[str]) -> str:
    return " ".join(kept)


def _belt(text: str) -> int:
    return text.count("7")


def _prepare(card: Card) -> dict[str, Any]:
    return card.model_dump()


async def _run(card: Card, **kw: Any) -> Grounded[dict[str, Any], list[str]]:
    return await grounded(
        ROLE,
        prompt="say it",
        output=Card,
        validate=_audit,
        prune=_prune,
        render=_render,
        belt=_belt,
        prepare=_prepare,
        generator=StubGenerator(card),
        **kw,
    )


async def test_a_clean_answer_speaks_with_its_scores() -> None:
    got = await _run(Card(lines=["up one", "flat"]))
    assert got.verdict == "spoke" and got.text == "up one flat" and got.reason is None
    assert got.retries == 0 and got.dropped_claims == 0 and got.belt_hits == 0
    assert got.latency_ms is not None and got.generated is not None and got.generated.outcome == "ok"
    assert got.scores() == {name: 0.0 for name in GROUNDED_SCORES}


async def test_a_problem_that_survives_the_reask_is_pruned_not_shipped() -> None:
    got = await _run(Card(lines=["up 9", "flat"]))
    assert got.verdict == "spoke" and got.text == "flat" and got.kept == ["flat"]
    assert got.retries == 1 and got.dropped_claims == 1
    assert got.reason == "lines.0: a number the source does not hold"
    assert got.raw == {"lines": ["up 9", "flat"]}


async def test_nothing_left_after_pruning_is_dropped_with_the_raw_answer() -> None:
    got = await _run(Card(lines=["up 9"]))
    assert got.verdict == "dropped" and got.text is None and got.kept is None
    assert got.raw == {"lines": ["up 9"]} and got.dropped_claims == 1 and got.reason


async def test_a_belt_hit_never_ships() -> None:
    got = await _run(Card(lines=["up 7"]), belt_reason="belt: stray number")
    assert got.verdict == "dropped" and got.belt_hits == 1 and got.text == "up 7"
    assert got.reason == "belt: stray number" and got.kept == ["up 7"]


async def test_a_gated_call_is_a_verdict_with_no_latency() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value=None, outcome="gated", reason="switched off")

    got = await grounded(
        ROLE, prompt="x", output=Card, validate=_audit, prune=_prune, render=_render, belt=_belt, call_path=path
    )
    assert got.verdict == "gated" and got.reason == "switched off" and got.latency_ms is None
    assert got.retries == 0


async def test_a_failed_call_is_an_error_with_unknown_retries() -> None:
    seen: dict[str, Any] = {}

    async def path(role: Role, **kw: Any) -> Generated[Any]:
        seen.update(kw)
        return Generated(value=None, outcome="unavailable", reason="x" * (REASON_MAX + 50))

    got = await grounded(
        ROLE,
        prompt="x",
        output=Card,
        validate=_audit,
        prune=_prune,
        render=_render,
        belt=_belt,
        call_path=path,
        metadata={"k": "v"},
    )
    assert got.verdict == "error" and got.retries is None and got.text is None
    assert got.reason is not None and len(got.reason) == REASON_MAX and got.latency_ms is not None
    assert "retries" not in got.scores()
    assert seen["metadata"] == {"k": "v"} and seen["generator"] is None and seen["output"] is Card


async def test_a_truncated_answer_keeps_its_value_and_is_still_an_error() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value=Card(lines=["flat"]), outcome="truncated", reason="max tokens")

    got = await grounded(
        ROLE,
        prompt="x",
        output=Card,
        validate=_audit,
        prune=_prune,
        render=_render,
        belt=_belt,
        prepare=_prepare,
        call_path=path,
    )
    assert got.verdict == "error" and got.text is None and got.reason == "max tokens"


async def test_without_prepare_prune_reads_the_parsed_answer() -> None:
    seen: list[object] = []

    def prune(card: Card, problems: Sequence[Problem]) -> tuple[list[str] | None, int]:
        seen.append(card)
        return card.lines, 0

    got = await grounded(
        ROLE,
        prompt="x",
        output=Card,
        validate=_audit,
        prune=prune,
        render=_render,
        belt=_belt,
        generator=StubGenerator(Card(lines=["flat"])),
    )
    assert got.verdict == "spoke" and isinstance(seen[0], Card) and got.raw == Card(lines=["flat"])


def test_an_empty_container_from_prune_is_kept_none_is_nothing_left() -> None:
    def empty(raw: dict[str, Any], problems: Sequence[Problem]) -> tuple[list[str] | None, int]:
        return [], 1

    got = settle({"lines": ["a"]}, [], prune=empty, render=_render, belt=_belt)
    assert got.verdict == "spoke" and got.text == ""  # the contract: nothing left is None, not []


async def test_an_ok_outcome_with_no_value_is_an_error_named_by_outcome() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value=None, outcome="ok")

    got = await grounded(
        ROLE, prompt="x", output=Card, validate=_audit, prune=_prune, render=_render, belt=_belt, call_path=path
    )
    assert got.verdict == "error" and got.reason == "ok"


async def test_no_generator_and_no_call_path_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="generator"):
        await grounded(ROLE, prompt="x", output=Card, validate=_audit, prune=_prune, render=_render, belt=_belt)


def test_settle_is_pure_and_cuts_the_reason() -> None:
    problems = [Problem("lines.0", "r" * 50)]
    got = settle({"lines": ["a 9", "b"]}, problems, prune=_prune, render=_render, belt=_belt, reason_max=10)
    assert got.verdict == "spoke" and got.text == "b" and got.reason == "lines.0: r"
    assert got.generated is None and got.latency_ms is None and got.retries == 0
