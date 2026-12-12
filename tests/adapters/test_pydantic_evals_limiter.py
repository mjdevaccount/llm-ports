"""PydanticEvalsJudge on a `Limiter` (ADR-0088).

Without one the judge was the call a shared slot count did not see: a server at its cap refused it
for as long as the counted calls took turns. These pin the slot: which group and priority, how long
it is held, and what a wait that does not end reports.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from llm_ports import ports
from llm_ports.adapters._classify import WireFacts, classify_core
from llm_ports.adapters.pydantic_evals import PydanticEvalsJudge
from llm_ports.call.resilience import LocalLimiter
from tests.conftest import Role

ROLE = Role("llm.judge", tier="local", temperature=0.0, priority="background")
GRADE = {"reason": "grounded", "pass": True, "score": 0.9}
ASK = {"prompt": "p", "output": "o", "rubric": "r"}


class Slots:
    """A `Limiter` that records what it was asked for and whether the slot is held now."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []
        self.held = 0

    @asynccontextmanager
    async def slot(self, group: str, priority: ports.Priority = "standard") -> AsyncIterator[float]:
        self.asked.append((group, priority))
        self.held += 1
        try:
            yield 0.0
        finally:
            self.held -= 1


def _model(slots: Slots, statuses: list[int], held: list[int]) -> FunctionModel:
    def fn(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
        held.append(slots.held)
        if len(held) <= len(statuses):
            raise ModelHTTPError(status_code=statuses[len(held) - 1], model_name="quick", body={"error": "busy"})
        return ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=GRADE)])

    return FunctionModel(fn)


def _group(role: Role) -> str:
    info = role.resolved_tier.info
    return role.resolved_model if info is None else (info.group or info.key)


async def test_one_slot_of_the_roles_group_is_held_across_the_re_sends(_backoff_does_not_sleep: list[float]) -> None:
    slots, held = Slots(), []
    v = await PydanticEvalsJudge(ROLE, model=_model(slots, [429], held), limiter=slots).judge(**ASK)
    assert v.passed and held == [1, 1], "the re-send keeps the slot the first try took"
    assert slots.asked == [(_group(ROLE), "background")] and slots.held == 0


async def test_an_overridden_model_waits_under_its_own_name() -> None:
    slots, held = Slots(), []
    role = Role("llm.judge", tier="local", model="another-model")
    await PydanticEvalsJudge(role, model=_model(slots, [], held), limiter=slots).judge(**ASK)
    assert slots.asked == [("another-model", "standard")]


async def test_the_slot_is_released_when_the_judge_raises() -> None:
    slots, held = Slots(), []
    with pytest.raises(ModelHTTPError):
        await PydanticEvalsJudge(ROLE, model=_model(slots, [400], held), limiter=slots).judge(**ASK)
    assert slots.held == 0


async def test_a_judge_waits_for_a_generation_that_holds_the_slot() -> None:
    limiter, held = LocalLimiter({_group(ROLE): 1}), []
    judge = PydanticEvalsJudge(ROLE, model=_model(Slots(), [], held), limiter=limiter)
    async with limiter.slot(_group(ROLE)):
        task = asyncio.create_task(judge.judge(**ASK))
        for _ in range(5):
            await asyncio.sleep(0)
        assert held == [], "nothing is sent while the slot is taken"
    assert (await task).passed and len(held) == 1


async def test_a_wait_past_the_deadline_is_named_and_sends_nothing() -> None:
    events: list[tuple[str, Any]] = []
    limiter, held = LocalLimiter({_group(ROLE): 1}), []
    judge = PydanticEvalsJudge(
        ROLE,
        model=_model(Slots(), [], held),
        limiter=limiter,
        deadline_s=0.01,
        on_event=lambda _lv, name, f: events.append((name, f["where"])),
    )
    async with limiter.slot(_group(ROLE)):
        with pytest.raises(ports.SlotWaitExceeded) as got:
            await judge.judge(**ASK)
    assert got.value.group == _group(ROLE) and held == []
    assert events == [("llm_deadline_expired", "slot")]
    async with asyncio.timeout(1), limiter.slot(_group(ROLE)):
        pass  # the abandoned wait left no claim on the slot


def test_a_spent_slot_wait_classifies_as_the_server_being_busy() -> None:
    """The judge raises where the other adapters return, so the shared table has to name it."""
    got = classify_core(ports.SlotWaitExceeded("g", 3.0), WireFacts())
    assert got is not None and (got.kind, got.provider_code, got.outcome) == (
        "rate_limited",
        "local_limiter",
        "unavailable",
    )
