"""call.verified: up to n answers, each held to a check, ending in a named verdict."""

from __future__ import annotations

from typing import Any

import pytest

from llm_ports.call import Verified, verified
from llm_ports.grounding import Problem
from llm_ports.ports import Generated
from llm_ports.ports.outcomes import REASON_MAX
from llm_ports.testing import Reply, StubGenerator
from tests.conftest import Role

ROLE = Role("test.verified", tier="local")


def _no_digits(text: str) -> list[Problem]:
    return [Problem("text", "a number the template does not hold")] if any(c.isdigit() for c in text) else []


async def test_a_first_answer_that_passes_is_verified_in_one_attempt() -> None:
    gen = StubGenerator([Reply.ok("flat open")])
    got = await verified(ROLE, prompt="say it", output=str, check=_no_digits, generator=gen)
    assert got == Verified(verdict="verified", value="flat open", attempts=1, generated=got.generated)
    assert gen.reasks == []


async def test_a_rejected_answer_is_reasked_with_its_problems_and_counted() -> None:
    gen = StubGenerator([Reply.ok("up 9"), Reply.ok("flat open")])
    got = await verified(ROLE, prompt="say it", output=str, check=_no_digits, generator=gen)
    assert got.verdict == "verified" and got.value == "flat open" and got.attempts == 2
    assert len(gen.reasks) == 1 and "a number the template does not hold" in gen.reasks[0]
    assert got.generated is not None and got.generated.retries == 1  # the one counter


async def test_every_attempt_rejected_is_rejected_with_the_last_problems() -> None:
    gen = StubGenerator([Reply.ok("up 9"), Reply.ok("up 8"), Reply.ok("up 7")])
    got = await verified(ROLE, prompt="say it", output=str, check=_no_digits, attempts=3, generator=gen)
    assert got.verdict == "rejected" and got.value is None and got.attempts == 3
    assert got.reason == "text: a number the template does not hold"
    gen.assert_spent()


async def test_one_attempt_means_no_reask() -> None:
    gen = StubGenerator([Reply.ok("up 9")])
    got = await verified(ROLE, prompt="say it", output=str, check=_no_digits, attempts=1, generator=gen)
    assert got.verdict == "rejected" and got.attempts == 1 and gen.reasks == []


async def test_a_gated_call_made_no_attempt() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value=None, outcome="gated", reason="switched off")

    got = await verified(ROLE, prompt="x", output=str, check=_no_digits, call_path=path)
    assert got.verdict == "gated" and got.attempts == 0 and got.reason == "switched off"


async def test_a_failed_call_is_an_error_with_unknown_attempts() -> None:
    seen: dict[str, Any] = {}

    async def path(role: Role, **kw: Any) -> Generated[Any]:
        seen.update(kw, role=role)
        return Generated(value="partial", outcome="truncated", reason="x" * (REASON_MAX + 9))

    got = await verified(
        ROLE,
        prompt="x",
        output=str,
        check=_no_digits,
        attempts=3,
        call_path=path,
        settings={"max_tokens": 50},
        metadata={"k": "v"},
    )
    assert got.verdict == "error" and got.attempts is None and got.value is None
    assert got.reason is not None and len(got.reason) == REASON_MAX
    assert seen["role"].output_retries == 2 and seen["settings"] == {"max_tokens": 50}
    assert seen["metadata"] == {"k": "v"} and seen["validate"] is _no_digits


async def test_an_unknown_retry_count_is_an_error_not_a_guess() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value="flat", outcome="ok", retries=None)

    got = await verified(ROLE, prompt="x", output=str, check=_no_digits, call_path=path)
    assert got.verdict == "error" and got.attempts is None


async def test_bad_arguments_are_programming_errors() -> None:
    with pytest.raises(ValueError, match="attempts"):
        await verified(ROLE, prompt="x", output=str, check=_no_digits, attempts=0, generator=StubGenerator("a"))
    with pytest.raises(ValueError, match="generator"):
        await verified(ROLE, prompt="x", output=str, check=_no_digits)


async def test_a_call_path_that_drops_validate_still_cannot_pass_an_unchecked_answer() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value="up 9", outcome="ok")

    got = await verified(ROLE, prompt="x", output=str, check=_no_digits, call_path=path)
    assert got.verdict == "rejected" and got.attempts == 1 and got.value is None


async def test_a_finding_that_is_not_a_problem_is_said_as_text() -> None:
    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value="flat", outcome="ok", problems=("gate: numbers_from_inputs",))

    got = await verified(ROLE, prompt="x", output=str, check=_no_digits, call_path=path)
    assert got.verdict == "rejected" and got.reason == "gate: numbers_from_inputs"


async def test_a_check_that_raises_on_the_second_run_is_an_error_not_an_escape() -> None:
    def boom(text: str) -> list[Problem]:
        raise RuntimeError("bad check")

    async def path(role: Role, **_: Any) -> Generated[Any]:
        return Generated(value="flat", outcome="ok")

    got = await verified(ROLE, prompt="x", output=str, check=boom, call_path=path)
    assert got.verdict == "error" and got.attempts is None and got.reason is not None
    assert got.reason.startswith("check raised: RuntimeError")
