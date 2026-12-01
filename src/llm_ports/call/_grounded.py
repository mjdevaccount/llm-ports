"""Grounded generation (`call.grounded`): one call, then prune, render and belt, ending in a named verdict.

Example:
    got = await grounded(
        ROLE,
        prompt=text,
        output=Card,
        generator=gen,
        validate=audit,
        prune=drop_bad_lines,
        render=to_text,
        belt=lambda text: belt_count(text, allowed),
    )
    got.verdict   # "spoke", "dropped", "gated" or "error"
    got.text      # the rendered text; ships only on "spoke"

The call re-asks once with the validator's problems (`call.generate`'s retry). The problems that
survive the re-ask go to `prune`, which removes the parts they name and reports how many it
removed; that they are not shipped is `prune`'s contract, which `settle` does not second-guess.
`render` turns what is left into text, and `belt` counts numbers in that text its sources do not
hold. A belt hit means the text does not ship, whatever the validator said.

`settle` is the pure half (prune, render, belt) and `grounded` is the call followed by `settle`.

`verified` is the shape with nothing to prune: the answer passes its check whole or not at all.
It allows `attempts` tries per tier, using `call.generate`'s own re-ask (`Role.output_retries`), so
the attempt count is the call's `retries` plus one: one loop and one counter, the same ones every
generation records in its trace metadata.

Invariants:
    - `verdict == "spoke"` exactly when the call ended `ok`, `prune` returned something other
      than None and `belt` found nothing; only then is the text meant to ship. An empty container
      from `prune` is something: a `prune` with nothing left returns None.
    - A call that did not end `ok` is `gated` (a gate refused it before the model) or `error`; an
      `error` keeps `retries` None, since the run may have died mid-flight.
    - `reason` is cut to `reason_max` characters (`REASON_MAX` for an `error`) and is None on a
      `spoke` result with no surviving problems.

Rationale: ADR-0003.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, overload

from llm_ports.call._generate import generate
from llm_ports.call.roles import Role
from llm_ports.grounding import Problem, describe, retry_message
from llm_ports.ports import Generated, Generator, RetryMessage, Validator
from llm_ports.ports.outcomes import REASON_MAX

#: How a grounded generation ended.
GroundedVerdict = Literal["spoke", "dropped", "gated", "error"]
#: The numeric fields a result reports as scores, in this order.
GROUNDED_SCORES: tuple[str, ...] = ("retries", "dropped_claims", "belt_hits")
#: The default cut for a non-error `reason`.
GROUNDED_REASON_MAX = 300
#: The default `reason` when the belt stops the text.
BELT_REASON = "belt: a number not in the source"
#: A call path with `call.generate`'s keywords: called with `role` positionally and `prompt`,
#: `output`, `generator`, `validate`, `retry_message`, `metadata` as keywords.
CallPath = Callable[..., Awaitable[Generated[Any]]]


@dataclass(frozen=True)
class Grounded[R, K]:
    """The end of one grounded generation.

    Attributes:
        verdict: How it ended.
        text: The rendered text; set on `spoke` and on a belt stop, else None.
        kept: What `prune` kept; None when it kept nothing or there was no answer.
        raw: The answer after `prepare`, before pruning; None when there was no answer.
        retries: Re-asks used; None on `error`.
        dropped_claims: How many parts `prune` removed.
        belt_hits: How many numbers the belt found in `text`.
        reason: Why it did not ship, or the problems pruned from a text that did; may be None.
        latency_ms: Wall time of the call; None when a gate refused it.
        generated: The call's result; None when `settle` ran without a call.
    """

    verdict: GroundedVerdict
    text: str | None = None
    kept: K | None = None
    raw: R | None = None
    retries: int | None = 0
    dropped_claims: int = 0
    belt_hits: int = 0
    reason: str | None = None
    latency_ms: int | None = None
    generated: Generated[Any] | None = None

    def scores(self) -> dict[str, float]:
        """Return the `GROUNDED_SCORES` fields that are set, as floats, for a numeric score sink."""
        return {name: float(v) for name in GROUNDED_SCORES if (v := getattr(self, name)) is not None}


def settle[R, K](
    raw: R,
    problems: Sequence[Problem],
    *,
    prune: Callable[[R, Sequence[Problem]], tuple[K | None, int]],
    render: Callable[[K], str],
    belt: Callable[[str], int],
    reason_max: int = GROUNDED_REASON_MAX,
    belt_reason: str = BELT_REASON,
) -> Grounded[R, K]:
    """Prune, render and belt one answer. Pure given its inputs.

    Args:
        raw: The answer, already prepared.
        problems: The validator's problems that survived the re-ask.
        prune: Returns (what is left, how many parts it removed); what is left is None, never
            an empty container, when nothing is left.
        render: Turns what is left into text.
        belt: Counts the numbers in the text its sources do not hold.
        reason_max: The cut for `reason`.
        belt_reason: The `reason` when the belt stops the text.

    Returns:
        A `dropped` result when nothing is left or the belt found a number, else `spoke`. Its
        `retries` is 0; `grounded` sets the call's count.

    Raises:
        Exception: Whatever `prune`, `render` or `belt` raise; nothing of its own.
    """
    kept, dropped = prune(raw, problems)
    said = describe(problems)[:reason_max]
    if kept is None:
        return Grounded(verdict="dropped", raw=raw, dropped_claims=dropped, reason=said)
    text = render(kept)
    hits = belt(text)
    if hits:
        return Grounded(
            verdict="dropped",
            text=text,
            kept=kept,
            raw=raw,
            dropped_claims=dropped,
            belt_hits=hits,
            reason=belt_reason[:reason_max],
        )
    return Grounded(verdict="spoke", text=text, kept=kept, raw=raw, dropped_claims=dropped, reason=said or None)


@overload
async def grounded[T, K](
    role: Role,
    *,
    prompt: str,
    output: type[T],
    validate: Validator[T],
    prune: Callable[[T, Sequence[Problem]], tuple[K | None, int]],
    render: Callable[[K], str],
    belt: Callable[[str], int],
    prepare: None = None,
    generator: Generator | None = None,
    call_path: CallPath | None = None,
    retry: RetryMessage = retry_message,
    metadata: Mapping[str, Any] | None = None,
    reason_max: int = GROUNDED_REASON_MAX,
    belt_reason: str = BELT_REASON,
) -> Grounded[T, K]: ...


@overload
async def grounded[T, R, K](
    role: Role,
    *,
    prompt: str,
    output: type[T],
    validate: Validator[T],
    prune: Callable[[R, Sequence[Problem]], tuple[K | None, int]],
    render: Callable[[K], str],
    belt: Callable[[str], int],
    prepare: Callable[[T], R],
    generator: Generator | None = None,
    call_path: CallPath | None = None,
    retry: RetryMessage = retry_message,
    metadata: Mapping[str, Any] | None = None,
    reason_max: int = GROUNDED_REASON_MAX,
    belt_reason: str = BELT_REASON,
) -> Grounded[R, K]: ...


async def grounded(
    role: Role,
    *,
    prompt: str,
    output: type[Any],
    validate: Validator[Any],
    prune: Callable[[Any, Sequence[Problem]], tuple[Any, int]],
    render: Callable[[Any], str],
    belt: Callable[[str], int],
    prepare: Callable[[Any], Any] | None = None,
    generator: Generator | None = None,
    call_path: CallPath | None = None,
    retry: RetryMessage = retry_message,
    metadata: Mapping[str, Any] | None = None,
    reason_max: int = GROUNDED_REASON_MAX,
    belt_reason: str = BELT_REASON,
) -> Grounded[Any, Any]:
    """Run one generation for `role`, then `settle` its answer.

    Args:
        role: The role to call.
        prompt: The prompt text.
        output: The answer type.
        validate: Audits the answer; a non-empty result earns one re-ask.
        prune: As in `settle`.
        render: As in `settle`.
        belt: As in `settle`.
        prepare: Turns the parsed answer into what `prune` reads; None passes it unchanged.
        generator: The `Generator` the call goes through. None only with a `call_path` that
            resolves its own.
        call_path: The call to make; default `call.generate`. A caller whose own facade wraps
            `generate` passes it here.
        retry: Builds the re-ask text from the problems.
        metadata: Passed to the call.
        reason_max: As in `settle`.
        belt_reason: As in `settle`.

    Returns:
        `gated` when a gate refused the call, `error` when it did not end `ok`, else `settle`'s
        result with the call's `retries`, `latency_ms` and `generated`.

    Raises:
        ValueError: `generator` is None and no `call_path` was given.
        Exception: Whatever `prepare`, `prune`, `render` or `belt` raise. A model, wire or gate
            failure is a verdict, never an exception.
    """
    if generator is None and call_path is None:
        raise ValueError("a generator is required unless call_path resolves its own")
    call: CallPath = call_path if call_path is not None else generate
    t0 = time.monotonic()
    res = await call(
        role,
        prompt=prompt,
        output=output,
        generator=generator,
        validate=validate,
        retry_message=retry,
        metadata=metadata,
    )
    ms = int((time.monotonic() - t0) * 1000)
    if res.outcome == "gated":
        return Grounded(verdict="gated", reason=(res.reason or "")[:reason_max], generated=res)
    if res.outcome != "ok" or res.value is None:
        return Grounded(
            verdict="error",
            retries=None,
            reason=(res.reason or res.outcome)[:REASON_MAX],
            latency_ms=ms,
            generated=res,
        )
    done = settle(
        prepare(res.value) if prepare is not None else res.value,
        list(res.problems),
        prune=prune,
        render=render,
        belt=belt,
        reason_max=reason_max,
        belt_reason=belt_reason,
    )
    return Grounded(
        verdict=done.verdict,
        text=done.text,
        kept=done.kept,
        raw=done.raw,
        retries=res.retries,
        dropped_claims=done.dropped_claims,
        belt_hits=done.belt_hits,
        reason=done.reason,
        latency_ms=ms,
        generated=res,
    )


#: How a verified generation ended.
VerifiedVerdict = Literal["verified", "rejected", "gated", "error"]
#: Checks one answer: its problems, empty when it passes.
type Check[T] = Callable[[T], Sequence[Problem]]


def _said(problems: Sequence[Any]) -> str:
    """`describe` for `Problem`s; any other finding (a gate's) as its text."""
    return "; ".join(describe([p]) if isinstance(p, Problem) else str(p) for p in problems)


@dataclass(frozen=True)
class Verified[T]:
    """The end of one verified generation.

    Attributes:
        verdict: `verified` when the last answer passed its check, `rejected` when every attempt
            failed it, `gated` when the call was refused before any answer, `error` when it did
            not end `ok`. A role gate (`Role.gates`) that still refuses the last answer ends the
            call `invalid`, so it is an `error` here, not `gated`.
        value: The answer that passed; None on any other verdict.
        attempts: Answers the tier that ended the call gave, the first included; 0 when gated,
            None on `error`. Each tier of a fallback chain gets the same budget, so a call that
            fell over counts only the last tier's answers (`Generated.stamp["fallback_depth"]`
            says how far it fell).
        reason: The last check's problems on `rejected` (`grounding.describe` for a `Problem`, the
            text of any other finding), the call's reason
            on `gated` or `error`, else None.
        generated: The call's result.
    """

    verdict: VerifiedVerdict
    value: T | None = None
    attempts: int | None = 0
    reason: str | None = None
    generated: Generated[Any] | None = None


async def verified[T](
    role: Role,
    *,
    prompt: str,
    output: type[T],
    check: Check[T],
    attempts: int = 2,
    generator: Generator | None = None,
    call_path: CallPath | None = None,
    retry: RetryMessage = retry_message,
    settings: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    reason_max: int = GROUNDED_REASON_MAX,
) -> Verified[T]:
    """Ask `role` up to `attempts` times for an answer that passes `check`.

    Args:
        role: The role to call; its `output_retries` is replaced by `attempts - 1`.
        prompt: The prompt text.
        output: The answer type.
        check: Returns the answer's problems; an empty result passes it. The call path runs it
            as its validator, and it runs once more on an answer that came back with no
            problems, so a call path that drops `validate` cannot pass an unchecked answer;
            a check that is costly runs twice on a passing answer. If that second run raises,
            the verdict is `error`.
        attempts: Answers allowed per tier, the first included; at least 1.
        generator: As in `grounded`.
        call_path: As in `grounded`.
        retry: Builds each re-ask's text from the last answer's problems.
        settings: Passed to the call.
        metadata: Passed to the call.
        reason_max: The cut for `reason` (`REASON_MAX` for an `error`).

    Returns:
        A `Verified`. A model, wire or gate failure is a verdict, never an exception.

    Raises:
        ValueError: `attempts` is below 1, or `generator` is None and no `call_path` was given.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    if generator is None and call_path is None:
        raise ValueError("a generator is required unless call_path resolves its own")
    call: CallPath = call_path if call_path is not None else generate
    res = await call(
        replace(role, output_retries=attempts - 1),
        prompt=prompt,
        output=output,
        generator=generator,
        validate=check,
        retry_message=retry,
        settings=settings,
        metadata=metadata,
    )
    if res.outcome == "gated":
        return Verified(verdict="gated", attempts=0, reason=(res.reason or "")[:reason_max], generated=res)
    if res.outcome != "ok" or res.value is None or res.retries is None:
        return Verified(verdict="error", attempts=None, reason=(res.reason or res.outcome)[:REASON_MAX], generated=res)
    used = res.retries + 1
    try:
        problems = res.problems or tuple(check(res.value))
    except Exception as exc:
        return Verified(verdict="error", attempts=None, reason=f"check raised: {exc!r}"[:REASON_MAX], generated=res)
    if problems:
        return Verified(verdict="rejected", attempts=used, reason=_said(problems)[:reason_max], generated=res)
    return Verified(verdict="verified", value=res.value, attempts=used, generated=res)


__all__ = [
    "BELT_REASON",
    "GROUNDED_REASON_MAX",
    "GROUNDED_SCORES",
    "CallPath",
    "Check",
    "Grounded",
    "GroundedVerdict",
    "Verified",
    "VerifiedVerdict",
    "grounded",
    "settle",
    "verified",
]
