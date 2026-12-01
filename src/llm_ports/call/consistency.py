"""Self-consistency: sample one role under n seeds, keep the fields the samples agree on.

Example:
    async def sampler(seed: int) -> Generated[dict]:
        return await generate(ROLE, prompt=text, output=out, generator=gen, settings={"seed": seed})

    got = await self_consistent(sampler, seeds=(1, 2), fields=("kind", "tone"), sets=("tags",))
    got.outcome            # "ok" only when every sample ended ok
    got.merged.value       # agreed fields kept, disagreed ones at their abstain value
    got.merged.disagreed   # the fields that abstained: the free calibration signal

A small model sampled twice under two seeds disagrees with itself where it is guessing. Keeping
only what both samples say, and abstaining (None, or a named "unknown") where they differ, turns
that disagreement into an honest blank instead of a coin flip, and the count of disagreed fields
is a per-field confidence measure that costs no labels.

`merge` is pure and does the vote. `sample` runs the seeds one after another and stops at the
first sample that did not end `ok`: a vote needs every sample, so the rest would be spend with no
use. `self_consistent` is the two together.

Invariants:
    - A scalar field keeps a value only when at least `min_agree` samples hold that value (every
      sample, by default); otherwise it takes its abstain value and is named in `disagreed`.
    - A set field keeps the members at least `min_agree` samples hold; a field so cut is named in
      `narrowed`, not `disagreed` (a shorter list is a smaller answer, not an abstention).
    - Every other field is the first sample's.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from pydantic import BaseModel

from llm_ports.ports import Generated, Outcome

#: One sample: a seed to one generation of the role (the caller puts the seed in `settings`).
type Sampler[T] = Callable[[int], Awaitable[Generated[T]]]


@dataclass(frozen=True)
class Merged[M]:
    """The field-wise vote over n samples.

    Attributes:
        value: The merged value, the samples' type (a pydantic model, or a dict for a mapping).
        disagreed: The scalar fields that abstained, in `fields` order.
        narrowed: The set fields cut to the members enough samples hold, in `sets` order.
        n: How many samples voted.
    """

    value: M
    disagreed: tuple[str, ...] = ()
    narrowed: tuple[str, ...] = ()
    n: int = 0

    @property
    def agreed(self) -> bool:
        """True when no scalar field abstained."""
        return not self.disagreed


def _get(sample: object, name: str) -> Any:
    if isinstance(sample, Mapping):
        return cast("Mapping[str, Any]", sample).get(name)
    return getattr(sample, name)


def _modal(values: Sequence[Any], need: int) -> tuple[bool, Any]:
    """Return (kept, value): the one value at least `need` samples hold, by equality, first-seen."""
    tally: list[tuple[Any, int]] = []
    for v in values:
        for i, (seen, count) in enumerate(tally):
            if seen == v:
                tally[i] = (seen, count + 1)
                break
        else:
            tally.append((v, 1))
    winners = [v for v, count in tally if count >= need]
    return (True, winners[0]) if len(winners) == 1 else (False, None)


def _same_members(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return all(m in b for m in a) and all(m in a for m in b)


def _members(lists: Sequence[Sequence[Any]], need: int) -> list[Any]:
    """The members at least `need` lists hold: the first list's order (repeats kept), then first-seen."""
    held = [list(x) for x in lists]
    out = [m for m in held[0] if sum(m in x for x in held) >= need]
    for x in held[1:]:
        out += [m for m in x if m not in out and sum(m in y for y in held) >= need]
    return out


def merge[M](
    samples: Sequence[M],
    *,
    fields: Sequence[str],
    abstain: Mapping[str, Any] | None = None,
    sets: Sequence[str] = (),
    min_agree: int | None = None,
) -> Merged[M]:
    """Vote field by field over `samples`.

    Pure. Samples are pydantic models (the result is a copy of the first, updated without
    re-validation, so an abstain value outside the field's type is the caller's choice) or mappings
    (the result is a new dict). Values compare by equality.

    Args:
        samples: The parsed samples, at least one.
        fields: The scalar fields that vote.
        abstain: The value a disagreed field takes, by name; a field not named takes None.
        sets: The list fields whose members vote one by one.
        min_agree: How many samples must hold a value for it to stand; None means every sample.
            Below a majority, two values can both qualify: that tie abstains.

    Returns:
        The merged value and the fields that abstained or narrowed.

    Raises:
        ValueError: No samples, or `min_agree` outside 1..n.
    """
    n = len(samples)
    if n == 0:
        raise ValueError("merge needs at least one sample")
    need = n if min_agree is None else min_agree
    if not 1 <= need <= n:
        raise ValueError(f"min_agree must be in 1..{n}, got {min_agree}")
    absent = abstain or {}
    first = samples[0]
    changes: dict[str, Any] = {}
    disagreed: list[str] = []
    for name in fields:
        kept, value = _modal([_get(s, name) for s in samples], need)
        if not kept:
            disagreed.append(name)
            changes[name] = absent.get(name)
        elif value != _get(first, name):
            changes[name] = value
    narrowed: list[str] = []
    for name in sets:
        lists = [list(_get(s, name) or ()) for s in samples]
        if all(_same_members(x, lists[0]) for x in lists[1:]):
            continue  # every sample holds the same members: the first sample's list stands as written
        narrowed.append(name)
        changes[name] = _members(lists, need)
    if isinstance(first, BaseModel):
        value_out = cast("M", first.model_copy(update=changes, deep=True))
    else:
        value_out = cast("M", {**cast("Mapping[str, Any]", first), **changes})
    return Merged(value_out, tuple(disagreed), tuple(narrowed), n)


async def sample[T](sampler: Sampler[T], seeds: Sequence[int]) -> tuple[Generated[T], ...]:
    """Run `sampler` once per seed, in order, stopping after the first sample that is not `ok`.

    Args:
        sampler: One generation of the role under a seed.
        seeds: The seeds, one sample each; distinct seeds make the samples independent draws.

    Returns:
        The samples taken, in seed order. Shorter than `seeds` exactly when the last one taken
        did not end `ok`. Never raises beyond what `sampler` raises.
    """
    out: list[Generated[T]] = []
    for seed in seeds:
        got = await sampler(seed)
        out.append(got)
        if got.outcome != "ok":
            break
    return tuple(out)


@dataclass(frozen=True)
class Consensus[T]:
    """What `self_consistent` returns.

    Attributes:
        outcome: `ok` when every sample ended ok and was merged; else the failing sample's outcome.
        merged: The vote; None unless `outcome == "ok"`.
        samples: Every sample taken, in seed order (their usage and cost are the caller's to sum).
        reason: One line naming the failing sample; None on `ok`.
    """

    outcome: Outcome
    merged: Merged[T] | None
    samples: tuple[Generated[T], ...]
    reason: str | None = None

    @property
    def ok(self) -> bool:
        """True when `outcome == "ok"`."""
        return self.outcome == "ok"


async def self_consistent[T](
    sampler: Sampler[T],
    *,
    seeds: Sequence[int] = (1, 2),
    fields: Sequence[str],
    abstain: Mapping[str, Any] | None = None,
    sets: Sequence[str] = (),
    min_agree: int | None = None,
) -> Consensus[T]:
    """Sample under each seed and merge the samples by `merge`.

    Args:
        sampler: One generation of the role under a seed.
        seeds: At least one seed; two is the cheap check, more allows `min_agree` below n.
        fields: The scalar fields that vote (`merge`).
        abstain: A disagreed field's value, by name (`merge`).
        sets: The list fields whose members vote (`merge`).
        min_agree: Samples that must agree (`merge`); None means all.

    Returns:
        The consensus. A sample that did not end `ok` ends the run with its outcome and no merge;
        an `ok` sample with no value is `invalid`. Never raises beyond what `sampler` raises.

    Raises:
        ValueError: No seeds, or `min_agree` outside 1..len(seeds).
    """
    if not seeds:
        raise ValueError("self_consistent needs at least one seed")
    if min_agree is not None and not 1 <= min_agree <= len(seeds):
        raise ValueError(f"min_agree must be in 1..{len(seeds)}, got {min_agree}")
    taken = await sample(sampler, seeds)
    bad = next((i for i, g in enumerate(taken) if g.outcome != "ok" or g.value is None), None)
    if bad is not None:
        g = taken[bad]
        outcome: Outcome = g.outcome if g.outcome != "ok" else "invalid"
        why = f"seed {seeds[bad]}: {g.reason or ('no value' if g.outcome == 'ok' else g.outcome)}"
        return Consensus(outcome, None, taken, why)
    values = [cast("T", g.value) for g in taken]
    return Consensus("ok", merge(values, fields=fields, abstain=abstain, sets=sets, min_agree=min_agree), taken)


__all__ = ["Consensus", "Merged", "Sampler", "merge", "sample", "self_consistent"]
