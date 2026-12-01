"""Claims over facts: code lists the comparisons that hold, the model only picks one.

A claim is `{subject, relation, object}` over the ids of a fact table (`facts.Fact`) and a
baseline, the values the same ids held at an earlier read (`prev`). Code evaluates every claim
it offers and keeps the true ones (`true_claims`), so an output grammar built from that list
cannot state a false comparison; `check` re-judges any claim, offered or not.

Relations over numbers: `above`, `below` and `near` compare two facts now (`near` is within
`near_frac` of the object); `crossed_above` and `crossed_below` say the subject changed side of
the object since the baseline; `rose` and `fell` compare a fact with its own baseline value (the
object is `NONE`). Over any value: `flipped`, the value differs from the baseline. With no
baseline (`prev` empty) no transition claim is true.

A claim naming a stale fact (`facts.STALE_FAMILY`) is false: a dark source is never evidence.
A number here is an `int` or `float` that is finite and not a `bool`; text that looks like a
number is not one.

Invariants:
    - Pure: no I/O, no clock, no model call.
    - `check` and `true_claims` never raise; a claim they cannot judge is false, with a reason.
    - `true_claims` keeps exactly the candidates `check` passes, in the order they were listed.

Rationale: ADR-0041.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from llm_ports.grounding.facts import STALE_FAMILY, Fact

#: The object of a one-fact claim (`rose`, `fell`, `flipped`).
NONE = "none"
#: How close counts as `near`: a fraction of the object's value.
NEAR_FRAC = 0.002

_NOW: dict[str, Callable[[float, float, float], bool]] = {
    "above": lambda s, o, _f: s > o,
    "below": lambda s, o, _f: s < o,
    "near": lambda s, o, f: bool(o) and abs(s - o) <= f * abs(o),
}
_CROSS: dict[str, Callable[[float, float, float, float], bool]] = {
    "crossed_above": lambda s, o, ps, po: ps <= po and s > o,
    "crossed_below": lambda s, o, ps, po: ps >= po and s < o,
}
_SELF: dict[str, Callable[[float, float], bool]] = {"rose": lambda s, p: s > p, "fell": lambda s, p: s < p}

#: Relations between two numeric facts now.
NOW_RELATIONS: frozenset[str] = frozenset(_NOW)
#: Relations true only when the subject changed side of the object since the baseline.
CROSS_RELATIONS: frozenset[str] = frozenset(_CROSS)
#: Relations between a numeric fact and its own baseline value.
CHANGE_RELATIONS: frozenset[str] = frozenset(_SELF)
#: The relations that hold only when something changed since the baseline.
TRANSITIONS: frozenset[str] = frozenset({"flipped", *_CROSS, *_SELF})
#: Every relation `check` knows.
RELATIONS: frozenset[str] = frozenset({*_NOW, *TRANSITIONS})


@dataclass(frozen=True)
class Claim:
    """One comparison over fact ids.

    Attributes:
        subject: The fact the claim is about.
        relation: One of `RELATIONS`; any other string is a claim `check` calls false.
        object: The fact it is compared with, or `NONE` for a one-fact claim.
    """

    subject: str
    relation: str
    object: str = NONE

    @property
    def ids(self) -> tuple[str, ...]:
        """The fact ids the claim names.

        Returns:
            The subject, then the object unless it is `NONE`.

        Never raises.
        """
        return (self.subject,) if self.object == NONE else (self.subject, self.object)

    def as_dict(self) -> dict[str, str]:
        """The claim as the mapping an output schema carries.

        Returns:
            `{"subject": ..., "relation": ..., "object": ...}`.

        Never raises.
        """
        return {"subject": self.subject, "relation": self.relation, "object": self.object}

    def gloss(self) -> str:
        """The claim as a prompt lists it.

        Returns:
            The ids and the relation with `_` read as a space: `a crossed above b`, `a rose`.

        Never raises.
        """
        rel = self.relation.replace("_", " ")
        return f"{self.subject} {rel}" + ("" if self.object == NONE else f" {self.object}")


def _real(v: object) -> float | None:
    """`v` as a float when it is an `int` or `float`, finite and not a `bool`; else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        x = float(v)
    except OverflowError:  # an int too large for a float is not a number this module can compare
        return None
    return x if math.isfinite(x) else None


def _live(facts: Mapping[str, Fact], fid: str) -> bool:
    f = facts.get(fid)
    return f is not None and f.family != STALE_FAMILY


def check(
    claim: Claim | Mapping[str, object],
    facts: Mapping[str, Fact],
    prev: Mapping[str, object],
    *,
    near_frac: float = NEAR_FRAC,
) -> str | None:
    """Judge one claim against the facts and their baseline.

    Args:
        claim: A `Claim`, or a mapping with `subject`, `relation` and `object` (a model's output).
        facts: The facts now, by id.
        prev: The baseline values by fact id; empty when there is none.
        near_frac: How close counts as `near`, as a fraction of the object's value.

    Returns:
        None when the claim is true, else why it is not.

    Never raises.
    """
    s_id: object
    o_id: object
    if isinstance(claim, Claim):
        s_id, rel, o_id = claim.subject, claim.relation, claim.object
    else:
        s_id, rel, o_id = claim.get("subject"), str(claim.get("relation")), claim.get("object")
    s, o = facts.get(str(s_id)), facts.get(str(o_id))
    if s is None or s.family == STALE_FAMILY or (o is not None and o.family == STALE_FAMILY):
        return f"unknown subject {s_id}" if s is None else "claims a stale fact"
    return _evaluate(rel, s, o if o_id != NONE else None, prev, near_frac)


def _evaluate(rel: str, s: Fact, o: Fact | None, prev: Mapping[str, object], near_frac: float) -> str | None:
    before = prev.get(s.id)
    if rel == "flipped":
        return None if prev and before != s.value else f"{s.id} did not change"
    sv, pv = _real(s.value), _real(before)
    if rel in _SELF:
        ok = sv is not None and pv is not None and _SELF[rel](sv, pv)
        return None if ok else f"{s.id} did not {rel} since the last note"
    ov = _real(o.value) if o is not None else None
    if sv is None or ov is None or o is None:
        return f"{rel} needs two numeric facts"
    if rel in _NOW:
        return None if _NOW[rel](sv, ov, near_frac) else f"{s.id} is not {rel} {o.id}"
    po = _real(prev.get(o.id, o.value))
    if rel in _CROSS:
        ok = pv is not None and po is not None and _CROSS[rel](sv, ov, pv, po)
        return None if ok else f"{s.id} did not {rel.replace('_', ' ')} {o.id} since the last note"
    return f"unknown relation {rel}"


def candidates(
    facts: Mapping[str, Fact],
    prev: Mapping[str, object],
    *,
    compare: Mapping[str, Iterable[str]] | None = None,
) -> list[Claim]:
    """The claims worth evaluating, true or not, in a stable order.

    Args:
        facts: The facts now, by id.
        prev: The baseline values by fact id; empty when there is none.
        compare: Which subjects are compared with which objects. For each live subject and each
            live object: `above`, `below`, `near`, then `crossed_above`, `crossed_below` when
            there is a baseline. Comparisons not listed are never offered.

    Returns:
        The comparisons, then (with a baseline) `rose` and `fell` for every live numeric fact
        and `flipped` for every live text or label fact, in id order.

    Never raises.
    """
    out: list[Claim] = []
    for subject, objects in (compare or {}).items():
        if not _live(facts, subject):
            continue
        for obj in objects:
            if not _live(facts, obj):
                continue
            out += [Claim(subject, r, obj) for r in _NOW]
            if prev:
                out += [Claim(subject, r, obj) for r in _CROSS]
    if prev:
        for fid, f in sorted(facts.items()):
            if f.family == STALE_FAMILY:
                continue
            if _real(f.value) is not None:
                out += [Claim(fid, r) for r in _SELF]
            elif isinstance(f.value, str):
                out.append(Claim(fid, "flipped"))
    return out


def true_claims(
    facts: Mapping[str, Fact],
    prev: Mapping[str, object],
    *,
    compare: Mapping[str, Iterable[str]] | None = None,
    near_frac: float = NEAR_FRAC,
) -> list[Claim]:
    """Every candidate (`candidates`) that `check` passes, in the candidates' order.

    Args:
        facts: The facts now, by id.
        prev: The baseline values by fact id; empty when there is none.
        compare: As in `candidates`.
        near_frac: As in `check`.

    Returns:
        The true claims; an output grammar built from them cannot state a false comparison.

    Never raises.
    """
    return [c for c in candidates(facts, prev, compare=compare) if check(c, facts, prev, near_frac=near_frac) is None]


def touching(claims: Iterable[Claim], ids: AbstractSet[str]) -> list[Claim]:
    """The claims that name any of `ids`, as subject or object, in order.

    Args:
        claims: The claims to filter.
        ids: The fact ids to look for; a set, so a bare string cannot pass as its letters.

    Returns:
        Each claim that names at least one of `ids`.

    Never raises.
    """
    return [c for c in claims if set(c.ids) & ids]


__all__ = [
    "CHANGE_RELATIONS",
    "CROSS_RELATIONS",
    "NEAR_FRAC",
    "NONE",
    "NOW_RELATIONS",
    "RELATIONS",
    "TRANSITIONS",
    "Claim",
    "candidates",
    "check",
    "touching",
    "true_claims",
]
