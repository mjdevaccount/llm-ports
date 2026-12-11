"""Labelled LLM replies on the learning-loop core: topics, the review-queue draw, and judge labels.

A label on a model reply is a `learn.Example` whose topic is `llm:<role>` (`topic`), whose
subject is the reply's id in the label store, and whose source is `human` (ground truth),
`model` (a stronger model labelling offline) or `judge` (the sampled production judge). Counting
and agreement are the core's (`learn.examples.coverage`, `learn.examples.agreement`); this module
holds only what is specific to model replies:

- `draw`: which unlabelled production replies to put in front of a human next. Per role it takes
  only what closes the role's coverage gap, deterministically, and stratifies by the judge's
  verdict so both classes reach the human: an agreement statistic needs both, and a judge that
  fails most replies would otherwise fill the queue with its fails.
- `label_of`: any `Judge`'s verdict as an example. The offline model labeller is a `Judge` with a
  stronger model behind it, so no second judging path exists.
- `LabelQueue`: the port a review surface implements to receive the drawn replies.
- `top_up`: one topic's queue brought back up to a backlog, never past it. `room` is the count it
  may add.
- `by_labeller` and `by_grader`: one labeller's pairs pooled over every topic, against the human
  and against a declared stronger grader on the replies no human labelled. `read_by_labeller`
  and `read_by_grader` read those maps back from a stored record.
- `lost`: labels a surface reported given that the store does not hold.

Invariants:
    - Pure, except `top_up` and `LabelQueue` implementations: no model, no store, no clock.
    - A model's verdict is never a `human` example.
    - A reply a human labelled is never also counted against a grader.

Rationale: ADR-0010, ADR-0082, ADR-0085.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from llm_ports.learn import Example, Source, StoreOutcome, Written
from llm_ports.learn.examples import Coverage, pairs
from llm_ports.ports import JudgeVerdict

#: The topic prefix of a labelled model reply.
PREFIX = "llm:"


def topic(role: str) -> str:
    """Return the topic of `role`'s replies (`llm:<role>`)."""
    return f"{PREFIX}{role}"


def role_of(name: str) -> str | None:
    """Return the role a topic names, or None for a topic that is not a model reply's."""
    return name[len(PREFIX) :] or None if name.startswith(PREFIX) else None


@dataclass(frozen=True)
class Candidate:
    """An unlabelled production reply that could be put in front of a human.

    Attributes:
        role: The role that produced it.
        subject: Its id in the label store.
        trace: The trace it belongs to ("" where the store does not scope ids by trace).
        judged: The judge's verdict on it (`pass`, `fail`), or None when it was not judged.
    """

    role: str
    subject: str
    trace: str = ""
    judged: str | None = None


@dataclass(frozen=True)
class Queued:
    """What `LabelQueue.queued` returns: the subjects a topic's queue holds.

    Attributes:
        pending: Subjects waiting for a human.
        done: Subjects a human has completed.
        outcome: `ok`, `unavailable` when the queue could not be read, or `request_fault` for a
            topic that is not a model reply's.
        reason: One line naming the failure; None on `ok`.

    Invariants:
        - An unreadable queue is `unavailable`, never an empty one.
        - A topic with no queue yet is `ok` and empty.
    """

    pending: frozenset[str] = frozenset()
    done: frozenset[str] = frozenset()
    outcome: StoreOutcome = "ok"
    reason: str | None = None

    @property
    def ok(self) -> bool:
        """True when `outcome == "ok"`."""
        return self.outcome == "ok"

    @property
    def seen(self) -> frozenset[str]:
        """Every subject the queue holds, pending or done: what `draw` should skip."""
        return self.pending | self.done


@runtime_checkable
class LabelQueue(Protocol):
    """A review surface where a human labels queued replies (an annotation queue)."""

    async def enqueue(self, topic: str, subjects: Sequence[tuple[str, str]]) -> Written:
        """Put replies in front of a human labeller.

        Args:
            topic: The replies' topic (`topic(role)`); the queue is per topic.
            subjects: `(subject, trace)` pairs.

        Returns:
            How many were newly queued; a subject the queue already holds is skipped, not added
            twice and not an error. Never raises.
        """
        ...

    async def queued(self, topic: str) -> Queued:
        """Read the subjects a topic's queue holds, so a caller can skip them and bound the backlog.

        Returns:
            The pending and done subjects, or an `unavailable` outcome. Never raises.
        """
        ...


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _stratified(pool: Sequence[Candidate], n: int) -> list[Candidate]:
    """Take `n` from `pool` round-robin over the judge's verdict, rarest stratum first."""
    strata: dict[str | None, list[Candidate]] = defaultdict(list)
    for c in sorted(pool, key=lambda c: _digest(f"{c.role}\n{c.subject}")):
        strata[c.judged].append(c)
    ordered = sorted(strata.values(), key=len)
    out: list[Candidate] = []
    while len(out) < n and any(ordered):
        for s in ordered:
            if s and len(out) < n:
                out.append(s.pop(0))
    return out


def draw(
    candidates: Iterable[Candidate],
    coverage_now: Mapping[str, Coverage],
    *,
    per_run: int,
    seen: Iterable[str] = (),
) -> list[Candidate]:
    """Return the replies to queue for a human next.

    Per role, at most `min(per_run, gap)` replies, none in `seen` (already labelled or queued).
    A role whose topic is absent from `coverage_now` is not drawn. Within a role the draw is
    deterministic (a hash of role and subject) and round-robin across the judge's verdicts,
    rarest first, so a queue holds both classes whenever the candidates do.

    Args:
        candidates: Unlabelled production replies.
        coverage_now: `learn.examples.coverage` keyed by topic, which carries each role's gap.
        per_run: The most replies one run queues per role.
        seen: Subjects to skip.

    Returns:
        The replies to queue, grouped by role in the order of `coverage_now`. Never raises.
    """
    skip = set(seen)
    by_role: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.subject not in skip:
            by_role[c.role].append(c)
            skip.add(c.subject)
    out: list[Candidate] = []
    for name, cov in coverage_now.items():
        role = role_of(name)
        n = min(per_run, cov.gap)
        if role is not None and n > 0 and by_role.get(role):
            out += _stratified(by_role[role], n)
    return out


def label_of(
    verdict: JudgeVerdict,
    *,
    role: str,
    subject: str,
    trace: str = "",
    by: str = "",
    source: Literal["model", "judge"] = "model",
    at: datetime | None = None,
) -> Example:
    """Return a `Judge`'s verdict on one reply as an example.

    Args:
        verdict: Any `Judge`'s verdict.
        role: The labelled reply's role.
        subject: The reply's id in the label store.
        trace: The reply's trace id, kept in `ref["trace"]` when given.
        by: The judging model's name; the verdict's judge when "".
        source: `model` for an offline labeller, `judge` for the production judge. Never `human`.
        at: When it was given.

    Returns:
        The example, `good` when the verdict passed, `bad` otherwise.

    Raises:
        ValueError: `source` is not `model` or `judge`: a model's verdict is never ground truth.
    """
    if source not in ("model", "judge"):
        raise ValueError(f"a model's verdict is never a {source!r} label")
    return Example(
        topic=topic(role),
        subject=subject,
        value="good" if verdict.passed else "bad",
        source=source,
        by=by or verdict.judge,
        at=at,
        reason=verdict.reason,
        ref={"trace": trace} if trace else {},
    )


@dataclass(frozen=True)
class TopUp:
    """What `top_up` did to one topic's queue.

    Attributes:
        queued: Replies newly put in front of a human.
        reason: One line naming what failed; None when nothing did.

    Invariants:
        - A queue with no room, a covered topic and an empty draw are `ok` with `queued == 0`.
        - A failed write still reports what the queue accepted before it failed.
    """

    queued: int = 0
    reason: str | None = None

    @property
    def ok(self) -> bool:
        """True when nothing failed."""
        return self.reason is None


def room(held: Queued, cov: Coverage, *, backlog: int) -> int:
    """Return how many replies a topic's queue may take now.

    Args:
        held: What the queue holds (`LabelQueue.queued`).
        cov: The topic's coverage.
        backlog: The most replies the queue holds pending.

    Returns:
        `backlog` less the pending replies, never negative; 0 when the queue could not be read or
        the topic has its target of reference labels.
    """
    if not held.ok or cov.gap <= 0:
        return 0
    return max(0, backlog - len(held.pending))


async def top_up(
    queue: LabelQueue,
    name: str,
    cov: Coverage,
    read: Callable[[], Awaitable[Sequence[Candidate] | None]],
    *,
    backlog: int,
    skip: Iterable[str] = (),
) -> TopUp:
    """Bring one topic's queue back up to `backlog` pending replies.

    The queue is read first and `read` is awaited only when there is room, so a full queue or a
    covered topic costs no candidate read. The draw is `draw`'s: bounded by the topic's gap,
    stratified by the judge's verdict, and never a reply the queue already holds or `skip` names.

    Args:
        queue: The review surface.
        name: The topic (`topic(role)`).
        cov: The topic's coverage, which carries its gap.
        read: Returns the topic's unlabelled production replies, or None when they could not be
            read.
        backlog: The most replies the queue holds pending.
        skip: Subjects never to queue (already labelled).

    Returns:
        The count queued and, when the queue or the candidates could not be read or the write
        failed, the reason.

    Raises:
        Exception: Whatever `read` raises; a queue failure is a `reason`, never an exception.
    """
    held = await queue.queued(name)
    if not held.ok:
        return TopUp(0, f"queue unreadable: {held.reason}")
    n = room(held, cov, backlog=backlog)
    if n <= 0:
        return TopUp()
    found = await read()
    if found is None:
        return TopUp(0, "candidates unreadable")
    picked = draw(found, {name: cov}, per_run=n, seen=held.seen | set(skip))
    if not picked:
        return TopUp()
    wrote = await queue.enqueue(name, [(c.subject, c.trace) for c in picked])
    return TopUp(wrote.written, None if wrote.ok else f"enqueue failed: {wrote.reason}")


def _labellers(examples: Sequence[Example], source: Source) -> list[str]:
    return sorted({ex.by for ex in examples if ex.source == source and ex.by})


def by_labeller(
    examples: Iterable[Example],
    *,
    measured: Source = "judge",
    reference: Source = "human",
    positive: str = "good",
) -> dict[str, list[tuple[str, str]]]:
    """Return each `measured` labeller's `(measured, reference)` pairs, pooled over every topic.

    A labeller is an example's `by` (a judge model). A `measured` label with no `by` counts for
    no labeller.

    Returns:
        `{by: [(measured, reference), ...]}` in labeller order, topics in order within each; a
        labeller that shares no subject with the reference maps to `[]`. Never raises.
    """
    seen = list(examples)
    return {
        by: [
            p
            for got in pairs(seen, reference=reference, measured=measured, by=by, positive=positive).values()
            for p in got
        ]
        for by in _labellers(seen, measured)
    }


def by_grader(
    examples: Iterable[Example],
    graders: Collection[str],
    *,
    measured: Source = "judge",
    graded: Source = "model",
    outranked_by: Source = "human",
    positive: str = "good",
) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Return each `measured` labeller's pairs against each declared grader.

    A grader is a `graded` labeller (a stronger model) the caller declares its labels may stand
    in for the reference. Only replies no `outranked_by` source labelled count: a human label
    outranks a grade on the same reply, so pooled with `by_labeller` a reply is counted once. A
    `graded` label by anyone not in `graders` is never a reference.

    Args:
        examples: Examples from any source.
        graders: The `by` of each grader whose labels count.
        measured: The source being measured.
        graded: The source the graders label as.
        outranked_by: The source whose label on a reply removes it from every grader's pairs.
        positive: The positive class.

    Returns:
        `{measured by: {grader: [(measured, grade), ...]}}`; a labeller and grader with no shared
        reply are absent. Never raises.
    """
    seen = list(examples)
    taken = {(ex.topic, ex.subject) for ex in seen if ex.source == outranked_by}
    out: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for grader in sorted(graders):
        kept = [
            ex
            for ex in seen
            if ex.source == measured
            or (ex.source == graded and ex.by == grader and (ex.topic, ex.subject) not in taken)
        ]
        for by in _labellers(seen, measured):
            got = [
                p
                for found in pairs(kept, reference=graded, measured=measured, by=by, positive=positive).values()
                for p in found
            ]
            if got:
                out.setdefault(by, {})[grader] = got
    return out


def _read_pairs(raw: object) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        return []
    return [(str(p[0]), str(p[1])) for p in raw if isinstance(p, list | tuple) and len(p) == 2]


def read_by_labeller(raw: object) -> dict[str, list[tuple[str, str]]]:
    """Return what `by_labeller` wrote, read back from a stored record.

    Args:
        raw: The stored value: `{labeller: [[measured, reference], ...]}` as JSON gives it back.

    Returns:
        `{labeller: [(measured, reference), ...]}`. Never raises.

    Invariants:
        - Anything but a mapping reads as no labellers; a labeller whose value is not a list is
          absent; an entry that is not a two-item sequence is dropped.
    """
    if not isinstance(raw, Mapping):
        return {}
    return {str(by): _read_pairs(ps) for by, ps in raw.items() if isinstance(ps, list)}


def read_by_grader(raw: object, graders: Collection[str]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Return what `by_grader` wrote, read back from a stored record, for the declared graders only.

    Args:
        raw: The stored value: `{labeller: {grader: [[measured, grade], ...]}}`.
        graders: The graders whose pairs count, declared by the reader.

    Returns:
        `{labeller: {grader: [(measured, grade), ...]}}`. Never raises.

    Invariants:
        - A grader not in `graders` is dropped: a stored record cannot promote a labeller to a
          reference, only the reader's declaration can.
        - Malformed values are dropped as `read_by_labeller` drops them.
    """
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(by): {str(g): _read_pairs(ps) for g, ps in per.items() if str(g) in graders and isinstance(ps, list)}
        for by, per in raw.items()
        if isinstance(per, Mapping)
    }


def lost(
    given: Iterable[tuple[str, str]], examples: Iterable[Example], *, source: Source = "human"
) -> set[tuple[str, str]]:
    """Return the `(topic, subject)` labels reported given that the examples do not hold.

    A surface that writes a label keeps its own record of each one the store accepted. Read back
    against the store, a pair in that record with no `source` example is a label that was given
    and is no longer held.
    """
    held = {(ex.topic, ex.subject) for ex in examples if ex.source == source}
    return set(given) - held


__all__ = [
    "PREFIX",
    "Candidate",
    "LabelQueue",
    "Queued",
    "TopUp",
    "by_grader",
    "by_labeller",
    "draw",
    "label_of",
    "lost",
    "read_by_grader",
    "read_by_labeller",
    "role_of",
    "room",
    "top_up",
    "topic",
]
