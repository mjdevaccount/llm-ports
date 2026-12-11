"""A judge and a human answer the same rubric: how well do they agree, item by item and pooled.

A rubric is a fixed list of items, each answered from a small closed set (yes, no) or left
undecided. A judge fills it in for every subject; a human fills in the same items for some of
them. `measure` reads those answers:

- per item, the agreement on the subjects BOTH sides decided (`learn.examples.Agreement`: kappa
  with its interval, AC1, n);
- pooled over the items, one agreement for the judge as a whole;
- per item, how often each side left it undecided, and how often the two agreed on whether it
  could be decided at all.

An undecided answer is an abstention, not a disagreement: it makes no pair. A judge that declines
what the human also declines is right to; a judge that answers what the human says cannot be
answered shows up as a low `decidable` share beside a high agreement.

`Rubric.unpooled` names items that keep their own agreement and stay out of the pool: an item a
program fills in, not the judge, measures the program.

Invariants:
    - Pure: no store, no clock, no model.
    - A pair exists only where both sides decided.
    - A statistic the answers cannot define is None, never a number.

Rationale: ADR-0081.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from llm_ports.learn import Example, Source
from llm_ports.learn.examples import Agreement, agreement


@dataclass(frozen=True, slots=True)
class Rubric:
    """The items, and how their answers are read.

    Attributes:
        pool: The pooled topic. An item's own topic is `f"{pool}:{item}"`.
        items: The items, in the order they are reported.
        unpooled: Items measured on their own and left out of the pool.
        decided: The answers that count as a decision. Anything else is an abstention.
        positive: The decided answer read as the positive class.
        measured: The source of the side being measured.
        reference: The source of the side it is measured against.
    """

    pool: str
    items: tuple[str, ...]
    unpooled: frozenset[str] = frozenset()
    decided: tuple[str, ...] = ("yes", "no")
    positive: str = "yes"
    measured: Source = "judge"
    reference: Source = "human"

    def __post_init__(self) -> None:
        if not self.items or len(set(self.items)) != len(self.items):
            raise ValueError("a rubric needs at least one item and no item twice")
        if not self.unpooled <= set(self.items):
            raise ValueError(f"unpooled names items the rubric lacks: {sorted(self.unpooled - set(self.items))}")
        if self.positive not in self.decided:
            raise ValueError(f"positive {self.positive!r} is not a decided answer {self.decided}")

    def topic(self, item: str) -> str:
        """The topic of one item's examples."""
        return f"{self.pool}:{item}"

    @property
    def pooled_items(self) -> tuple[str, ...]:
        """The items the pool is made of."""
        return tuple(i for i in self.items if i not in self.unpooled)


@dataclass(frozen=True, slots=True)
class Answers:
    """One subject's rubric as both sides answered it.

    Attributes:
        subject: The thing judged, unique among the rows.
        measured: Item to the measured side's answer. A missing item is an abstention.
        reference: Item to the reference side's answer.
        measured_by: Who the measured side is (a model's name); "" when unknown.
        reference_by: Who the reference side is (a person's id); "" when unknown.
    """

    subject: str
    measured: Mapping[str, object]
    reference: Mapping[str, object]
    measured_by: str = ""
    reference_by: str = ""


@dataclass(frozen=True, slots=True)
class Abstained:
    """How often one item was left undecided.

    Attributes:
        measured: Rows where the measured side did not decide.
        reference: Rows where the reference side did not decide.
        same: Rows where the two agreed on whether it could be decided (both did, or neither).
    """

    measured: int = 0
    reference: int = 0
    same: int = 0


@dataclass(frozen=True, slots=True)
class Item:
    """One item's reading.

    Attributes:
        agreement: Agreement on the rows both sides decided; None when the reference decided none.
        abstained: The abstention counts.
        decidable: `abstained.same` as a share of the rows; None with no rows.
        pooled: Whether the item is part of the pool.
    """

    agreement: Agreement | None
    abstained: Abstained
    decidable: float | None
    pooled: bool


@dataclass(frozen=True, slots=True)
class Measured:
    """A rubric's reading over a set of rows.

    Attributes:
        items: Each item's reading, in the rubric's order.
        pooled: Agreement over every pooled item's pairs; None when there is none.
        rows: How many rows were read.
    """

    items: Mapping[str, Item] = field(default_factory=dict[str, Item])
    pooled: Agreement | None = None
    rows: int = 0


def answer(raw: object) -> str:
    """An answer as it is compared: text, trimmed, lower case; "" for nothing."""
    return str(raw or "").strip().lower()


def examples(rubric: Rubric, rows: Iterable[Answers]) -> tuple[list[Example], dict[str, Abstained]]:
    """The labelled examples of `rows`, and each item's abstentions.

    Each row and item both sides decided gives two examples (measured, reference) on the item's
    topic, with the row's subject. A pooled item gives the same two on the pool's topic, with
    `f"{subject}/{item}"` as the subject, so one row counts once per item in the pool.
    """
    out: list[Example] = []
    counts = {item: [0, 0, 0] for item in rubric.items}
    for row in rows:
        for item in rubric.items:
            said, truth = answer(row.measured.get(item)), answer(row.reference.get(item))
            said_ok, truth_ok = said in rubric.decided, truth in rubric.decided
            count = counts[item]
            count[0] += not said_ok
            count[1] += not truth_ok
            count[2] += said_ok == truth_ok
            if not (said_ok and truth_ok):
                continue
            places = [(rubric.topic(item), row.subject)]
            if item not in rubric.unpooled:
                places.append((rubric.pool, f"{row.subject}/{item}"))
            for topic, subject in places:
                out.append(Example(topic, subject, said, rubric.measured, by=row.measured_by))
                out.append(Example(topic, subject, truth, rubric.reference, by=row.reference_by))
    return out, {item: Abstained(*count) for item, count in counts.items()}


def measure(rubric: Rubric, rows: Iterable[Answers]) -> Measured:
    """Per-item and pooled agreement of the measured side with the reference side."""
    seen = list(rows)
    exs, abstained = examples(rubric, seen)
    board = agreement(exs, reference=rubric.reference, measured=(rubric.measured,), positive=rubric.positive)

    def of(topic: str) -> Agreement | None:
        return (board.get(topic) or {}).get(rubric.measured)

    items = {
        item: Item(
            agreement=of(rubric.topic(item)),
            abstained=abstained[item],
            decidable=round(abstained[item].same / len(seen), 3) if seen else None,
            pooled=item not in rubric.unpooled,
        )
        for item in rubric.items
    }
    return Measured(items=items, pooled=of(rubric.pool), rows=len(seen))


__all__ = ["Abstained", "Answers", "Item", "Measured", "Rubric", "answer", "examples", "measure"]
