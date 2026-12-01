"""Facts: every value a model may cite, rendered by code, each with its source and time.

The producer half of `slots`. Code reads its inputs, renders each value once as text, and records
it as a `Fact` under an id the slot grammar can write (`slots.ID`: no digits). The model sees the
ids and what they mean, cites a value by writing `{id}`, and code fills the slot with
`Fact.rendered` (`slots.fill(text, book.rendered())`).

A source whose input is missing or older than its window becomes an explicit `stale:<source>`
fact, never a silent absence, so the model and the reader can tell a dark source from a quiet one.

Invariants:
    - Pure: no I/O, no clock. The caller passes `asof` and each source's window.
    - Every fact id matches `slots.ID`; `Fact` refuses any other at construction.
    - A value that is not a finite number never becomes a `number` or `level` fact.

Rationale: ADR-0039, ADR-0002.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from typing import ClassVar, Literal, TypeGuard

from pydantic import BaseModel, ConfigDict, field_validator

from llm_ports.grounding.slots import ID

#: What a fact is: a value read on a scale (`level`), any other number, a label, or free text.
Kind = Literal["level", "number", "category", "text"]
#: The family every `stale:<source>` fact carries.
STALE_FAMILY = "stale"
#: The longest text a `text` fact keeps, after whitespace is collapsed.
TEXT_MAX = 220
#: The kinds that hold a number.
_NUMERIC = frozenset({"level", "number"})


class Fact(BaseModel):
    """One citable value: its rendered text, where it came from, and when.

    Attributes:
        id: The slot id the model writes (`slots.ID`: lowercase letters, `_` and `:`).
        family: The group the fact belongs to, for the prompt's layout.
        source: The input it was read from; a stale marker names the source that went dark.
        kind: `level`, `number`, `category` or `text`.
        value: The raw value (a finite float, or text), or None for a stale marker.
        rendered: The text code prints into the slot.
        ts: When the source produced it, if known.
        url: Where a reader can check it, if anywhere.

    Raises:
        pydantic.ValidationError: At construction, for an id outside `slots.ID`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    id: str
    family: str
    source: str
    kind: Kind
    value: float | str | None
    rendered: str
    ts: dt.datetime | None = None
    url: str | None = None

    @field_validator("id")
    @classmethod
    def _slot_id(cls, v: str) -> str:
        if not ID.fullmatch(v):
            raise ValueError(f"fact id {v!r} is not a slot id ({ID.pattern}): the slot grammar could not cite it")
        return v


def _finite(v: object) -> float | None:
    """`float(v)`, or None when `v` is absent, unparseable, NaN or infinite."""
    try:
        x = float(v)  # type: ignore[arg-type]  # any object may parse; failure is handled below
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _comparable(ts: object, asof: dt.datetime) -> TypeGuard[dt.datetime]:
    """True when `ts` is a `datetime` that can be subtracted from `asof` (same awareness)."""
    if not isinstance(ts, dt.datetime):
        return False
    return (asof.utcoffset() is None) == (ts.utcoffset() is None)


class FactBook:
    """Collects facts and `stale:<source>` markers for one moment (`asof`).

    Args:
        asof: The moment the facts describe; a source's age is measured from it.

    Invariants:
        - A later `add` under an existing id replaces the earlier fact.
        - `num`, `cat` and `text` record nothing for an absent value: no fact, no marker. Only
          `fresh_at` (or `stale`) writes a stale marker, so a dark source is named once.
        - A value that is blank once whitespace is collapsed is absent.
    """

    def __init__(self, asof: dt.datetime) -> None:
        self.asof: dt.datetime = asof
        self.facts: dict[str, Fact] = {}

    def fresh_at(self, source: str, ts: object, max_age_s: float) -> bool:
        """True when `ts` is within `max_age_s` of `asof`; otherwise records `stale:<source>`.

        Args:
            source: The input's name; the marker's id is `stale:<source>`.
            ts: When the input was produced: a `datetime` as aware as `asof` (both with a
                timezone or both without). Anything else, a naive time against an aware
                `asof` included, reads "no data".
            max_age_s: The source's window in seconds.

        Returns:
            Whether the input may be read. A missing time reads "no data"; an old one, its age
            in whole minutes.

        Raises:
            pydantic.ValidationError: When `stale:<source>` is not a slot id (a source with a
                digit or an upper-case letter), and only when a marker is written.
        """
        age = (self.asof - ts).total_seconds() if _comparable(ts, self.asof) else None
        if age is not None and age <= max_age_s:
            return True
        self.stale(source, "no data" if age is None else f"last update {round(age / 60)} min old", ts)
        return False

    def stale(self, source: str, why: str, ts: object = None) -> None:
        """Record `stale:<source>` with the reason a reader sees (`why`).

        Raises:
            pydantic.ValidationError: When `stale:<source>` is not a slot id.
        """
        self.add(f"stale:{source}", STALE_FAMILY, source, "text", None, why, ts)

    def add(
        self,
        fid: str,
        family: str,
        source: str,
        kind: Kind,
        value: float | str | None,
        rendered: str,
        ts: object = None,
        url: str | None = None,
    ) -> None:
        """Record one fact; a `ts` that is not a `datetime` is stored as None.

        Raises:
            pydantic.ValidationError: For an id outside `slots.ID`.
        """
        self.facts[fid] = Fact(
            id=fid,
            family=family,
            source=source,
            kind=kind,
            value=value,
            rendered=rendered,
            ts=ts if isinstance(ts, dt.datetime) else None,
            url=url,
        )

    def num(
        self, fid: str, family: str, source: str, kind: Kind, v: object, fmt: Callable[[float], str], ts: object
    ) -> None:
        """Record `v` as a number rendered by `fmt`; nothing when `v` is not a finite number."""
        x = _finite(v)
        if x is not None:
            self.add(fid, family, source, kind, x, fmt(x), ts)

    def cat(self, fid: str, family: str, source: str, v: object, ts: object) -> None:
        """Record `v` as a label, rendered as itself; nothing when `v` is None or blank."""
        if v is not None and str(v).strip():
            self.add(fid, family, source, "category", str(v), str(v), ts)

    def text(self, fid: str, family: str, source: str, v: object, ts: object, url: str | None = None) -> None:
        """Record `v` as text, whitespace collapsed and cut to `TEXT_MAX`; nothing when blank."""
        s = "" if v is None else " ".join(str(v).split())[:TEXT_MAX]
        if s:
            self.add(fid, family, source, "text", s, s, ts, url)

    def rendered(self) -> dict[str, str]:
        """Every fact's rendered text by id: the map `slots.fill` and `slots.problems` read."""
        return {i: f.rendered for i, f in self.facts.items()}

    def names(self) -> dict[str, float]:
        """The numeric facts by id: the names `derive.recheck(facts=...)` evaluates an op over.

        Returns:
            Every `level` and `number` fact whose id is a name an op chain can write: no `:`,
            since an op's text after a colon is a comment (`derive.COMMENT`). A `stale:<source>`
            marker is never a number, so it is never a name.
        """
        return {
            i: float(f.value)
            for i, f in self.facts.items()
            if f.kind in _NUMERIC and isinstance(f.value, float) and i.isidentifier()
        }


__all__ = ["STALE_FAMILY", "TEXT_MAX", "Fact", "FactBook", "Kind"]
