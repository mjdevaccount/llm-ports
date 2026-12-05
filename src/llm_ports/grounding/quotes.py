"""Verbatim against a source, both ways: a quote must be in it, a restatement must not copy it.

Quote-grounded extraction keeps an item only when its quote is in the source and its value is in
the quote. A restatement is the other direction: text written in the writer's own words from a
source it must not copy, refused when it shares too long a run of words with any source span
(`overlap`, `restate_problems`, `restate_check`).

A model that extracts items from a document (a figure and the sentence that states it) is asked to
copy the sentence. This module decides whether to believe it, with no model in the loop:

1. the quote, whitespace-normalised, is a substring of the normalised source -> `ungrounded_quote`
2. the item carries a value                                                 -> `no_value`
3. every value is in the quote BY VALUE (`numbers.canon`: "7,475" is 7475)   -> `ungrounded_value`

Each refusal is a named abstain, and `keep_grounded` counts every one by name, so an item is never
dropped silently. The consumer adds its own checks after these (attribution, wording, mapping) as
further abstain names in the same count.

Invariants:
    - Never raises; pure, no I/O.
    - A quote is compared after whitespace normalisation only: no case folding, no punctuation
      changes. "Verbatim" means the model's characters are the source's characters.
    - A value is compared by value, never as text, so a thousands separator or a trailing decimal
      zero in either the quote or the value does not decide the outcome.
    - `keep_grounded` keeps the first of two items with the same key and counts the rest under
      its `duplicate` name.
    - `overlap` compares WORDS, case-folded, with punctuation and every token holding a digit
      removed: a figure is a fact a restatement may repeat, never wording it copied. It is
      exact (no sampling, no hashing), so the same text and sources give the same numbers.
    - `restate_problems` is empty exactly when the `OverlapLimit` is usable and `overlap` is
      within it; an unusable limit (a NaN, a share above 1) is a problem, never a pass.

Rationale: ADR-0049 (quotes), ADR-0059 (restatements).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from llm_ports.grounding._belt import Problem
from llm_ports.grounding.numbers import canon, digits

#: The abstain names `quote_abstain` returns, in check order.
QUOTE_ABSTAINS: tuple[str, ...] = ("ungrounded_quote", "no_value", "ungrounded_value")

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+")
_HAS_DIGIT = re.compile(r"\d")


def normalize(text: str | None) -> str:
    """Return `text` with every whitespace run collapsed to one space and the ends stripped.

    Args:
        text: Any text; None reads as empty.

    Returns:
        The normalised text. Never raises.
    """
    return _WS.sub(" ", text or "").strip()


def quote_abstain(source_norm: str, quote: str | None, value: float | None, *more: float) -> str | None:
    """Check one extracted item against its source.

    Args:
        source_norm: The source text, already `normalize`d (normalise once per document).
        quote: The model's quote for the item.
        value: The item's value; None is `no_value`.
        *more: Further values the quote must also carry (the far edge of a range).

    Returns:
        None when the item is grounded, else the first failing abstain name in
        `QUOTE_ABSTAINS`. Never raises.
    """
    q = normalize(quote)
    if not q or q not in source_norm:
        return "ungrounded_quote"
    if value is None:
        return "no_value"
    found = digits(q)
    if any(canon(f"{v}") not in found for v in (value, *more)):
        return "ungrounded_value"
    return None


@dataclass
class Kept[K]:
    """What survived a grounding pass, and why each of the rest did not.

    Attributes:
        kept: The grounded items, in input order, first of each key.
        abstain: Every refused item, counted by its abstain name.
    """

    kept: list[K] = field(default_factory=list)
    abstain: Counter[str] = field(default_factory=Counter[str])


def keep_grounded[I, K](
    items: Iterable[I],
    check: Callable[[I], K | str],
    *,
    key: Callable[[K], Hashable] | None = None,
    duplicate: str = "duplicate",
) -> Kept[K]:
    """Run `check` over every item, keep what it grounds, and count every abstain by name.

    Args:
        items: The extracted items.
        check: Returns the grounded form of an item (never a `str`), or an abstain name.
        key: Identifies a restatement: a later grounded item with a key already kept is counted
            under `duplicate` instead of kept. None keeps every grounded item.
        duplicate: The abstain name a restatement is counted under.

    Returns:
        The kept items and the abstain count. Never raises unless `check` or `key` does.
    """
    out: Kept[K] = Kept()
    seen: set[Hashable] = set()
    for item in items:
        got = check(item)
        if isinstance(got, str):
            out.abstain[got] += 1
            continue
        if key is not None:
            k = key(got)
            if k in seen:
                out.abstain[duplicate] += 1
                continue
            seen.add(k)
        out.kept.append(got)
    return out


def words(text: str | None) -> list[str]:
    """Return the words `overlap` compares: case-folded, punctuation dropped, no token with a digit.

    Args:
        text: Any text; None reads as empty.

    Returns:
        The words in order. Never raises.
    """
    return [w for w in _WORD.findall((text or "").casefold()) if not _HAS_DIGIT.search(w)]


@dataclass(frozen=True)
class OverlapLimit:
    """How much of a source a restatement may share, declared with the source it protects.

    Attributes:
        n: The word n-gram length `share` counts (at least 2).
        max_share: The most of the text's n-grams that may occur in any source, 0 to 1.
        max_run: The longest run of consecutive words the text may share with one source span.

    Invariants:
        - Both bounds are inclusive: a text AT a bound passes, one word past it fails.
        - `problems` is empty exactly when the three fields are usable.
    """

    n: int
    max_share: float
    max_run: int

    def problems(self) -> list[str]:
        """List what makes this limit unusable (empty = usable). Never raises."""
        out: list[str] = []
        if self.n < 2:
            out.append(f"n must be at least 2, got {self.n}")
        if not 0.0 <= self.max_share <= 1.0:  # a NaN fails this too
            out.append(f"max_share must be within 0..1, got {self.max_share}")
        if self.max_run < 1:
            out.append(f"max_run must be at least 1, got {self.max_run}")
        return out


@dataclass(frozen=True)
class Overlap:
    """How much a text shares with its sources, word for word.

    Attributes:
        words: The words of the text compared (`words`).
        share: The fraction of the text's word n-grams (positions, so a repeat counts twice) that
            occur in some source; 0.0 for a text shorter than `n` words.
        run: The longest run of consecutive words the text shares with one source.
        source: The index of the source holding that run; None when `run` is 0.
    """

    words: int
    share: float
    run: int
    source: int | None

    def within(self, limit: OverlapLimit) -> bool:
        """Say whether this overlap is inside `limit` (both bounds inclusive)."""
        return self.share <= limit.max_share and self.run <= limit.max_run


def _grams(ws: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]


def overlap(text: str | None, sources: Iterable[str | None], *, n: int) -> Overlap:
    """Measure how much `text` copies `sources`: the n-gram share and the longest shared word run.

    The run is `difflib.SequenceMatcher.find_longest_match` over word lists with `autojunk` off,
    so a word frequent in a long source is still matched (the default heuristic would skip it).

    Args:
        text: The restatement.
        sources: The source spans it was written from.
        n: The n-gram length for `share` (values below 2 read as 2).

    Returns:
        The `Overlap`. Never raises.
    """
    n = max(2, n)
    tw = words(text)
    srcs = [words(s) for s in sources]
    pool: set[tuple[str, ...]] = set()
    for sw in srcs:
        pool.update(_grams(sw, n))
    grams = _grams(tw, n)
    share = sum(g in pool for g in grams) / len(grams) if grams else 0.0
    run, at = 0, None
    for i, sw in enumerate(srcs):
        if not tw or not sw:
            continue
        m = SequenceMatcher(None, tw, sw, autojunk=False).find_longest_match(0, len(tw), 0, len(sw))
        if m.size > run:
            run, at = m.size, i
    return Overlap(words=len(tw), share=share, run=run, source=at)


def restate_problems(
    text: str | None, sources: Iterable[str | None], limit: OverlapLimit, *, path: str = "text"
) -> list[Problem]:
    """Return why `text` is not a restatement of `sources` under `limit`; empty when it is.

    Args:
        text: The restatement.
        sources: The source spans it was written from.
        limit: The source's declared limit.
        path: The answer part the problems name.

    Returns:
        At most two `Problem`s, worded for one re-ask (a run too long, a share too high), or one
        naming an unusable limit. The words of the run are never quoted back, so a problem line
        does not carry source text. Never raises.
    """
    bad = limit.problems()
    if bad:
        return [Problem(path, "the overlap limit is unusable, so the text cannot be checked", "; ".join(bad))]
    got = overlap(text, sources, n=limit.n)
    out: list[Problem] = []
    if not got.run <= limit.max_run:
        out.append(
            Problem(
                path,
                "copies a run of words from a source; restate it in your own words",
                f"{got.run} words in a row from source {got.source}, at most {limit.max_run}",
            )
        )
    if not got.share <= limit.max_share:
        out.append(
            Problem(
                path,
                "shares too many word sequences with its sources; restate it in your own words",
                f"{got.share:.0%} of {limit.n}-word sequences, at most {limit.max_share:.0%}",
            )
        )
    return out


def restate_check[T](
    sources: Sequence[str | None], limit: OverlapLimit, *, text_of: Callable[[T], str | None], path: str = "text"
) -> Callable[[T], list[Problem]]:
    """Build a check for `call.verified` that refuses an answer copying its sources.

    `verified` runs it as the call's validator, so an answer that copies earns a re-ask with the
    problems, and one that still copies after the last attempt ends `rejected`, never shipped.

    Args:
        sources: The source spans the answer was written from.
        limit: The source's declared limit.
        text_of: Reads the restatement out of an answer.
        path: The answer part the problems name.

    Returns:
        A pure function from an answer to its problems (empty = it restates). It raises only
        what `text_of` raises.
    """
    held = tuple(sources)

    def check(answer: T) -> list[Problem]:
        return restate_problems(text_of(answer), held, limit, path=path)

    return check


__all__ = [
    "QUOTE_ABSTAINS",
    "Kept",
    "Overlap",
    "OverlapLimit",
    "keep_grounded",
    "normalize",
    "overlap",
    "quote_abstain",
    "restate_check",
    "restate_problems",
    "words",
]
