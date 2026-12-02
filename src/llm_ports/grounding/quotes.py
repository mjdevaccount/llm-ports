"""Quote-grounded extraction: keep an item only when its quote is in the source and its value is in the quote.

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

Rationale: ADR-0049.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field

from llm_ports.grounding.numbers import canon, digits

#: The abstain names `quote_abstain` returns, in check order.
QUOTE_ABSTAINS: tuple[str, ...] = ("ungrounded_quote", "no_value", "ungrounded_value")

_WS = re.compile(r"\s+")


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


__all__ = ["QUOTE_ABSTAINS", "Kept", "keep_grounded", "normalize", "quote_abstain"]
