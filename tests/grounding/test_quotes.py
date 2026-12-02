"""`grounding.quotes`: an item is kept only when its quote is verbatim and its value is in the quote."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from llm_ports.grounding import quotes

SOURCE = quotes.normalize("Line one.\n\n  The ceiling is 7,475 to 7,480 today.\nThe floor  is 7400.")


@pytest.mark.parametrize(
    ("quote", "value", "more", "want"),
    [
        ("The ceiling is 7,475 to 7,480 today.", 7475.0, (7480.0,), None),
        ("The floor is 7400.", 7400, (), None),
        ("the floor is 7400.", 7400, (), "ungrounded_quote"),
        ("The floor is 7401.", 7401, (), "ungrounded_quote"),
        ("", 7400, (), "ungrounded_quote"),
        (None, 7400, (), "ungrounded_quote"),
        ("The floor is 7400.", None, (), "no_value"),
        ("The floor is 7400.", 7410, (), "ungrounded_value"),
        ("The ceiling is 7,475 to 7,480 today.", 7475.0, (7490.0,), "ungrounded_value"),
    ],
)
def test_quote_abstain_checks_in_order(
    quote: str | None, value: float | None, more: tuple[float, ...], want: str | None
) -> None:
    assert quotes.quote_abstain(SOURCE, quote, value, *more) == want


def test_a_quote_split_across_lines_is_still_verbatim() -> None:
    assert quotes.quote_abstain(SOURCE, "The ceiling\nis 7,475   to 7,480 today.", 7475) is None


def test_every_returned_name_is_declared() -> None:
    got = {
        quotes.quote_abstain(SOURCE, "nope", 1),
        quotes.quote_abstain(SOURCE, "The floor is 7400.", None),
        quotes.quote_abstain(SOURCE, "The floor is 7400.", 1),
    }
    assert got == set(quotes.QUOTE_ABSTAINS)


@dataclass(frozen=True)
class _Item:
    quote: str
    value: float | None


def _check(item: _Item) -> tuple[str, float] | str:
    why = quotes.quote_abstain(SOURCE, item.quote, item.value)
    return why if why is not None else (quotes.normalize(item.quote), float(item.value or 0))


def test_keep_grounded_counts_every_abstain_by_name() -> None:
    items = [
        _Item("The floor is 7400.", 7400),
        _Item("The floor is 7400.", 7400.0),
        _Item("invented", 1),
        _Item("The floor is 7400.", None),
        _Item("The floor is 7400.", 7),
    ]
    got = quotes.keep_grounded(items, _check, key=lambda g: g[1], duplicate="restated")
    assert got.kept == [("The floor is 7400.", 7400.0)]
    assert got.abstain == {"restated": 1, "ungrounded_quote": 1, "no_value": 1, "ungrounded_value": 1}
    assert len(got.kept) + sum(got.abstain.values()) == len(items)


def test_keep_grounded_without_a_key_keeps_restatements() -> None:
    items = [_Item("The floor is 7400.", 7400), _Item("The floor is 7400.", 7400)]
    assert len(quotes.keep_grounded(items, _check).kept) == 2
