"""holdout: the seeded per-stratum split a prompt tuner never trains on. Its whole value is that it is
the SAME split every run: a split that moves with input order or process grades a candidate on items
it was tuned on."""

from __future__ import annotations

import random
from typing import Any

import pytest

from llm_ports.evals.golden import HOLDOUT_SHARE, holdout


def _items(n: int, stratum: str | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [{"id": f"{stratum or 'x'}-{i:03d}"} for i in range(n)]
    if stratum is not None:
        for it in items:
            it["stratum"] = stratum
    return items


def _ids(items: list[Any]) -> list[str]:
    return [str(i["id"]) for i in items]


def test_the_same_seed_gives_the_same_split_whatever_order_the_items_arrive_in() -> None:
    items = _items(20, "a") + _items(15, "b") + _items(10)
    shuffled = list(items)
    random.Random(7).shuffle(shuffled)
    assert _ids(holdout(items, seed=1)) == _ids(holdout(shuffled, seed=1))


def test_the_split_is_pinned_across_releases() -> None:
    # a change to the draw (order of groups, sort key, rounding) would move every consumer's
    # holdout under it; this pins the draw itself, not just its determinism within one process
    assert _ids(holdout(_items(10, "a"), seed=20260927)) == ["a-003", "a-007"]


def test_a_different_seed_gives_a_different_split() -> None:
    items = _items(50, "a")
    assert _ids(holdout(items, seed=1)) != _ids(holdout(items, seed=2))


def test_each_stratum_holds_out_its_share_and_at_least_one() -> None:
    items = _items(20, "a") + _items(10, "b") + _items(1, "c")
    out = holdout(items, seed=3)
    by: dict[str, int] = {}
    for it in out:
        by[str(it["stratum"])] = by.get(str(it["stratum"]), 0) + 1
    assert by == {"a": round(20 * HOLDOUT_SHARE), "b": round(10 * HOLDOUT_SHARE), "c": 1}


def test_an_item_without_the_stratum_key_falls_in_the_default_stratum() -> None:
    out = holdout(_items(10), seed=3, default_stratum="rest")
    assert len(out) == 2 and all("stratum" not in it for it in out)


def test_the_stratum_key_and_share_are_the_callers() -> None:
    items = [{"id": f"i{n}", "kind": "k" if n % 2 else "j"} for n in range(20)]
    out = holdout(items, seed=5, share=0.5, stratum="kind")
    assert sorted(str(it["kind"]) for it in out) == ["j"] * 5 + ["k"] * 5


def test_the_result_is_ordered_by_id_and_is_a_subset() -> None:
    items = _items(30, "a")
    out = holdout(items, seed=9)
    assert _ids(out) == sorted(_ids(out)) and set(_ids(out)) <= set(_ids(items))


def test_an_item_without_an_id_is_refused() -> None:
    with pytest.raises(KeyError):
        holdout([{"stratum": "a"}], seed=1)


def test_no_items_hold_out_nothing() -> None:
    assert holdout([], seed=1) == []
