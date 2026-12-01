"""`evals.judge` rules as data: the `extends:` chain, drops, refusals, and the lines a judge reads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import yaml

from llm_ports.evals.judge import RulesInvalid, code_checked, judge_lines, render_rule, resolve_rules

BASE = """
rules:
  - {id: A1, rule: "A field named stance states a view, not a fact."}
  - {id: A2, rule: "Old wording.", check: code}
equivalences:
  - {id: E1, what: "'vol' means volatility here.", example: "vol rose"}
"""
CHILD = """
extends: base.yaml
rules:
  - {id: A2, rule: "New wording, judge-readable."}
  - {id: B1, premise: "a quote field echoes its input", licensed: "the echo", never: ["a new number", "a date"]}
dropped:
  - {id: E1}
"""
GRAND = """
extends: child.yaml
rules:
  - {id: C1, rule: "Two hops up the chain still resolves.", fixture: "case:secret-gold-id", note: "see gold"}
"""


def _reader(files: Mapping[str, str]) -> Any:
    def read(name: str) -> object:
        return yaml.safe_load(files[name])

    return read


FILES = {"base.yaml": BASE, "child.yaml": CHILD, "grand.yaml": GRAND}


def test_a_child_replaces_by_id_and_drops() -> None:
    base = resolve_rules("base.yaml", _reader(FILES)).rules
    child = resolve_rules("child.yaml", _reader(FILES)).rules
    assert set(base) == {"A1", "A2", "E1"}
    assert set(child) == {"A1", "A2", "B1"}
    assert child["A2"]["rule"] == "New wording, judge-readable."
    grand = resolve_rules("grand.yaml", _reader(FILES))
    assert set(grand.rules) == {"A1", "A2", "B1", "C1"}
    assert (grand.name, grand.doc["extends"]) == ("grand.yaml", "child.yaml")


@pytest.mark.parametrize(
    ("files", "needle"),
    [
        ({"a.yaml": "rules:\n  - {id: R1}\n  - {id: R1}\n"}, "twice"),
        ({"a.yaml": "extends: b.yaml\n", "b.yaml": "extends: a.yaml\n"}, "cycle: a.yaml -> b.yaml -> a.yaml"),
        ({"a.yaml": "rules:\n  - {id: R1}\ndropped:\n  - {id: R2}\n"}, "drops R2"),
        ({"a.yaml": "rules:\n  - {rule: no id}\n"}, "has no id"),
        ({"a.yaml": "- just a list\n"}, "not a mapping"),
    ],
    ids=["duplicate", "cycle", "drop-nothing", "no-id", "not-a-mapping"],
)
def test_a_bad_document_is_refused_by_name(files: dict[str, str], needle: str) -> None:
    with pytest.raises(RulesInvalid, match=needle):
        resolve_rules("a.yaml", _reader(files))


def test_a_missing_parent_raises_what_the_reader_raises() -> None:
    with pytest.raises(KeyError, match=r"gone\.yaml"):
        resolve_rules("a.yaml", _reader({"a.yaml": "extends: gone.yaml\n"}))


def test_a_rules_invalid_is_a_value_error() -> None:
    assert issubclass(RulesInvalid, ValueError)


def test_render_writes_every_part_in_order_on_one_line() -> None:
    line = render_rule(
        "B1",
        {
            "premise": "a quote\n   field echoes",
            "what": "W.",
            "text": "T",
            "claims": "c",
            "unless": "u",
            "example": "e",
            "licensed": "l",
            "never": ["n1", "n2"],
            "label": "lab",
        },
    )
    assert line == (
        "B1: When a quote field echoes. W. T. Never claim: c. unless u. e.g. e. Allowed: l. Never: n1 | n2. Label: lab."
    )
    assert render_rule("R", {"rule": "r", "text": "ignored"}) == "R: r."


def test_judge_lines_skip_code_checked_rules_and_never_quote_a_fixture() -> None:
    rules = resolve_rules("grand.yaml", _reader(FILES)).rules
    lines = judge_lines(rules)
    heads = [line.split(":", 1)[0] for line in lines]
    assert heads == ["A1", "A2", "B1", "C1"]
    base_lines = judge_lines(resolve_rules("base.yaml", _reader(FILES)).rules)
    assert [line.split(":", 1)[0] for line in base_lines] == ["A1", "E1"]
    assert "secret-gold-id" not in "\n".join(lines)
    assert judge_lines(list(rules.items())) == lines


@pytest.mark.parametrize(("check", "by_code"), [("code", True), ("code:dates", True), ("judge", False), (None, False)])
def test_code_checked(check: str | None, by_code: bool) -> None:
    assert code_checked({"check": check}) is by_code
