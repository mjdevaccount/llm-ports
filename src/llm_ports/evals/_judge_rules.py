"""Judge rules as data: a rules document, its `extends:` chain, and the lines a judge can apply by reading.

A judge's generic laws are `judge.rubric`'s. What follows from one consumer's inputs (what a field
means, which equivalences hold) is that consumer's, kept as data: a document of `rules:` and
`equivalences:` entries, each with an `id`. A document may `extends:` another (a child's rule
replaces its parent's of the same id) and `dropped:` an inherited id.

    rules = resolve_rules("child.yaml", read=lambda name: yaml.safe_load(files[name]))
    lines = judge_lines(rules.rules)   # or render_rule(rid, rule) one at a time

The consumer owns where documents live and how they are parsed (`read`), and which roles get
which rules.

Not rendered by `judge_lines`, on purpose: a rule whose `check` is `code` or `code:<...>` (code
computes it; a judge is never asked to do arithmetic, compare dates or match strings). Keys a
rendered line never quotes: anything but `premise`, `what`, `rule`/`text`, `claims`, `unless`,
`example`, `licensed`, `never`, `label`; so a `fixture` or `note` citing gold case ids never
reaches a judge's rubric.

Invariants:
    - `resolve_rules` raises `RulesInvalid` (a `ValueError`) naming the document for a document
      that is not a mapping, an entry with no id, an id twice in one document, a cycle, or a drop
      of an id no document in the chain defines; a missing document raises what `read` raises.
    - Everything else is pure and never raises on a well-formed document.

Rationale: ADR-0047.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: The sections of a rules document that hold id'd entries.
RULE_SECTIONS: tuple[str, ...] = ("rules", "equivalences")

#: Reads one rules document by name (parsed: a mapping).
ReadRules = Callable[[str], object]


class RulesInvalid(ValueError):
    """A rules document, or its chain, is malformed; the message names the document."""


@dataclass(frozen=True, slots=True)
class RuleSet:
    """One resolved rules document.

    Attributes:
        name: The document's name.
        rules: Every rule by id, the `extends:` chain applied (parents first, then this document,
            then its drops).
        doc: The document's own top level, as read.
    """

    name: str
    rules: Mapping[str, Mapping[str, Any]]
    doc: Mapping[str, Any]


def _own_rules(name: str, doc: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for section in RULE_SECTIONS:
        for rule in doc.get(section) or ():
            rid = rule.get("id") if isinstance(rule, Mapping) else None
            if not rid:
                raise RulesInvalid(f"{name}: a {section} entry has no id")
            if rid in out:
                raise RulesInvalid(f"{name}: rule id {rid} twice")
            out[rid] = rule
    return out


def resolve_rules(name: str, read: ReadRules) -> RuleSet:
    """Resolve a rules document over its `extends:` chain.

    Args:
        name: The document to resolve.
        read: Returns the parsed document for a name.

    Returns:
        The resolved rule set.

    Raises:
        RulesInvalid: On a malformed document or chain (module docstring).
    """
    return _resolve(name, read, ())


def _resolve(name: str, read: ReadRules, _chain: tuple[str, ...]) -> RuleSet:
    if name in _chain:
        raise RulesInvalid(f"extends cycle: {' -> '.join((*_chain, name))}")
    doc = read(name)
    if not isinstance(doc, Mapping):
        raise RulesInvalid(f"{name}: not a mapping")
    merged: dict[str, Mapping[str, Any]] = {}
    if parent := doc.get("extends"):
        merged.update(_resolve(str(parent), read, (*_chain, name)).rules)
    merged.update(_own_rules(name, doc))
    for gone in doc.get("dropped") or ():
        rid = str(gone.get("id") if isinstance(gone, Mapping) else gone)
        if merged.pop(rid, None) is None:
            raise RulesInvalid(f"{name}: drops {rid}, which no file in its chain defines")
    return RuleSet(name, merged, doc)


def _flat(value: Any) -> str:
    """One line: a folded scalar keeps its source line breaks and indents; a list joins on ` | `."""
    if isinstance(value, (list, tuple)):
        return " | ".join(_flat(v) for v in value)
    return re.sub(r"\s+", " ", str(value)).strip()


def code_checked(rule: Mapping[str, Any]) -> bool:
    """Return whether code, not a judge, checks this rule (`check: code` or `check: code:<...>`)."""
    check = str(rule.get("check") or "")
    return check == "code" or check.startswith("code:")


#: (key, prefix) in the order `render_rule` writes them; `rule` falls back to `text`.
_PARTS: tuple[tuple[str, str], ...] = (
    ("premise", "When "),
    ("what", ""),
    ("rule", ""),
    ("claims", "Never claim: "),
    ("unless", "unless "),
    ("example", "e.g. "),
    ("licensed", "Allowed: "),
    ("never", "Never: "),
    ("label", "Label: "),
)


def render_rule(rid: str, rule: Mapping[str, Any]) -> str:
    """Render one rule as `<id>: <what it says>. <what it licenses>. <what it never allows>.`.

    Args:
        rid: The rule's id.
        rule: The rule's entry.

    Returns:
        One line. Never raises.
    """
    parts: list[str] = []
    for key, prefix in _PARTS:
        value = (rule.get("rule") or rule.get("text")) if key == "rule" else rule.get(key)
        if value:
            parts.append(f"{prefix}{_flat(value)}")
    return f"{rid}: " + ". ".join(p.rstrip(".") for p in parts) + "."


def judge_lines(rules: Mapping[str, Mapping[str, Any]] | Iterable[tuple[str, Mapping[str, Any]]]) -> tuple[str, ...]:
    """Render every rule a judge can apply by reading, in order, skipping code-checked ones.

    Args:
        rules: Rules by id (a mapping, or (id, rule) pairs).

    Returns:
        One rendered line per judge-readable rule. Never raises.
    """
    pairs = rules.items() if isinstance(rules, Mapping) else rules
    return tuple(render_rule(rid, r) for rid, r in pairs if not code_checked(r))


__all__ = [
    "RULE_SECTIONS",
    "ReadRules",
    "RuleSet",
    "RulesInvalid",
    "code_checked",
    "judge_lines",
    "render_rule",
    "resolve_rules",
]
