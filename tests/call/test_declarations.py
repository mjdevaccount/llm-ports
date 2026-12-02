"""`call.roles` declarations: shadow gates and grounding modes against the registered roles."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from llm_ports.call import roles


@dataclass(frozen=True)
class _R:
    name: str
    graders: tuple[str, ...] = ()
    gates: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Res:
    outcome: str
    reason: str | None = None


def test_enforced_reads_the_gates_off_the_roles() -> None:
    rs = [_R("a.b", graders=("g",), gates=("g",)), _R("c.d", graders=("g",))]
    assert roles.enforced(rs) == {"a.b": ("g",)}


def test_shadow_gates_reads_the_table() -> None:
    table = {"a.b": ("g",)}
    assert roles.shadow_gates(table, "a.b") == ("g",)
    assert roles.shadow_gates(table, "no.such") == ()


@pytest.mark.parametrize(
    ("res", "want"),
    [
        (_Res("invalid", "gate: g: an unlicensed figure"), True),
        (_Res("invalid", "schema: missing field"), False),
        (_Res("invalid", None), False),
        (_Res("request_fault", "gate: g is not in the grader table"), False),
        (_Res("ok"), False),
    ],
)
def test_refused_is_only_a_gate_refusal(res: _Res, want: bool) -> None:
    assert roles.refused(res) is want


def test_the_gate_prefix_is_the_one_the_gate_writes() -> None:
    from llm_ports.call import _gate

    assert roles.GATE_PREFIX == "gate:"
    assert _gate.GATE_PREFIX is roles.GATE_PREFIX


@pytest.mark.parametrize(
    ("table", "rs", "want"),
    [
        ({"a.b": ("g",)}, [], "a.b: shadow-gated but not registered"),
        ({"a.b": ("g",)}, [_R("a.b", graders=("h",))], "a.b: shadow gate 'g' is not among its graders"),
        (
            {"a.b": ("g",)},
            [_R("a.b", graders=("g",), gates=("g",))],
            "a.b: 'g' is both a shadow gate and an enforced one",
        ),
    ],
)
def test_the_shadow_guard_fires(table: dict[str, tuple[str, ...]], rs: list[_R], want: str) -> None:
    assert roles.shadow_problems(table, rs) == [want]


def test_the_shadow_guard_is_silent_on_a_consistent_table() -> None:
    rs = [_R("a.b", graders=("g", "h")), _R("c.d", graders=("g",), gates=("g",))]
    assert roles.shadow_problems({"a.b": ("g",)}, rs) == []


@pytest.mark.parametrize(
    ("table", "names", "want"),
    [
        ({"a.b": "slots"}, ["a.b", "c.d"], "c.d: registered but undeclared"),
        ({"a.b": "slots", "x.y": "graded"}, ["a.b"], "x.y: declared but not registered"),
        ({"a.b": "none"}, ["a.b"], "a.b: 'none' needs a why"),
        ({"a.b": "none:  "}, ["a.b"], "a.b: 'none' needs a why"),
        ({"a.b": "grounded"}, ["a.b"], "a.b: unknown mode 'grounded'"),
        ({"a.b": "slots:extra"}, ["a.b"], "a.b: unknown mode 'slots:extra'"),
    ],
)
def test_the_grounding_guard_fires(table: dict[str, str], names: list[str], want: str) -> None:
    assert want in roles.grounding_problems(table, names)


def test_every_mode_with_a_why_on_none_is_consistent() -> None:
    table = {f"r.{m}": m for m in roles.GROUNDING_MODES - {"none"}} | {"r.none": "none: shows no figure"}
    assert roles.grounding_problems(table, table) == []


def test_grounding_mode_reads_the_word() -> None:
    table = {"a.b": "none: shows no figure", "c.d": "gated", "e.f": "grounded"}
    assert roles.grounding_mode(table, "a.b") == "none"
    assert roles.grounding_mode(table, "c.d") == "gated"
    assert roles.grounding_mode(table, "e.f") is None
    assert roles.grounding_mode(table, "no.such") is None


def test_by_grounding_mode_groups_the_table() -> None:
    table = {"a.b": "slots", "c.d": "graded", "e.f": "graded", "g.h": "none: no figure"}
    assert roles.by_grounding_mode(table, "graded") == {"c.d", "e.f"}
    assert roles.by_grounding_mode(table, "none") == {"g.h"}
    assert roles.by_grounding_mode(table, "spans") == frozenset()
