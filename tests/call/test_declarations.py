"""`call.roles` declarations: shadow gates and grounding modes against the registered roles."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from llm_ports.call import roles
from llm_ports.grounding.quotes import OverlapLimit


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


LIM = OverlapLimit(n=4, max_share=0.25, max_run=8)
USAGE = {
    "docs": roles.Usage("cite"),
    "notes": roles.Usage("cite_optional"),
    "essays": roles.Usage("restate", LIM),
}
READS = {"qa.answer": ("docs",), "qa.notes": ("notes",), "blog.write": ("essays",)}
MODES = {"qa.answer": "spans", "qa.notes": "slots", "blog.write": "graded"}


def test_a_consistent_usage_table_has_no_problems() -> None:
    assert roles.usage_problems(USAGE, READS, MODES) == []


@pytest.mark.parametrize(
    ("table", "reads", "modes", "want"),
    [
        ({**USAGE, "essays": roles.Usage("restate")}, READS, MODES, "essays: 'restate' needs an OverlapLimit"),
        (
            {**USAGE, "docs": roles.Usage("cite", LIM)},
            READS,
            MODES,
            "docs: an OverlapLimit belongs to 'restate', not 'cite'",
        ),
        (
            {**USAGE, "essays": roles.Usage("restate", OverlapLimit(n=1, max_share=0.2, max_run=5))},
            READS,
            MODES,
            "essays: n must be at least 2, got 1",
        ),
        ({**USAGE, "x": roles.Usage("paraphrase")}, READS, MODES, "x: unknown usage 'paraphrase'"),  # type: ignore[arg-type]  # an unknown word must be caught
        ({**USAGE, "old": roles.Usage("cite")}, READS, MODES, "old: declared but no role reads it"),
        (USAGE, {**READS, "qa.more": ("wiki",)}, MODES, "qa.more: reads 'wiki', which declares no usage"),
        (
            USAGE,
            READS,
            {**MODES, "qa.answer": "graded"},
            "qa.answer: reads cited 'docs' under mode 'graded'; a cited source needs one of ['slots', 'spans']",
        ),
        (
            USAGE,
            {**READS, "mix.both": ("docs", "essays")},
            {**MODES, "mix.both": "spans"},
            "mix.both: reads both a cited and a restated source; split the role",
        ),
    ],
)
def test_the_usage_guard_fires(
    table: dict[str, roles.Usage], reads: dict[str, tuple[str, ...]], modes: dict[str, str], want: str
) -> None:
    assert want in roles.usage_problems(table, reads, modes)


def test_usage_of_is_the_strictest_source_and_the_tightest_limit() -> None:
    table = {**USAGE, "more": roles.Usage("restate", OverlapLimit(n=6, max_share=0.1, max_run=12))}
    reads = {"r.one": ("docs",), "r.two": ("notes", "docs"), "r.three": ("essays", "more"), "r.none": ("x",)}
    assert roles.usage_of(table, reads, "r.one") == roles.Usage("cite")
    assert roles.usage_of(table, reads, "r.two") == roles.Usage("cite")
    assert roles.usage_of(table, reads, "r.three") == roles.Usage("restate", OverlapLimit(4, 0.1, 8))
    assert roles.usage_of(table, reads, "r.none") is None
    assert roles.usage_of(table, reads, "no.such") is None


def test_a_mixed_role_is_held_to_restate() -> None:
    got = roles.usage_of(USAGE, {"mix": ("docs", "essays")}, "mix")
    assert got == roles.Usage("restate", LIM)


@pytest.mark.parametrize(
    ("usage", "requested", "want"),
    [
        (roles.Usage("cite"), False, True),
        (roles.Usage("cite"), True, True),
        (roles.Usage("cite_optional"), False, False),
        (roles.Usage("cite_optional"), True, True),
        (roles.Usage("restate", LIM), True, False),
        (None, True, True),
        (None, False, False),
    ],
)
def test_prints_citations_is_the_sources_call(usage: roles.Usage | None, requested: bool, want: bool) -> None:
    assert roles.prints_citations(usage, requested) is want


def test_by_usage_groups_the_readers() -> None:
    assert roles.by_usage(USAGE, READS, "restate") == {"blog.write"}
    assert roles.by_usage(USAGE, READS, "cite") == {"qa.answer"}
    assert roles.CITING_MODES <= roles.GROUNDING_MODES


def test_a_one_shot_iterable_of_sources_is_read_once_per_check() -> None:
    reads = {"qa": (s for s in ["docs", "wiki"])}
    got = roles.usage_problems(USAGE, reads, {"qa": "graded"})
    assert "qa: reads 'wiki', which declares no usage" in got
    assert any(line.startswith("qa: reads cited 'docs'") for line in got)
    assert roles.by_usage(USAGE, {"w": (s for s in ["essays"])}, "restate") == {"w"}


def test_an_unknown_usage_word_resolves_to_restate_and_never_raises() -> None:
    table = {"x": roles.Usage("paraphrase")}  # type: ignore[arg-type]  # a table loaded from data
    assert roles.usage_of(table, {"r": ("x",)}, "r") == roles.Usage("restate")
    assert roles.by_usage(table, {"r": ("x",)}, "restate") == {"r"}


def test_usage_check_is_the_restate_check_or_none() -> None:
    src = ["one two three four five six seven eight nine ten"]
    assert roles.usage_check(roles.Usage("cite"), src, text_of=str) is None
    assert roles.usage_check(None, src, text_of=str) is None
    check = roles.usage_check(roles.Usage("restate", LIM), src, text_of=str)
    assert check is not None
    assert check(src[0]) != []
    assert check("a wholly different sentence") == []


@pytest.mark.parametrize("usage", [roles.Usage("restate"), roles.Usage("restate", OverlapLimit(4, 2.0, 8))])
def test_usage_check_fails_closed_without_a_usable_limit(usage: roles.Usage) -> None:
    check = roles.usage_check(usage, ["anything"], text_of=str)
    assert check is not None
    got = check("a wholly different sentence")
    assert [p.reason for p in got] == [roles.NO_LIMIT_REASON]
