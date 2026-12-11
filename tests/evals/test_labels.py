"""labels -- topics name model replies, draw closes each role's gap and stratifies by the judge's
verdict, label_of never mints a human, and the core's coverage/agreement read the examples."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence

import pytest

from llm_ports.evals import labels as lb
from llm_ports.learn import Example, Written
from llm_ports.learn.examples import Coverage, agreement, coverage
from llm_ports.ports import JudgeVerdict


def E(role: str, subject: str, value: str, source: str) -> Example:
    return Example(lb.topic(role), subject, value, source)  # type: ignore[arg-type]  # test literals


def test_topic_and_role_of_round_trip_and_reject_other_topics() -> None:
    assert lb.topic("summarize") == "llm:summarize"
    assert lb.role_of("llm:summarize") == "summarize"
    assert lb.role_of("trend:1d") is None
    assert lb.role_of("llm:") is None


def _cands(role: str, n_fail: int, n_pass: int) -> list[lb.Candidate]:
    return [lb.Candidate(role, f"{role}-f{i}", judged="fail") for i in range(n_fail)] + [
        lb.Candidate(role, f"{role}-p{i}", judged="pass") for i in range(n_pass)
    ]


def test_draw_closes_only_the_gap_and_takes_the_rare_class_first() -> None:
    cov = coverage([], [lb.topic("a")], target=4)
    got = lb.draw(_cands("a", 20, 1), cov, per_run=3)
    assert len(got) == 3
    assert sum(c.judged == "pass" for c in got) == 1  # the one pass made it in
    assert lb.draw(_cands("a", 20, 1), cov, per_run=3) == got  # deterministic


def test_draw_skips_seen_covered_unknown_and_non_llm_topics() -> None:
    cov = coverage([E("a", "x", "good", "human")], [lb.topic("a"), lb.topic("b"), "trend:1d"], target=1)
    assert cov[lb.topic("a")].covered
    got = lb.draw([*_cands("a", 3, 3), *_cands("b", 2, 0), *_cands("c", 5, 5)], cov, per_run=5, seen=["b-f0"])
    assert [c.subject for c in got] == ["b-f1"]  # a covered, c not asked about, b-f0 seen


def test_draw_does_not_queue_one_subject_twice() -> None:
    cov = coverage([], [lb.topic("a")], target=5)
    dup = [lb.Candidate("a", "s1", judged="fail"), lb.Candidate("a", "s1", judged="fail")]
    assert [c.subject for c in lb.draw(dup, cov, per_run=5)] == ["s1"]


def test_the_core_measures_judge_against_human_on_shared_replies() -> None:
    labels = [
        *(E("a", s, v, "human") for s, v in (("1", "good"), ("2", "bad"), ("3", "good"), ("4", "bad"))),
        *(E("a", s, v, "judge") for s, v in (("1", "good"), ("2", "bad"), ("3", "bad"), ("4", "bad"))),
        E("a", "9", "good", "judge"),  # no human label: not counted
    ]
    j = agreement(labels)[lb.topic("a")]["judge"]
    assert (j.n, j.agree) == (4, 0.75)
    assert j.kappa == pytest.approx(0.5)


def test_label_of_maps_a_verdict_and_refuses_to_mint_a_human() -> None:
    v = JudgeVerdict(passed=False, score=0.2, reason="invented a figure", judge="pydantic_evals")
    ex = lb.label_of(v, role="a", subject="o1", trace="t1")
    assert (ex.topic, ex.value, ex.source, ex.by, ex.reason) == (
        "llm:a",
        "bad",
        "model",
        "pydantic_evals",
        "invented a figure",
    )
    assert ex.ref == {"trace": "t1"}
    judged = lb.label_of(
        JudgeVerdict(passed=True, score=1.0, reason="", judge="j"), role="a", subject="o1", by="gemini", source="judge"
    )
    assert (judged.value, judged.source, judged.by, judged.ref) == ("good", "judge", "gemini", {})
    with pytest.raises(ValueError, match="never a 'human' label"):
        lb.label_of(v, role="a", subject="o1", source="human")  # type: ignore[arg-type]  # the refusal under test


class _Queue:
    """A review surface held in memory: what it holds, what it was asked to take."""

    def __init__(self, held: lb.Queued | None = None, accept: Written | None = None) -> None:
        self.held = held or lb.Queued()
        self.accept = accept
        self.took: list[tuple[str, str]] = []

    async def enqueue(self, topic: str, subjects: Sequence[tuple[str, str]]) -> Written:
        self.took += list(subjects)
        return self.accept or Written(len(subjects), "ok")

    async def queued(self, topic: str) -> lb.Queued:
        return self.held


def _reader(
    found: Sequence[lb.Candidate] | None, calls: list[int]
) -> Callable[[], Awaitable[Sequence[lb.Candidate] | None]]:
    async def read() -> Sequence[lb.Candidate] | None:
        calls.append(1)
        return found

    return read


def _cov(have: int = 0, target: int = 10) -> Coverage:
    exs = [E("a", f"h{i}", "good", "human") for i in range(have)]
    return coverage(exs, [lb.topic("a")], target=target)[lb.topic("a")]


def test_room_is_the_backlog_less_pending_and_zero_when_unreadable_or_covered() -> None:
    held = lb.Queued(pending=frozenset({"1", "2"}), done=frozenset({"3"}))
    assert lb.room(held, _cov(), backlog=5) == 3
    assert lb.room(held, _cov(), backlog=1) == 0
    assert lb.room(held, _cov(have=10), backlog=5) == 0
    assert lb.room(lb.Queued(outcome="unavailable", reason="down"), _cov(), backlog=5) == 0


async def test_top_up_fills_the_room_and_skips_what_is_held_or_labelled() -> None:
    q = _Queue(lb.Queued(pending=frozenset({"a-f0"}), done=frozenset({"a-f1"})))
    calls: list[int] = []
    got = await lb.top_up(q, lb.topic("a"), _cov(), _reader(_cands("a", 6, 2), calls), backlog=4, skip={"a-p0"})
    assert got == lb.TopUp(3) and got.ok
    assert len(q.took) == 3
    assert not {s for s, _ in q.took} & {"a-f0", "a-f1", "a-p0"}
    assert "a-p1" in {s for s, _ in q.took}  # the rare class still reaches the human


async def test_top_up_reads_no_candidates_for_a_full_queue_or_a_covered_topic() -> None:
    calls: list[int] = []
    full = _Queue(lb.Queued(pending=frozenset({"1", "2"})))
    assert await lb.top_up(full, lb.topic("a"), _cov(), _reader(_cands("a", 3, 3), calls), backlog=2) == lb.TopUp()
    assert (
        await lb.top_up(_Queue(), lb.topic("a"), _cov(have=10), _reader(_cands("a", 3, 3), calls), backlog=2)
        == lb.TopUp()
    )
    assert calls == [] and full.took == []


async def test_top_up_names_an_unreadable_queue_unreadable_candidates_and_a_failed_write() -> None:
    calls: list[int] = []
    down = _Queue(lb.Queued(outcome="unavailable", reason="503"))
    got = await lb.top_up(down, lb.topic("a"), _cov(), _reader([], calls), backlog=2)
    assert (got.queued, got.reason, got.ok) == (0, "queue unreadable: 503", False)
    assert calls == []
    got = await lb.top_up(_Queue(), lb.topic("a"), _cov(), _reader(None, calls), backlog=2)
    assert got == lb.TopUp(0, "candidates unreadable")
    half = _Queue(accept=Written(1, "unavailable", "timeout"))
    got = await lb.top_up(half, lb.topic("a"), _cov(), _reader(_cands("a", 2, 2), calls), backlog=2)
    assert got == lb.TopUp(1, "enqueue failed: timeout")
    assert await lb.top_up(_Queue(), lb.topic("a"), _cov(), _reader([], calls), backlog=2) == lb.TopUp()


def J(role: str, subject: str, value: str, by: str, source: str = "judge") -> Example:
    return Example(lb.topic(role), subject, value, source, by=by)  # type: ignore[arg-type]  # test literals


def test_by_labeller_pools_each_judge_over_topics_and_drops_an_unnamed_judge() -> None:
    exs = [
        E("a", "1", "good", "human"),
        E("a", "2", "bad", "human"),
        E("b", "3", "good", "human"),
        J("a", "1", "bad", "m1"),
        J("a", "2", "bad", "m1"),
        J("b", "3", "good", "m2"),
        J("b", "3", "bad", ""),
    ]
    assert lb.by_labeller(exs) == {"m1": [("no", "yes"), ("no", "no")], "m2": [("yes", "yes")]}
    assert lb.by_labeller([E("a", "1", "good", "human"), J("a", "1", "good", "")]) == {}


def test_by_grader_counts_only_declared_graders_on_replies_no_human_labelled() -> None:
    exs = [
        E("a", "1", "bad", "human"),
        J("a", "1", "good", "m1"),
        J("a", "2", "bad", "m1"),
        J("a", "3", "bad", "m1"),
        J("a", "1", "good", "strong", "model"),  # a human labelled reply 1: the grade is outranked
        J("a", "2", "bad", "strong", "model"),
        J("a", "3", "good", "strong", "model"),
        J("a", "3", "bad", "other", "model"),  # not a declared grader
    ]
    assert lb.by_grader(exs, {"strong"}) == {"m1": {"strong": [("no", "no"), ("no", "yes")]}}
    assert lb.by_labeller(exs) == {"m1": [("yes", "no")]}
    assert lb.by_grader(exs, set()) == {}
    assert lb.by_grader(exs, {"nobody"}) == {}


def test_lost_is_what_was_given_and_is_not_held_as_a_human_label() -> None:
    exs = [E("a", "1", "good", "human"), E("a", "2", "good", "judge")]
    assert lb.lost({("llm:a", "1"), ("llm:a", "2")}, exs) == {("llm:a", "2")}
    assert lb.lost([], exs) == set()
    assert lb.lost({("llm:a", "2")}, exs, source="judge") == set()


class TestReadBack:
    def test_what_by_labeller_wrote_reads_back_after_json(self) -> None:
        wrote = {"m1": [("yes", "no"), ("no", "no")], "m2": []}
        assert lb.read_by_labeller(json.loads(json.dumps(wrote))) == wrote

    def test_malformed_values_are_dropped_not_fatal(self) -> None:
        raw = {"m1": [["yes", "no"], ["yes"], "x", None, ["a", "b", "c"]], "m2": "nope", 3: [[1, 0]]}
        assert lb.read_by_labeller(raw) == {"m1": [("yes", "no")], "3": [("1", "0")]}

    def test_anything_but_a_mapping_is_no_labellers(self) -> None:
        for raw in (None, [], "x", 3):
            assert lb.read_by_labeller(raw) == {}
            assert lb.read_by_grader(raw, {"g"}) == {}

    def test_only_a_declared_grader_is_read(self) -> None:
        raw = {"m1": {"g": [["yes", "yes"]], "impostor": [["no", "no"]]}, "m2": {"impostor": [["no", "no"]]}}
        assert lb.read_by_grader(raw, {"g"}) == {"m1": {"g": [("yes", "yes")]}, "m2": {}}

    def test_a_labeller_whose_value_is_not_a_mapping_is_absent(self) -> None:
        assert lb.read_by_grader({"m1": [["yes", "yes"]], "m2": {"g": "x"}}, {"g"}) == {"m2": {}}
