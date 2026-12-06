"""grounder_claims: a Grounder judges claims through `claim_judge.grade` -- both directions of the case rule,
abstention on the questions a checker cannot answer, and a broken checker as could_not_run, never a label."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from llm_ports.adapters.lettucedetect import LettuceDetectGrounder
from llm_ports.evals import claim_judge as cj
from llm_ports.evals import decompose as d
from llm_ports.evals import grounder_claims as gc
from llm_ports.ports import Chunk, Claim, GrounderUnavailable, GroundingVerdict
from llm_ports.testing import StubDetector

INVOICE = "Vendor: Acme Supplies\nSubtotal: 90.00\nTax: 10.00\nTotal due: 100.00\nStatus: overdue since March"
FACTS = d.facts_from_text(INVOICE)
POLICY = cj.Policy(kind_of=lambda _leaf: "free")


def _ask(value: str = "The total due is 100.00.", *, question: cj.Question = "grounding") -> cj.Ask:
    return cj.Ask("sentence[0]", value, "free", question)


def _judge(detector: StubDetector | None = None) -> gc.GrounderClaimJudge:
    return gc.GrounderClaimJudge(LettuceDetectGrounder(detector or StubDetector()), name="lettuce")


class _Down:
    def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
        raise GrounderUnavailable()


def _run(coro):  # type: ignore[no-untyped-def]  # the test's own one-line runner
    return asyncio.run(coro)


def test_entailed_claim_is_supported_and_names_the_checker() -> None:
    v = _run(_judge().judge_claim(_ask(), FACTS))
    assert (v.label, v.outcome, v.checker) == ("supported", "judged", "lettucedetect")


def test_unentailed_claim_is_not_in_input_with_the_flagged_span() -> None:
    v = _run(_judge().judge_claim(_ask("The total due is 250.00."), FACTS))
    assert (v.label, v.outcome) == ("not_in_input", "judged")
    assert "250.00" in v.reason and "score" in v.reason


def test_every_fact_is_a_span_and_the_claim_cites_them_all() -> None:
    det = StubDetector()
    _run(_judge(det).judge_claim(_ask(), FACTS))
    assert det.calls[0]["context"] == [f.text for f in FACTS]


def test_contradiction_question_and_no_facts_abstain_never_a_label() -> None:
    det = StubDetector()
    a = _run(_judge(det).judge_claim(_ask("overdue", question="contradiction"), FACTS))
    b = _run(_judge(det).judge_claim(_ask(), ()))
    assert (a.label, a.outcome, a.reason) == (None, "abstained", gc.NO_CONTRADICTION)
    assert (b.label, b.outcome, b.reason) == (None, "abstained", gc.NO_FACTS)
    assert det.calls == []  # neither reached the checker


def test_unavailable_checker_is_could_not_run_never_a_guess() -> None:
    v = _run(gc.GrounderClaimJudge(_Down(), name="lettuce").judge_claim(_ask(), FACTS))
    assert (v.label, v.outcome, v.checker) == (None, "could_not_run", "lettuce")
    assert v.reason.startswith("GrounderUnavailable")


def test_text_of_renders_the_checked_claim() -> None:
    det = StubDetector()
    j = gc.GrounderClaimJudge(LettuceDetectGrounder(det), text_of=lambda a: f"{a.path}: {a.value}")
    _run(j.judge_claim(_ask("x"), FACTS))
    assert det.calls[0]["answer"] == "sentence[0]: x"


def test_grade_fails_an_invented_figure_and_passes_a_grounded_reply() -> None:
    bad = _run(cj.grade("Acme is owed money. The tax was 12.50 this time.", INVOICE, judge=_judge(), policy=POLICY))
    good = _run(cj.grade("Acme is owed money. Tax came to 10.00 on 90.00.", INVOICE, judge=_judge(), policy=POLICY))
    assert bad.label == "fail" and bad.failing
    assert good.label == "pass" and not good.failing


def test_grade_with_a_down_checker_is_unjudgeable_never_pass() -> None:
    r = _run(cj.grade("Acme is owed money.", INVOICE, judge=gc.GrounderClaimJudge(_Down()), policy=POLICY))
    assert r.label == "unjudgeable"
