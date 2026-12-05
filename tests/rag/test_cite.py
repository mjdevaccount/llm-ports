"""`rag.cite`: the citation grammar, the `Citer` over `call.generate`, and the fail-soft entailment run."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from llm_ports.call import Hooks
from llm_ports.ports import (
    Chunk,
    CitedAnswer,
    Citer,
    Claim,
    Generated,
    GenRequest,
    GrounderUnavailable,
    GroundingVerdict,
)
from llm_ports.ports.outcomes import GenerationFailed
from llm_ports.rag import cite
from llm_ports.testing import StubGenerator
from tests.conftest import Role

ROLE = Role("test.cite", tier="local", max_tokens=300)
CHUNKS = (Chunk("a", "Rates held steady.", title="Note A"), Chunk("b", "Guidance was raised.", title="Note B"))


def _card(*claims: dict[str, Any], **top: Any) -> dict[str, Any]:
    return {**top, "claims": list(claims)}


def _replying(*cards: dict[str, Any]) -> StubGenerator:
    script = list(cards)

    def reply(_req: GenRequest, out: type[BaseModel]) -> BaseModel:
        return out.model_validate(script.pop(0) if len(script) > 1 else script[0])

    return StubGenerator(reply)


class TestCitationSchema:
    def test_only_the_given_ids_are_typeable(self) -> None:
        model = cite.citation_schema(["b", "a", "a"])
        enum = model.model_json_schema()["$defs"]["CitedCardClaim"]["properties"]["evidence_ids"]["items"]["enum"]
        assert enum == ["a", "b"]
        model.model_validate(_card({"text": "Rates held", "evidence_ids": ["a"]}))
        with pytest.raises(ValidationError):
            model.model_validate(_card({"text": "Rates held", "evidence_ids": ["z"]}))

    def test_the_length_cap_sits_inside_the_pattern(self) -> None:
        props = cite.citation_schema(["a"], text_max=12).model_json_schema()["$defs"]["CitedCardClaim"]["properties"]
        assert props["text"]["pattern"].endswith("{0,12}$")
        assert props["text"]["maxLength"] == 12

    def test_the_default_text_is_digit_free(self) -> None:
        with pytest.raises(ValidationError):
            cite.citation_schema(["a"]).model_validate(_card({"text": "up 4 percent", "evidence_ids": ["a"]}))

    def test_a_claim_cites_at_least_one_and_at_most_max_evidence(self) -> None:
        model = cite.citation_schema(["a", "b"], max_evidence=1)
        for ids in ([], ["a", "b"]):
            with pytest.raises(ValidationError):
                model.model_validate(_card({"text": "x", "evidence_ids": ids}))

    def test_extra_keys_are_refused_at_every_level(self) -> None:
        model = cite.citation_schema(["a"])
        with pytest.raises(ValidationError):
            model.model_validate({"claims": [], "note": "x"})
        with pytest.raises(ValidationError):
            model.model_validate(_card({"text": "x", "evidence_ids": ["a"], "note": "x"}))

    def test_caller_fields_keep_their_order_around_claims(self) -> None:
        model = cite.citation_schema(
            ["a"],
            claim_fields={"tags": (list[str], Field(max_length=2))},
            before={"reasoning": (str, ...)},
            after={"horizon": (str, ...)},
        )
        assert list(model.model_json_schema()["properties"]) == ["reasoning", "claims", "horizon"]
        got = model.model_validate(
            _card({"text": "x", "evidence_ids": ["a"], "tags": ["t"]}, reasoning="r", horizon="h")
        )
        assert got.model_dump()["claims"][0]["tags"] == ["t"]

    @pytest.mark.parametrize(
        ("ids", "kw"),
        [
            ([], {}),
            (["a"], {"max_claims": 0}),
            (["a"], {"claim_fields": {"text": (str, ...)}}),
            (["a"], {"before": {"claims": (str, ...)}}),
            (["a"], {"before": {"x": (str, ...)}, "after": {"x": (str, ...)}}),
        ],
    )
    def test_refuses_a_schema_that_cannot_work(self, ids: list[str], kw: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match=r"chunk id|at least 1|reserved or repeated"):
            cite.citation_schema(ids, **kw)

    def test_a_name_may_repeat_across_levels(self) -> None:
        model = cite.citation_schema(
            ["a"], claim_fields={"reasoning": (str, ...)}, before={"reasoning": (str, ...), "text": (str, ...)}
        )
        assert list(model.model_json_schema()["properties"]) == ["reasoning", "text", "claims"]

    def test_the_names_and_description_the_model_reads_are_the_callers(self) -> None:
        schema = cite.citation_schema(
            ["a"], name="PostCard", claim_name="PostClaim", text_description="one factual sentence"
        ).model_json_schema()
        assert schema["title"] == "PostCard"
        assert schema["$defs"]["PostClaim"]["properties"]["text"]["description"] == "one factual sentence"


class TestGenerateCiter:
    def test_is_a_citer(self) -> None:
        assert isinstance(cite.GenerateCiter(ROLE, StubGenerator(None)), Citer)

    async def test_no_chunks_means_no_call(self) -> None:
        gen = StubGenerator(None)
        got = await cite.GenerateCiter(ROLE, gen).answer("q", [])
        assert got.claims == () and gen.requests == []
        assert got.model == ROLE.resolved_model

    async def test_claims_cite_only_given_ids_and_extras_report(self) -> None:
        gen = _replying(_card({"text": "Rates held steady", "evidence_ids": ["a"]}))
        got = await cite.GenerateCiter(ROLE, gen).answer("what changed", CHUNKS)
        assert got.claims == (Claim("Rates held steady", ("a",)),)
        assert got.unknown_ids() == ()
        assert set(got.chunks) == {"a", "b"}
        assert got.extras["problems"] == [] and got.extras["retries"] == 0
        assert got.extras["output"]["claims"][0]["evidence_ids"] == ["a"]
        assert got.model == "stub-generator"
        assert gen.requests[0].prompt == "what changed"

    async def test_extra_claim_keys_go_under_meta(self) -> None:
        schema = lambda chunks: cite.citation_schema(  # noqa: E731
            (c.id for c in chunks), claim_fields={"tags": (list[str], Field(max_length=2))}
        )
        gen = _replying(_card({"text": "Guidance raised", "evidence_ids": ["b"], "tags": ["x"]}))
        got = await cite.GenerateCiter(ROLE, gen, schema).answer("q", CHUNKS)
        assert got.claims[0].meta == {"tags": ["x"]}

    async def test_a_problem_earns_one_reask_then_is_reported(self) -> None:
        def validate(card: Any) -> Sequence[str]:
            return ["claim one is vague"] if card["claims"] else []

        gen = _replying(_card({"text": "Something", "evidence_ids": ["a"]}))
        role = Role("test.cite_reask", tier="local", output_retries=1)
        got = await cite.GenerateCiter(role, gen, validate=validate).answer("q", CHUNKS)
        assert gen.reasks == ["Fix these and answer again: claim one is vague"]
        assert got.extras["problems"] == ["claim one is vague"] and got.extras["retries"] == 1
        assert len(got.claims) == 1  # reported, never hidden: the caller decides what to drop

    async def test_a_fixed_reply_clears_its_problems(self) -> None:
        gen = _replying(_card({"text": "Vague", "evidence_ids": ["a"]}), _card())
        role = Role("test.cite_fixed", tier="local", output_retries=1)
        got = await cite.GenerateCiter(role, gen, validate=lambda c: ["vague"] if c["claims"] else []).answer(
            "q", CHUNKS
        )
        assert got.claims == () and got.extras["problems"] == [] and got.extras["retries"] == 1

    async def test_a_failed_call_propagates_with_its_outcome(self) -> None:
        gen = StubGenerator(Generated(value=None, outcome="unavailable", reason="down"))
        with pytest.raises(GenerationFailed) as err:
            await cite.GenerateCiter(ROLE, gen).answer("q", CHUNKS)
        assert err.value.outcome == "unavailable" and err.value.reason == "down"

    async def test_system_and_metadata_reach_the_call(self) -> None:
        gen = _replying(_card())
        await cite.GenerateCiter(ROLE, gen, system="Cite only the notes.", metadata={"k": "v"}).answer("q", CHUNKS)
        assert gen.requests[0].system == "Cite only the notes."

    async def test_a_refused_admission_propagates_as_gated(self) -> None:
        gen = StubGenerator(None)
        citer = cite.GenerateCiter(ROLE, gen, hooks=Hooks(admit=lambda _role: "switched off"))
        with pytest.raises(GenerationFailed) as err:
            await citer.answer("q", CHUNKS)
        assert err.value.outcome == "gated" and gen.requests == []

    async def test_a_call_path_replaces_generate_with_the_same_keywords(self) -> None:
        seen: list[tuple[Any, dict[str, Any]]] = []

        async def facade(role: Any, **kw: Any) -> Generated[Any]:
            seen.append((role, kw))
            return Generated(value=kw["output"].model_validate(_card()), outcome="ok", model="requested-m")

        got = await cite.GenerateCiter(ROLE, None, metadata={"k": "v"}, call_path=facade).answer("q", CHUNKS)
        role, kw = seen[0]
        assert kw["metadata"] == {"k": "v"}
        assert role is ROLE
        assert set(kw) == {"prompt", "output", "generator", "validate", "retry_message", "metadata"}
        assert kw["generator"] is None and kw["validate"] is None
        assert got.model == "requested-m"  # no `answered`: the requested model, then the role's

        hooks = Hooks()
        await cite.GenerateCiter(ROLE, None, system="s", hooks=hooks, call_path=facade).answer("q", CHUNKS)
        assert seen[1][1]["system"] == "s" and seen[1][1]["hooks"] is hooks

    async def test_the_role_model_is_the_last_fallback(self) -> None:
        async def facade(_role: Any, **kw: Any) -> Generated[Any]:
            return Generated(value=kw["output"].model_validate(_card()), outcome="ok")

        got = await cite.GenerateCiter(ROLE, None, call_path=facade).answer("q", CHUNKS)
        assert got.model == ROLE.resolved_model
        assert isinstance(got.extras["latency_ms"], int) and got.extras["latency_ms"] >= 0

    def test_needs_a_generator_or_a_call_path(self) -> None:
        with pytest.raises(ValueError, match="generator is required"):
            cite.GenerateCiter(ROLE, None)

    def test_claims_of_tolerates_a_sparse_output(self) -> None:
        assert cite.claims_of({}) == ()
        assert cite.claims_of({"claims": [{"text": None, "evidence_ids": None}]}) == (Claim(""),)


class _Judge:
    """Supports a claim when its text appears in a cited span; can go down after `up_for` calls."""

    checker = "substring"

    def __init__(self, up_for: int | None = None, boom: Exception | None = None) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.threads: set[int] = set()
        self._up_for, self._boom = up_for, boom

    def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
        self.threads.add(threading.get_ident())
        if self._boom is not None:
            raise self._boom
        if self._up_for is not None and len(self.calls) >= self._up_for:
            raise GrounderUnavailable("judge down " + "x" * 400)
        self.calls.append((claim.text, tuple(s.id for s in spans)))
        ok = any(claim.text in s.text for s in spans)
        return GroundingVerdict(ok, "found" if ok else "absent", 0.9 if ok else 0.1, "")


ITEMS = (
    (Claim("Rates held", ("a",)), (CHUNKS[0],)),
    (Claim("Rates cut", ("a",)), (CHUNKS[0],)),
    (Claim("No evidence"), ()),
    (Claim("Guidance was raised", ("b",)), (CHUNKS[1],)),
)


class TestVerify:
    async def test_no_grounder_is_not_configured(self) -> None:
        got = await cite.verify(ITEMS, None)
        assert got.status == "not_configured" and got.verdicts == (None,) * 4 and got.checked == 0

    async def test_judges_each_cited_claim_off_the_loop(self) -> None:
        judge = _Judge()
        got = await cite.verify(ITEMS, judge)
        assert got.status == "ok" and got.checker == "substring" and got.reason == ""
        assert [v.supported if v else None for v in got.verdicts] == [True, False, None, True]
        assert got.checked == 3 and got.unsupported == (1,)
        assert threading.get_ident() not in judge.threads

    async def test_an_unavailable_judge_stops_without_guessing(self) -> None:
        got = await cite.verify(ITEMS, _Judge(up_for=1))
        assert got.status == "unavailable"
        assert got.verdicts[0] is not None and got.verdicts[1:] == (None, None, None)
        assert got.reason.startswith("judge down") and len(got.reason) == cite.REASON_MAX
        assert got.unsupported == ()

    async def test_a_bug_in_the_judge_propagates(self) -> None:
        with pytest.raises(ZeroDivisionError):
            await cite.verify(ITEMS, _Judge(boom=ZeroDivisionError("bug")))

    async def test_the_verdicts_checker_wins_over_the_attribute(self) -> None:
        class Named(_Judge):
            def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
                return GroundingVerdict(True, checker="entail-v2")

        assert (await cite.verify(ITEMS[:1], Named())).checker == "entail-v2"

    async def test_cited_resolves_from_the_answer(self) -> None:
        gen = _replying(_card({"text": "Rates held", "evidence_ids": ["a", "b"]}))
        answer = await cite.GenerateCiter(ROLE, gen).answer("q", CHUNKS)
        items = cite.cited(answer)
        assert [s.id for s in items[0][1]] == ["a", "b"]
        got = await cite.verify(items, _Judge())
        assert got.status == "ok" and got.unsupported == ()

    async def test_a_claim_whose_ids_resolve_to_nothing_is_still_judged(self) -> None:
        judge = _Judge()
        got = await cite.verify(((Claim("Rates held", ("zz",)), ()),), judge)
        assert judge.calls == [("Rates held", ())]
        assert got.unsupported == (0,)

    async def test_a_verdict_reason_is_capped(self) -> None:
        class Wordy(_Judge):
            def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
                return GroundingVerdict(False, "w" * 1000)

        got = await cite.verify(ITEMS[:1], Wordy())
        assert got.verdicts[0] is not None and len(got.verdicts[0].reason) == cite.REASON_MAX

    def test_cited_skips_an_unknown_id(self) -> None:
        from llm_ports.ports import CitedAnswer

        answer = CitedAnswer("q", (Claim("x", ("a", "zz")),), {"a": CHUNKS[0]})
        assert cite.cited(answer) == ((Claim("x", ("a", "zz")), (CHUNKS[0],)),)


def _answer() -> CitedAnswer:
    chunks = {
        "a": Chunk(id="a", text="alpha", title="Field guide", url="https://example.com/a"),
        "b": Chunk(id="b", text="beta", source="notes"),
    }
    claims = (
        Claim("Owls hunt at night.", ("b", "a")),
        Claim("Herons wade.", ("a", "ghost")),
        Claim("Unsourced aside.", ()),
    )
    return CitedAnswer(question="q", claims=claims, chunks=chunks)


def test_render_with_citations_numbers_sources_by_first_use() -> None:
    assert cite.render(_answer(), citations=True) == (
        "Owls hunt at night. [1][2] Herons wade. [2] Unsourced aside."
        "\n\nSources:\n[1] notes\n[2] Field guide <https://example.com/a>"
    )


def test_render_without_citations_prints_only_the_claims() -> None:
    assert cite.render(_answer(), citations=False) == "Owls hunt at night. Herons wade. Unsourced aside."


def test_render_keeps_only_the_kept_claims_and_lists_only_their_sources() -> None:
    assert cite.render(_answer(), citations=True, keep=[1]) == (
        "Herons wade. [1]\n\nSources:\n[1] Field guide <https://example.com/a>"
    )
    assert cite.render(_answer(), citations=True, keep=[]) == ""
