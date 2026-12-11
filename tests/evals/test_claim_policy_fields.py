"""claim_judge.policy_from_fields: a field map read into a Policy, and a typo refused at load."""

from __future__ import annotations

import json

import pytest

from llm_ports.evals import claim_judge as cj
from llm_ports.evals import decompose as d

SCHEMA = {"type": "object", "properties": {"status": {"enum": ["current", "overdue"]}, "owner": {"type": "string"}}}
REPLY = json.dumps({"status": "overdue", "owner": "Ada", "note": "late twice"})


def _leaf(path: str) -> d.Leaf:
    return next(lf for lf in d.leaves(REPLY) if lf.path == path)


def _sentence() -> d.Leaf:
    return d.leaves("The invoice is late.")[0]


class TestCheckFields:
    def test_a_known_map_passes_and_a_none_spec_is_empty(self) -> None:
        cj.check_fields(
            {"owner": {"kind": "extract", "material": False, "ask": "grounding", "guide": "who"}, "note": None}
        )

    @pytest.mark.parametrize("spec", [{"knd": "extract"}, {"kind": "exact"}, {"ask": "ground"}, {"names": True}])
    def test_a_typo_is_refused_by_name(self, spec: dict[str, object]) -> None:
        with pytest.raises(ValueError, match=r"fields\.yaml: post\.owner: bad spec"):
            cj.check_fields({"owner": spec}, where="fields.yaml: post.")

    def test_a_consumers_own_key_is_allowed_when_named(self) -> None:
        cj.check_fields({"owner": {"names": True}}, extra_keys=("names",))


class TestFieldSpec:
    def test_a_named_field_wins_then_the_wildcard_then_empty(self) -> None:
        fields = {"owner": {"kind": "extract"}, "*": {"material": False}}
        assert cj.field_spec(fields, _leaf("owner")) == {"kind": "extract"}
        assert cj.field_spec(fields, _leaf("note")) == {"material": False}
        assert cj.field_spec({}, _leaf("note")) == {}

    def test_a_prose_sentence_reads_the_sentence_entry(self) -> None:
        assert cj.field_spec({"sentence": {"material": False}}, _sentence()) == {"material": False}


class TestPolicyFromFields:
    def test_kind_comes_from_the_map_then_the_schema_then_the_shape(self) -> None:
        p = cj.policy_from_fields({"note": {"kind": "quote"}}, SCHEMA)
        assert p.kind_of(_leaf("note")) == "quote"
        assert p.kind_of(_leaf("status")) == "classify"
        assert p.kind_of(_leaf("owner")) == "extract"
        assert p.kind_of(_sentence()) == "free"
        assert p.allowed == {"status": ("current", "overdue")}

    def test_material_defaults_true_and_the_map_can_clear_it(self) -> None:
        p = cj.policy_from_fields({"note": {"material": False}})
        assert (p.material_of(_leaf("note")), p.material_of(_leaf("owner"))) == (False, True)

    def test_ask_overrides_the_default_question(self) -> None:
        p = cj.policy_from_fields({"status": {"ask": "grounding"}}, SCHEMA)
        assert p.question_of(_leaf("status"), "classify") == "grounding"
        assert cj.policy_from_fields({}, SCHEMA).question_of(_leaf("status"), "classify") == "contradiction"

    def test_a_guide_is_a_hint_with_its_whitespace_collapsed(self) -> None:
        p = cj.policy_from_fields({"owner": {"guide": "the person\n   who owes"}})
        assert p.pre is not None
        own = p.pre(_leaf("owner"), "extract")
        assert own is not None and not own.ruled
        assert own.hints == ("field definition: the person who owes",)
        assert p.pre(_leaf("note"), "extract") is None

    def test_the_consumers_ruling_is_final_and_none_falls_to_the_guide(self) -> None:
        seen: list[str] = []

        def pre(spec: cj.FieldSpec, leaf: d.Leaf) -> d.Prematch | None:
            seen.append(leaf.path)
            return d.Prematch("supported", "the header lists it") if spec.get("names") else None

        p = cj.policy_from_fields({"owner": {"names": True, "guide": "g"}, "note": {"guide": "n"}}, pre=pre)
        assert p.pre is not None
        ruled = p.pre(_leaf("owner"), "extract")
        assert ruled is not None and (ruled.label, ruled.reason) == ("supported", "the header lists it")
        hinted = p.pre(_leaf("note"), "extract")
        assert hinted is not None and hinted.hints == ("field definition: n",)
        assert seen == ["owner", "note"]
