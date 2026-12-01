"""call.consistency: n seeded samples, a field-wise vote, abstention where the samples disagree."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import pytest
from pydantic import BaseModel, Field

from llm_ports.call import generate
from llm_ports.call.consistency import Consensus, Merged, merge, sample, self_consistent
from llm_ports.ports import Generated, GenRequest
from llm_ports.testing import StubGenerator
from tests.conftest import Role


class Tone(StrEnum):
    warm = "warm"
    cold = "cold"
    unknown = "unknown"


class Note(BaseModel):
    kind: str | None = None
    tone: Tone = Tone.unknown
    urgent: bool | None = None
    tags: list[str] = Field(default_factory=list)
    body: str = ""


FIELDS = ("kind", "tone", "urgent")
ABSTAIN = {"tone": Tone.unknown}


def _note(**kw: Any) -> Note:
    return Note(**{"kind": "billing", "tone": Tone.warm, "urgent": False, "tags": ["a", "b"], **kw})


# ---- merge (pure) -------------------------------------------------------------------------------


def test_identical_samples_agree_and_the_first_stands_as_written() -> None:
    a = _note(tags=["b", "a", "b"])
    got = merge([a, a.model_copy(deep=True)], fields=FIELDS, abstain=ABSTAIN, sets=("tags",))
    assert got.value == a and got.agreed and got.disagreed == () and got.narrowed == () and got.n == 2
    assert got.value is not a, "a copy, never the caller's sample"


def test_a_disagreed_field_abstains_to_its_named_value_or_none() -> None:
    """MUST FIRE: a coin-flip field never keeps the first sample's guess."""
    got = merge([_note(), _note(kind="shipping", tone=Tone.cold, urgent=True)], fields=FIELDS, abstain=ABSTAIN)
    assert got.disagreed == ("kind", "tone", "urgent") and not got.agreed
    assert got.value.kind is None and got.value.tone is Tone.unknown and got.value.urgent is None


def test_only_the_disagreed_fields_abstain() -> None:
    got = merge([_note(), _note(tone=Tone.cold)], fields=FIELDS, abstain=ABSTAIN)
    assert got.disagreed == ("tone",)
    assert got.value.kind == "billing" and got.value.urgent is False and got.value.tone is Tone.unknown


def test_a_set_field_narrows_to_the_common_members_in_the_first_samples_order() -> None:
    got = merge([_note(tags=["x", "a", "b"]), _note(tags=["b", "a", "z"])], fields=FIELDS, sets=("tags",))
    assert got.value.tags == ["a", "b"] and got.narrowed == ("tags",) and got.agreed


def test_a_set_field_in_a_different_order_is_not_narrowed() -> None:
    got = merge([_note(tags=["a", "b"]), _note(tags=["b", "a"])], fields=(), sets=("tags",))
    assert got.value.tags == ["a", "b"] and got.narrowed == ()


def test_an_unvoted_field_is_the_first_samples() -> None:
    got = merge([_note(body="first"), _note(body="second")], fields=FIELDS)
    assert got.value.body == "first" and got.agreed


def test_mappings_merge_into_a_new_dict() -> None:
    a = {"kind": "x", "tone": "warm", "tags": ["p", "q"], "extra": 1}
    b = {"kind": "x", "tone": "cold", "tags": ["q"]}
    got = merge([a, b], fields=("kind", "tone"), abstain={"tone": "unknown"}, sets=("tags",))
    assert got.value == {"kind": "x", "tone": "unknown", "tags": ["q"], "extra": 1}
    assert a["tone"] == "warm", "the sample is untouched"
    assert merge([{"k": 1}, {}], fields=("k",)).value == {"k": None}, "a missing key votes None"


def test_min_agree_below_n_keeps_the_majority_value() -> None:
    three = [_note(), _note(tone=Tone.cold), _note()]
    assert merge(three, fields=FIELDS, abstain=ABSTAIN).disagreed == ("tone",), "unanimous by default"
    got = merge(three, fields=FIELDS, abstain=ABSTAIN, min_agree=2)
    assert got.agreed and got.value.tone is Tone.warm
    lifted = merge([_note(tone=Tone.cold), _note(), _note()], fields=FIELDS, min_agree=2)
    assert lifted.value.tone is Tone.warm, "the majority value replaces the first sample's"
    tags = merge([_note(tags=["a"]), _note(tags=["b", "a"]), _note(tags=["b"])], fields=(), sets=("tags",), min_agree=2)
    assert tags.value.tags == ["a", "b"] and tags.narrowed == ("tags",)


def test_a_tie_below_a_majority_abstains() -> None:
    four = [_note(), _note(), _note(tone=Tone.cold), _note(tone=Tone.cold)]
    assert merge(four, fields=("tone",), abstain=ABSTAIN, min_agree=2).disagreed == ("tone",)


def test_one_sample_agrees_with_itself() -> None:
    got = merge([_note()], fields=FIELDS)
    assert got.agreed and got.n == 1


@pytest.mark.parametrize(("samples", "min_agree"), [([], None), ([{"a": 1}], 0), ([{"a": 1}], 2)])
def test_merge_refuses_no_samples_or_an_impossible_quorum(samples: list[Any], min_agree: int | None) -> None:
    with pytest.raises(ValueError):
        merge(samples, fields=("a",), min_agree=min_agree)


# ---- sample / self_consistent -------------------------------------------------------------------


def _scripted(replies: dict[int, Generated[dict[str, Any]]]) -> tuple[list[int], Any]:
    seen: list[int] = []

    async def sampler(seed: int) -> Generated[dict[str, Any]]:
        seen.append(seed)
        return replies[seed]

    return seen, sampler


def _ok(value: dict[str, Any] | None) -> Generated[dict[str, Any]]:
    return Generated(value=value, outcome="ok")


async def test_sample_runs_every_seed_in_order() -> None:
    seen, sampler = _scripted({1: _ok({"k": 1}), 2: _ok({"k": 2}), 3: _ok({"k": 3})})
    got = await sample(sampler, (3, 1, 2))
    assert seen == [3, 1, 2] and [g.value for g in got] == [{"k": 3}, {"k": 1}, {"k": 2}]


async def test_sample_stops_at_the_first_failed_sample() -> None:
    """A vote needs every sample: the seeds after a failure would be spend with no use."""
    seen, sampler = _scripted({1: Generated(value=None, outcome="unavailable", reason="down"), 2: _ok({"k": 2})})
    got = await sample(sampler, (1, 2))
    assert seen == [1] and len(got) == 1 and got[0].outcome == "unavailable"


async def test_self_consistent_merges_ok_samples() -> None:
    _, sampler = _scripted({1: _ok({"k": "a", "t": "x"}), 2: _ok({"k": "a", "t": "y"})})
    got = await self_consistent(sampler, fields=("k", "t"))
    assert got.ok and got.outcome == "ok" and got.reason is None and len(got.samples) == 2
    assert got.merged == Merged({"k": "a", "t": None}, ("t",), (), 2)


async def test_self_consistent_names_the_failing_sample() -> None:
    _, sampler = _scripted({1: _ok({"k": "a"}), 2: Generated(value=None, outcome="invalid", reason="bad json")})
    got = await self_consistent(sampler, fields=("k",))
    assert got == Consensus("invalid", None, got.samples, "seed 2: bad json") and not got.ok


async def test_self_consistent_an_ok_sample_with_no_value_is_invalid() -> None:
    _, sampler = _scripted({1: _ok(None), 2: _ok({"k": "a"})})
    got = await self_consistent(sampler, fields=("k",))
    assert got.outcome == "invalid" and got.reason == "seed 1: no value" and len(got.samples) == 2


async def test_self_consistent_refuses_no_seeds_or_an_impossible_quorum() -> None:
    _, sampler = _scripted({})
    with pytest.raises(ValueError, match="at least one seed"):
        await self_consistent(sampler, seeds=(), fields=("k",))
    with pytest.raises(ValueError, match="min_agree"):
        await self_consistent(sampler, seeds=(1, 2), fields=("k",), min_agree=3)


async def test_over_the_real_call_path_each_seed_reaches_the_request() -> None:
    def reply(req: GenRequest, _out: type[Any]) -> Note:
        seed = req.settings["seed"]
        return _note(tone=Tone.warm if seed == 1 else Tone.cold)

    gen = StubGenerator(reply)
    role = Role("test.note", tier="local")

    async def sampler(seed: int) -> Generated[Note]:
        return await generate(role, prompt="classify", output=Note, generator=gen, settings={"seed": seed})

    got = await self_consistent(sampler, fields=FIELDS, abstain=ABSTAIN)
    assert [r.settings["seed"] for r in gen.requests] == [1, 2]
    assert got.merged is not None and got.merged.disagreed == ("tone",) and got.merged.value.tone is Tone.unknown
