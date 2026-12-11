"""evals.regold: what is due, one case judged, a window scored once every case settled."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from llm_ports.evals import regold
from llm_ports.evals.regold import Instrument, Replay

NOW = dt.datetime(2026, 12, 9, 15, 0, tzinfo=dt.UTC)  # a Wednesday
EST = dt.timezone(dt.timedelta(hours=-5))  # a fixed offset: no time zone database on the test host
WINDOW = dt.datetime(2026, 12, 5, 8, 0, tzinfo=dt.UTC)  # Saturday 03:00 at UTC-5
CASES: dict[str, dict[str, Any]] = {
    "a": {"case_id": "a", "case_label": "pass", "family": "x"},
    "b": {"case_id": "b", "case_label": "fail", "family": "x"},
    "c": {"case_id": "c", "case_label": "pass", "family": "y"},
    "d": {"case_id": "d", "case_label": "fail", "family": "y"},
}


class MemoryStore:
    """A `regold.Store` in memory; `fail_runs` makes every run write raise."""

    def __init__(self) -> None:
        self.cases: dict[tuple[str, str], dict[str, Any]] = {}
        self.runs: list[dict[str, Any]] = []
        self.fail_runs = False

    async def case_rows(self, sha: str, since: dt.datetime) -> Mapping[str, Mapping[str, Any]]:
        return {k: v for (s, k), v in self.cases.items() if s == sha}

    async def append_case(
        self, *, sha: str, key: str, verdict: str, reason: str | None, recording: Mapping[str, Any]
    ) -> None:
        attempts = self.cases.get((sha, key), {}).get("attempts", 0) + 1
        self.cases[(sha, key)] = {
            "verdict": verdict,
            "reason": reason,
            "recording": dict(recording),
            "attempts": attempts,
        }

    async def latest_run(self, run_kind: str, *, measured: bool = False) -> Mapping[str, Any] | None:
        rows = [r for r in self.runs if r["run_kind"] == run_kind]
        if measured:
            rows = [r for r in rows if r["metrics"].get("verdict") == "measured"]
        return rows[-1] if rows else None

    async def append_run(
        self, run_kind: str, *, params: Mapping[str, Any], metrics: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        if self.fail_runs:
            raise RuntimeError("store down")
        row = {"id": len(self.runs) + 1, "run_kind": run_kind, "params": dict(params), "metrics": dict(metrics)}
        self.runs.append(row)
        return row


def _echo(verdicts: dict[str, str] | None = None) -> Any:
    """A judge that answers the gold's own label, or `verdicts[case_id]` where given."""

    async def judge(case: Mapping[str, Any]) -> dict[str, Any]:
        v = (verdicts or {}).get(case["case_id"], case["case_label"])
        return {"case_id": case["case_id"], "verdict": v, "reason": "", "counts": {"supported": 2}}

    return judge


def _inst(name: str = "reply", prefix: str = "", family: str | None = None, **kw: Any) -> Instrument:
    return Instrument(
        name, f"gold_{name}", prefix, lambda: f"sha-{name}", kw.get("judge", _echo()), lambda: "m1", family
    )


def _replay(*insts: Instrument, **kw: Any) -> Replay:
    return Replay(
        instruments=lambda: insts or (_inst(),),
        cases=lambda: CASES,
        window=lambda now: regold.window_start(now, tz=EST, weekday=5, hour=3),
        reference="model-reference",
        **kw,
    )


def _row(verdict: str, **recording: Any) -> dict[str, Any]:
    return {"verdict": verdict, "attempts": 1, "recording": recording}


class TestPure:
    def test_load_cases_keeps_only_replayable(self, tmp_path: Path) -> None:
        p = tmp_path / "gold.jsonl"
        p.write_text(
            json.dumps({"case_id": "a", "replayable": True}) + "\n\n" + json.dumps({"case_id": "b"}) + "\n",
            encoding="utf-8",
        )
        assert list(regold.load_cases(p)) == ["a"]

    @pytest.mark.parametrize(
        ("now", "start"),
        [
            (dt.datetime(2026, 12, 5, 7, 59, tzinfo=dt.UTC), dt.datetime(2026, 11, 28, 8, 0, tzinfo=dt.UTC)),
            (dt.datetime(2026, 12, 5, 8, 0, tzinfo=dt.UTC), WINDOW),
            (NOW, WINDOW),
        ],
    )
    def test_the_weekly_window_opens_on_its_local_hour(self, now: dt.datetime, start: dt.datetime) -> None:
        assert regold.window_start(now, tz=EST, weekday=5, hour=3) == start

    def test_the_longest_prefix_names_the_instrument(self) -> None:
        reply, claims = _inst(), _inst("claims", "claims/")
        assert regold.instrument_for("claims/a", (reply, claims)) == (claims, "a")
        assert regold.instrument_for("a", (reply, claims)) == (reply, "a")

    def test_an_instrument_is_graded_on_its_family_only(self) -> None:
        assert list(regold.cases_for(_inst(family="y"), CASES)) == ["c", "d"]
        assert list(regold.cases_for(_inst(), CASES)) == ["a", "b", "c", "d"]

    def test_a_failure_is_retried_until_its_attempts_run_out(self) -> None:
        assert not regold.settled(None)
        assert regold.settled(_row("pass"))
        assert not regold.settled(_row("could_not_run"))
        assert regold.settled({"verdict": "could_not_run", "attempts": 3})
        assert not regold.settled({"verdict": "could_not_run", "attempts": 3}, max_attempts=4)

    def test_an_abstention_is_settled_and_is_not_a_failure(self) -> None:
        row = _row("could_not_run", case_label=regold.UNJUDGEABLE)
        assert regold.abstained(row)
        assert regold.settled(row)
        assert not regold.abstained(_row("could_not_run"))
        assert not regold.abstained(None)


class TestMetrics:
    def test_an_echo_judge_measures_perfect_agreement_per_family(self) -> None:
        rows = {c: _row(v["case_label"], counts={"supported": 1}) for c, v in CASES.items()}
        m = regold.metrics(rows, CASES, reference="model-reference")
        assert (m["verdict"], m["kappa"], m["reference"], m["claims"]) == (
            "measured",
            1.0,
            "model-reference",
            {"supported": 4},
        )
        assert sorted(m["families"]) == ["x", "y"]
        assert m["families"]["x"]["n_cases"] == 2
        assert "families" not in m["families"]["x"]

    def test_the_counts_lead_and_the_verdict_follows_what_was_added(self) -> None:
        rows = {c: _row(v["case_label"]) for c, v in CASES.items()}
        keys = list(regold.metrics(rows, CASES, reference="r", extra=lambda _r, _ran: {"mine": 1}))
        assert keys[:7] == ["n_cases", "rows", "missing", "ran", "abstained_cases", "could_not_run_cases", "coverage"]
        assert keys[7:12] == ["reference", "claims", "mine", "verdict", "kappa"]
        assert keys[-1] == "families"

    def test_a_missing_case_is_could_not_run_and_says_how_many(self) -> None:
        m = regold.metrics({"a": _row("pass")}, CASES, reference="r")
        assert (m["verdict"], m["reason"]) == ("could_not_run", "replay incomplete: 3 of 4 case(s) have no row yet")
        assert "kappa" not in m

    def test_a_case_that_could_not_run_keeps_the_libraries_reason(self) -> None:
        rows = {c: _row(v["case_label"]) for c, v in CASES.items()} | {"d": _row("could_not_run")}
        m = regold.metrics(rows, CASES, reference="r")
        assert (m["verdict"], m["missing"], m["could_not_run_cases"]) == ("could_not_run", 0, 1)
        assert m["reason"] and "no row yet" not in m["reason"]

    def test_an_abstained_case_is_out_of_the_agreement(self) -> None:
        rows = {c: _row(v["case_label"]) for c, v in CASES.items()}
        rows["d"] = _row("could_not_run", case_label=regold.UNJUDGEABLE)
        m = regold.metrics(
            rows, {k: {kk: vv for kk, vv in v.items() if kk != "family"} for k, v in CASES.items()}, reference="r"
        )
        assert (m["verdict"], m["ran"], m["abstained_cases"], m["coverage"]) == ("measured", 3, 1, 0.75)

    def test_extra_sees_the_cases_that_reached_a_verdict_at_every_level(self) -> None:
        rows = {c: _row(v["case_label"], grammar=c != "a") for c, v in CASES.items()}

        def extra(rs: Mapping[str, Any], ran: Any) -> dict[str, Any]:
            return {"no_grammar": sum(1 for c in ran if rs[c]["recording"]["grammar"] is False)}

        m = regold.metrics(rows, CASES, reference="r", extra=extra)
        assert (m["no_grammar"], m["families"]["x"]["no_grammar"], m["families"]["y"]["no_grammar"]) == (1, 1, 0)


class TestReplay:
    async def test_every_case_of_every_instrument_is_due_then_none(self) -> None:
        store, r = MemoryStore(), _replay(_inst(), _inst("claims", "claims/", family="y"))
        assert await r.due(store, now=NOW) == ["a", "b", "c", "claims/c", "claims/d", "d"]
        for key in await r.due(store, now=NOW):
            await r.run_one(store, key, now=NOW)
        assert await r.due(store, now=NOW) == []

    async def test_nothing_is_due_while_closed(self) -> None:
        assert await _replay(is_open=lambda _now: False).due(MemoryStore(), now=NOW) == []

    async def test_a_new_config_makes_every_case_due_again(self) -> None:
        store, sha = MemoryStore(), ["one"]
        inst = Instrument("reply", "gold_reply", "", lambda: sha[0], _echo(), lambda: None)
        r = _replay(inst)
        for key in await r.due(store, now=NOW):
            await r.run_one(store, key, now=NOW)
        sha[0] = "two"
        assert await r.due(store, now=NOW) == ["a", "b", "c", "d"]

    async def test_the_last_settled_case_scores_the_window(self) -> None:
        store, r = MemoryStore(), _replay()
        outs = [await r.run_one(store, k, now=NOW) for k in ("a", "b", "c", "d")]
        assert [o["scored"] for o in outs[:3]] == [None, None, None]
        assert outs[3]["scored"] == {
            "verdict": "measured",
            "landed": True,
            "unchanged": False,
            "learn_run_id": 1,
            "kappa": 1.0,
            "error": None,
        }
        assert outs[3]["config_sha"] == "sha-reply"
        assert store.runs[0]["params"] == {"config_sha": "sha-reply", "window": WINDOW.isoformat(), "model": "m1"}
        rec = store.cases[("sha-reply", "a")]["recording"]
        assert (rec["instrument"], rec["reference"], rec["window"]) == ("reply", "model-reference", WINDOW.isoformat())

    async def test_a_key_the_gold_no_longer_holds_is_said_and_writes_nothing(self) -> None:
        store, r = MemoryStore(), _replay(_inst(family="y"))
        out = await r.run_one(store, "a", now=NOW)
        assert (out["verdict"], out["reason"]) == ("could_not_run", "case not in the instrument's replayable gold")
        assert store.cases == {}

    async def test_a_stubborn_failure_becomes_a_hole_the_score_reports(self) -> None:
        store, r = MemoryStore(), _replay(_inst(judge=_echo({"d": "could_not_run"})))
        for key in ("a", "b", "c", "d", "d"):
            await r.run_one(store, key, now=NOW)
        assert await r.due(store, now=NOW) == ["d"]
        assert store.runs == []
        out = await r.run_one(store, "d", now=NOW)
        assert await r.due(store, now=NOW) == []
        assert out["scored"]["verdict"] == "could_not_run"
        assert store.runs[0]["metrics"]["could_not_run_cases"] == 1

    async def test_the_same_state_lands_one_row_not_one_per_measure(self) -> None:
        store, r = MemoryStore(), _replay()
        for key in ("a", "b", "c", "d"):
            await r.run_one(store, key, now=NOW)
        again = await r.measure(store, now=NOW)
        assert (again["landed"], again["unchanged"], again["learn_run_id"], len(store.runs)) == (True, True, 1, 1)

    async def test_a_changed_parameter_is_a_new_state(self) -> None:
        store, r = MemoryStore(), _replay()
        for key in ("a", "b", "c", "d"):
            await r.run_one(store, key, now=NOW)
        r2 = _replay(params=lambda inst, sha, since: {"judge_config_sha": sha, "window": since.isoformat()})
        out = await r2.measure(store, now=NOW)
        assert (out["unchanged"], out["judge_config_sha"], len(store.runs)) == (False, "sha-reply", 2)

    async def test_a_score_that_cannot_land_is_said_and_never_raises(self, caplog: pytest.LogCaptureFixture) -> None:
        store, r = MemoryStore(), _replay()
        store.fail_runs = True
        outs = [await r.run_one(store, k, now=NOW) for k in ("a", "b", "c", "d")]
        assert outs[3]["scored"]["landed"] is False
        assert outs[3]["scored"]["error"] == "RuntimeError: store down"
        assert len(store.cases) == 4

    async def test_a_store_that_cannot_be_read_on_completion_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        store, r = MemoryStore(), _replay()

        async def boom(_store: Any, _inst: Any, _since: Any) -> dict[str, Any]:
            raise RuntimeError("read down")

        object.__setattr__(r, "rows_for", boom)
        with caplog.at_level("WARNING", logger="llm_ports.evals.regold"):
            out = await r.score_if_complete(store, _inst(), now=NOW)
        assert out == {"landed": False, "error": "RuntimeError: read down"}
        assert "scoring reply on completion failed" in caplog.text

    async def test_measure_and_board_put_the_first_instrument_on_top(self) -> None:
        store, r = MemoryStore(), _replay(_inst(), _inst("claims", "claims/", family="y"))
        for key in await r.due(store, now=NOW):
            await r.run_one(store, key, now=NOW)
        m = await r.measure(store, now=NOW)
        assert (m["n_cases"], m["claims"]["n_cases"], m["landed"]) == (4, 2, True)
        b = await r.board(store, now=NOW)
        assert (b["run_kind"], b["progress"], b["claims"]["progress"]) == (
            "gold_reply",
            {"cases": 4, "judged": 4},
            {"cases": 2, "judged": 2},
        )
        assert b["measured"]["run_kind"] == b["newest"]["run_kind"] == "gold_reply"
        assert b["claims"]["config_sha"] == "sha-claims"
