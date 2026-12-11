"""evals.regold -- a labelled gold set replayed through judges, case by case, window by window.

A judge's agreement with a gold is only evidence about the judge that is running now, so the gold
is replayed again whenever the judge's configuration changes and once per window besides. This
module is that replay with the storage, the clock and the judges injected:

- an `Instrument` is one judge graded by the gold (its identity, its work-key prefix, its call);
- a `Store` keeps one row per judged case and one row per scored window;
- a `Replay` lists what is due, judges one case, and scores a window once every case settled.

The scoring itself is `calibration.score_replay`: never a kappa on a subset. `metrics` adds what
a stored row carries beside it (the reference, summed claim counts, each family on its own).

A case row is a mapping with `verdict` (`pass`, `fail` or `could_not_run`), `attempts` and
`recording`; a run row is a mapping with `id`, `params` and `metrics`. Both are whatever the
store returns, read here and never mutated.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from llm_ports.evals.calibration import MEASURED, score_replay

_log = logging.getLogger("llm_ports.evals.regold")

#: `recording["case_label"]` of a case the judge abstained on: settled, scored by nobody.
UNJUDGEABLE = "unjudgeable"
#: The verdict of a case, or a window, that is not a measurement.
COULD_NOT_RUN = "could_not_run"
_ERROR_CAP = 300
_COUNT_KEYS = ("n_cases", "rows", "missing", "ran", "abstained_cases", "could_not_run_cases", "coverage")

Case = Mapping[str, Any]
Row = Mapping[str, Any]
#: Extra keys for a stored score: called with the rows and the case ids that reached a verdict.
Extra = Callable[[Mapping[str, Row], Sequence[str]], Mapping[str, Any]]


@dataclass(frozen=True)
class Instrument:
    """One judge graded by the gold.

    Attributes:
        name: Its name in results and recordings.
        run_kind: The kind its scored windows are stored under.
        prefix: Its work-key prefix; a work key is `prefix + case_id`.
        sha: Its configuration identity, read when needed. A change makes every case due.
        judge: Judges one case. Returns a mapping with at least `verdict` and `reason`; an
            abstention is `verdict` `could_not_run` with `case_label` `UNJUDGEABLE`.
        model: The model it runs on, for the stored parameters; None when it has none.
        family: The gold family (`case["family"]`) it is graded on; None is every case.
    """

    name: str
    run_kind: str
    prefix: str
    sha: Callable[[], str]
    judge: Callable[[Case], Awaitable[Mapping[str, Any]]]
    model: Callable[[], str | None]
    family: str | None = None


class Store(Protocol):
    """Where a replay keeps its rows. Each write is durable when it returns."""

    async def case_rows(self, sha: str, since: dt.datetime) -> Mapping[str, Row]:
        """The newest case row per WORK KEY under configuration `sha`, written at or after `since`."""
        ...

    async def append_case(self, *, sha: str, key: str, verdict: str, reason: str | None, recording: Row) -> None:
        """Keep one judged case."""
        ...

    async def latest_run(self, run_kind: str, *, measured: bool = False) -> Row | None:
        """The newest scored window of `run_kind`; with `measured`, the newest whose verdict is measured."""
        ...

    async def append_run(self, run_kind: str, *, params: Row, metrics: Row) -> Row:
        """Keep one scored window; the returned row carries its `id`."""
        ...


def load_cases(path: Path) -> dict[str, dict[str, Any]]:
    """The replayable cases of a JSON-lines gold file, by `case_id`.

    Args:
        path: One JSON object per line; blank lines are skipped.

    Returns:
        The cases whose `replayable` is truthy.

    Raises:
        OSError: The file cannot be read.
        ValueError: A line is not JSON.
        KeyError: A replayable case has no `case_id`.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["case_id"]: r for r in rows if r.get("replayable")}


def cases_for(inst: Instrument, cases: Mapping[str, Case]) -> dict[str, Case]:
    """The cases `inst` is graded on: its family's, or all of them. Never raises."""
    return {c: v for c, v in cases.items() if inst.family is None or v.get("family") == inst.family}


def instrument_for(key: str, instruments: Sequence[Instrument]) -> tuple[Instrument, str]:
    """The instrument and case id of a work key: the longest prefix that matches wins.

    Raises:
        ValueError: No instrument's prefix matches (none has the empty prefix).
    """
    inst = max((i for i in instruments if key.startswith(i.prefix)), key=lambda i: len(i.prefix))
    return inst, key[len(inst.prefix) :]


def window_start(now: dt.datetime, *, tz: dt.tzinfo, weekday: int, hour: int) -> dt.datetime:
    """The start of a weekly window: the latest `weekday` at `hour`:00 in `tz`, at or before `now`.

    Args:
        now: An aware datetime.
        tz: The zone the window opens in, as the caller's own `tzinfo`: this module looks up no
            zone by name, so it needs no time zone database.
        weekday: `datetime.weekday()` numbering, Monday 0.
        hour: Local hour the window opens.

    Returns:
        The start in UTC.
    """
    local = now.astimezone(tz)
    start = (local - dt.timedelta(days=(local.weekday() - weekday) % 7)).replace(
        hour=hour, minute=0, second=0, microsecond=0
    )
    if start > local:
        start -= dt.timedelta(days=7)
    return start.astimezone(dt.UTC)


def abstained(row: Row | None) -> bool:
    """True when the row is an abstention, not a failure to run. Never raises."""
    return bool(row) and ((row or {}).get("recording") or {}).get("case_label") == UNJUDGEABLE


def settled(row: Row | None, *, max_attempts: int = 3) -> bool:
    """True once a case is done for its window.

    It reached a verdict, abstained, or could not run `max_attempts` times (a hole the score
    reports). A failure short of that is retried.
    """
    if row is None:
        return False
    return row["verdict"] in ("pass", "fail") or abstained(row) or int(row.get("attempts") or 1) >= max_attempts


def same_state(last: Row, params: Row, metrics: Row) -> bool:
    """True when the newest stored run already says this: the same parameters and the same metrics."""
    return dict(last.get("params") or {}) == dict(params) and dict(last.get("metrics") or {}) == dict(metrics)


def metrics(
    rows: Mapping[str, Row], cases: Mapping[str, Case], *, reference: str, extra: Extra | None = None
) -> dict[str, Any]:
    """Score a window's case rows against the gold, as the mapping a store keeps.

    Args:
        rows: Case id to its newest row.
        cases: Case id to the gold case; `case_label` is the gold's label, `family` optional.
        reference: Who labelled the gold; stored beside the score.
        extra: Further keys to store, computed from the rows and the ids that reached a verdict.

    Returns:
        `calibration.ReplayScore.as_dict()` plus `reference`, `claims` (each row's
        `recording["counts"]` summed) and `extra`'s keys. A measured score over cases that
        carry a `family` also holds `families`: each family scored on its own, the same way.

    Invariants:
        - One missing or unanswered case makes the whole window `could_not_run`.
        - An abstained case is settled and out of the agreement.
    """
    got = {c: rows[c]["verdict"] for c in cases if c in rows}
    s = score_replay(got, {c: cases[c]["case_label"] for c in cases}, abstained={c for c in got if abstained(rows[c])})
    claims: dict[str, int] = {}
    for c in got:
        for k, n in ((rows[c].get("recording") or {}).get("counts") or {}).items():
            claims[k] = claims.get(k, 0) + int(n)
    ran = [c for c, v in got.items() if v in ("pass", "fail")]
    scored = s.as_dict()
    counts = {k: scored.pop(k) for k in _COUNT_KEYS}
    # Counts first, then what this module adds, then the verdict and what follows from it: the
    # key order a consumer's stored rows already have.
    out = {**counts, "reference": reference, "claims": claims, **(extra(rows, ran) if extra else {}), **scored}
    if s.verdict != MEASURED or s.agreement is None:
        if s.missing:
            out["reason"] = f"replay incomplete: {s.missing} of {s.n_cases} case(s) have no row yet"
        return out
    families = sorted({str(c["family"]) for c in cases.values() if c.get("family")})
    if families:
        out["families"] = {
            f: metrics(
                rows,
                {
                    k: {kk: vv for kk, vv in c.items() if kk != "family"}
                    for k, c in cases.items()
                    if c.get("family") == f
                },
                reference=reference,
                extra=extra,
            )
            for f in families
        }
    return out


def _params(inst: Instrument, sha: str, since: dt.datetime) -> dict[str, Any]:
    return {"config_sha": sha, "window": since.isoformat(), "model": inst.model()}


@dataclass(frozen=True)
class Replay:
    """A gold replayed through its instruments.

    Attributes:
        instruments: The judges the gold grades, read when needed. The first is the primary:
            `measure` and `board` put its result at the top level and the others under their names.
        cases: The replayable gold, by case id, read when needed.
        window: The start of the window `now` falls in.
        reference: Who labelled the gold.
        is_open: False while nothing may be dispatched (`due` is then empty).
        max_attempts: Tries a case gets in one window before it stays a hole.
        params: The stored parameters of a scored window, from the instrument, its sha and the
            window start. They are the window's identity: `measure_one` writes a new row only
            when they or the metrics changed.
        extra: Passed to `metrics`.
    """

    instruments: Callable[[], Sequence[Instrument]]
    cases: Callable[[], Mapping[str, Case]]
    window: Callable[[dt.datetime], dt.datetime]
    reference: str
    is_open: Callable[[dt.datetime], bool] = lambda _now: True
    max_attempts: int = 3
    params: Callable[[Instrument, str, dt.datetime], dict[str, Any]] = _params
    extra: Extra | None = None

    def cases_for(self, inst: Instrument) -> dict[str, Case]:
        """The cases `inst` is graded on."""
        return cases_for(inst, self.cases())

    def settled(self, row: Row | None) -> bool:
        """`settled` under this replay's `max_attempts`."""
        return settled(row, max_attempts=self.max_attempts)

    async def rows_for(self, store: Store, inst: Instrument, since: dt.datetime) -> dict[str, Row]:
        """The newest row per case id of one instrument in the window (its sha, its prefix stripped)."""
        rows = await store.case_rows(inst.sha(), since)
        n = len(inst.prefix)
        return {k[n:]: v for k, v in rows.items() if k.startswith(inst.prefix)}

    async def due(self, store: Store, *, now: dt.datetime) -> list[str]:
        """The work keys, every instrument, with no settled row in the current window; [] while closed."""
        if not self.is_open(now):
            return []
        since, out = self.window(now), []
        for inst in self.instruments():
            rows = await self.rows_for(store, inst, since)
            out += [inst.prefix + c for c in self.cases_for(inst) if not self.settled(rows.get(c))]
        return sorted(out)

    async def run_one(self, store: Store, key: str, *, now: dt.datetime) -> dict[str, Any]:
        """Judge the one case a work key names, keep its row, and score the window if that settled it.

        Returns:
            The judge's mapping plus `instrument`, `config_sha` and `scored`
            (`score_if_complete`'s result). A key whose case the instrument no longer holds
            returns `could_not_run` with the reason and writes nothing.
        """
        inst, case_id = instrument_for(key, self.instruments())
        cases = self.cases_for(inst)
        if case_id not in cases:
            return {
                "case_id": case_id,
                "instrument": inst.name,
                "verdict": COULD_NOT_RUN,
                "reason": "case not in the instrument's replayable gold",
            }
        out = dict(await inst.judge(cases[case_id]))
        sha = inst.sha()
        recording = {
            **out,
            "instrument": inst.name,
            "reference": self.reference,
            "window": self.window(now).isoformat(),
        }
        await store.append_case(
            sha=sha, key=key, verdict=out["verdict"], reason=out.get("reason") or None, recording=recording
        )
        scored = await self.score_if_complete(store, inst, now=now)
        return {**out, "instrument": inst.name, "config_sha": sha, "scored": scored}

    async def score_if_complete(self, store: Store, inst: Instrument, *, now: dt.datetime) -> dict[str, Any] | None:
        """Score `inst`'s window the moment every case is settled.

        Returns:
            None while cases are still due; else the stored run's `verdict`, `landed`,
            `unchanged`, `learn_run_id`, `kappa` and `error`. Never raises: the case row is
            already kept, so a failed score is logged at WARNING and returned as
            `{"landed": False, "error": ...}` for a later `measure` to retry.
        """
        try:
            rows = await self.rows_for(store, inst, self.window(now))
            if not all(self.settled(rows.get(c)) for c in self.cases_for(inst)):
                return None
            out = await self.measure_one(store, inst, now=now)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            _log.warning("regold: scoring %s on completion failed: %s", inst.name, error)
            return {"landed": False, "error": error}
        return {k: out.get(k) for k in ("verdict", "landed", "unchanged", "learn_run_id", "kappa", "error")}

    async def measure_one(self, store: Store, inst: Instrument, *, now: dt.datetime) -> dict[str, Any]:
        """Score one instrument's window into one stored run.

        Returns:
            The metrics and the parameters plus `landed`; with `unchanged` and `learn_run_id`
            when it landed, `error` when it did not. A run equal to the newest stored one
            (`same_state`) writes nothing and says `unchanged`. Never raises on a store failure.
        """
        sha, since = inst.sha(), self.window(now)
        m = metrics(
            await self.rows_for(store, inst, since), self.cases_for(inst), reference=self.reference, extra=self.extra
        )
        params = self.params(inst, sha, since)
        try:
            last = await store.latest_run(inst.run_kind)
            if last and same_state(last, params, m):
                return {**m, **params, "landed": True, "unchanged": True, "learn_run_id": last["id"]}
            row = await store.append_run(inst.run_kind, params=params, metrics=m)
            return {**m, **params, "landed": True, "unchanged": False, "learn_run_id": row["id"]}
        except Exception as exc:  # the stored run is the product: say it did not land
            return {**m, **params, "landed": False, "error": f"{type(exc).__name__}: {exc}"[:_ERROR_CAP]}

    async def measure(self, store: Store, *, now: dt.datetime) -> dict[str, Any]:
        """Score the current window of every instrument, one stored run each.

        Returns:
            The primary instrument's result at the top level, each other one's under its name;
            `landed` is true only when every instrument's run is on file.
        """
        insts = list(self.instruments())
        first, *rest = [await self.measure_one(store, inst, now=now) for inst in insts]
        others = {inst.name: out for inst, out in zip(insts[1:], rest, strict=True)}
        return {**first, **others, "landed": first["landed"] and all(o["landed"] for o in others.values())}

    async def board_one(self, store: Store, inst: Instrument, *, now: dt.datetime) -> dict[str, Any]:
        """One instrument as one read: its config, its newest measured run, its newest run, the window's progress."""
        since = self.window(now)
        done = await self.rows_for(store, inst, since)
        return {
            "config_sha": inst.sha(),
            "window": since.isoformat(),
            "reference": self.reference,
            "run_kind": inst.run_kind,
            "progress": {"cases": len(self.cases_for(inst)), "judged": len(done)},
            "measured": await store.latest_run(inst.run_kind, measured=True),
            "newest": await store.latest_run(inst.run_kind),
        }

    async def board(self, store: Store, *, now: dt.datetime) -> dict[str, Any]:
        """Every instrument's `board_one`: the primary at the top level, the others under their names."""
        insts = list(self.instruments())
        first, *rest = [await self.board_one(store, inst, now=now) for inst in insts]
        return {**first, **{inst.name: b for inst, b in zip(insts[1:], rest, strict=True)}}


__all__ = [
    "COULD_NOT_RUN",
    "UNJUDGEABLE",
    "Case",
    "Extra",
    "Instrument",
    "Replay",
    "Row",
    "Store",
    "abstained",
    "cases_for",
    "instrument_for",
    "load_cases",
    "metrics",
    "same_state",
    "settled",
    "window_start",
]
