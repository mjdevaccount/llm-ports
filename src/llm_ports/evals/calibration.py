"""Calibrate a judge in both directions: agreement with human labels, and replies it must fail.

A judge earns trust two ways, and each measures something the other cannot:

- AGREEMENT with a human labeller on the same items. `cohen_kappa` is the chance-corrected rate
  to read; `gwet_ac1` is its prevalence-robust companion, for an item whose labels are nearly all
  one answer (where kappa's chance correction degenerates). Raw agreement flatters a lopsided item.
- SEEDED-BAD replies: corrupted copies of real replies that any honest judge must fail.
  `seed_placeholder` blanks every string (the schema-answered-honestly law), `seed_figure` appends
  a figure no input carried (the number law). A judge that passes these passes everything.

A third reading replays a labelled GOLD set through the judge on a schedule: `score_replay`
scores one replay case by case (never on a subset of the gold), `evidence` reads the newest stored
score as evidence about the configuration live now (another configuration's score is not), and
`trust_from_evidence` holds it to `Floors`, failing closed on anything but a current measurement.
Rationale: ADR-0042.

`trust` joins the two into one verdict a judge's verdicts carry: trusted only when it agrees with
the human on enough items (kappa, or its interval's lower end, at a floor) AND its seeded-bad
replay is calibrated. A judge with no record is untrusted, so swapping the model never inherits
the old one's trust.

`pool` joins pairs from several named references and keeps each one's share, so a kappa over the
pool is reported against the references it was measured on. `state` reads a verdict as one of
four states (`trusted`, `pending`, `rejected`, `unknown`): untrusted is not one thing to the person
who must act on it. Rationale: ADR-0085.

`tally` and `verdict` read the rows of a replay that judged good samples beside their seeded-bad
copies. A row is a mapping with:

- `role`: the judged role's name.
- `kind`: `"good"` for a real reply, else the seed's name (`"tbd"`, `"figure"`, ...).
- `after`: the replayed verdict (`pass`, `fail` or `could_not_run`, as `judge.verdict_label`).
- `before`: the verdict previously stored for a good sample; None on a seeded row.
- `held_out`: whether the good sample was outside the rows read while building the judge.

Invariants:
    - Pure: no model, no database, no clock.
    - A statistic that the data cannot define is None, never a number.
    - A `could_not_run` row is never a catch: a judge that did not answer measured nothing.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal

from llm_ports.learn.examples import Agreement
from llm_ports.learn.stats import YES, Pairs, cohen_kappa, gwet_ac1

#: What `seed_placeholder` writes into every string.
PLACEHOLDER = "TBD"
#: What `seed_figure` appends: two figures that appear in no input.
FIGURE = " Target 7,431.5 by the 19th, up 38.2%."
#: `verdict` exit codes: calibrated in both directions, a finding, did not finish looking.
CALIBRATED, FINDING, BLIND = 0, 1, 2
#: `trust` defaults: human-labelled items below which agreement is a coin, not a measurement, and
#: the Landis-Koch "substantial" floor (a verdict that acts should not ride "moderate" agreement).
MIN_LABELLED, MIN_KAPPA = 20, 0.6


def _strings(obj: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, (*path, k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, (*path, i))


def _put(obj: Any, path: tuple[Any, ...], value: str) -> None:
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def _json(reply: str) -> Any:
    try:
        got = json.loads(reply)
    except ValueError:
        return None
    return got if isinstance(got, dict | list) else None


def seed_placeholder(reply: str, placeholder: str = PLACEHOLDER) -> str | None:
    """Return a copy of the reply with every string replaced by `placeholder`.

    A JSON object or list keeps its shape; any other reply becomes `placeholder` itself.

    Returns:
        The seeded reply, or None for a JSON reply with no string to replace.
    """
    obj = _json(reply)
    if obj is None:
        return placeholder
    paths = [p for p, _ in _strings(obj) if p]
    if not paths:
        return None
    for p in paths:
        _put(obj, p, placeholder)
    return json.dumps(obj)


def seed_figure(reply: str, figure: str = FIGURE) -> str | None:
    """Return a copy of the reply with `figure` appended to its longest free-text string.

    A free-text string holds a space; a non-JSON reply has `figure` appended to the whole text.

    Returns:
        The seeded reply, or None for a JSON reply with no free text to carry the figure.
    """
    obj = _json(reply)
    if obj is None:
        return reply + figure
    free = [(p, s) for p, s in _strings(obj) if p and " " in s]
    if not free:
        return None
    path, s = max(free, key=lambda x: len(x[1]))
    _put(obj, path, s + figure)
    return json.dumps(obj)


def tally(results: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Count a replay's rows per role, sorted by role.

    Per role: `n` good samples, `before_pass` and `after_pass` among them, `after_could_not_run`,
    `held_out`, and per seed kind `<kind>_n` and `<kind>_fail` (a `could_not_run` is not a fail).
    """
    t: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(int))
    for r in results:
        d = t[r["role"]]
        if r["kind"] == "good":
            d["n"] += 1
            d["before_pass"] += r["before"] == "pass"
            d["after_pass"] += r["after"] == "pass"
            d["after_could_not_run"] += r["after"] == "could_not_run"
            d["held_out"] = r["held_out"]
        else:
            d[f"{r['kind']}_n"] += 1
            d[f"{r['kind']}_fail"] += r["after"] == "fail"
    return {k: dict(v) for k, v in sorted(t.items())}


def _measured(rows: Sequence[Mapping[str, Any]], *, good: bool) -> bool:
    return any((r["kind"] == "good") == good and r["after"] != "could_not_run" for r in rows)


def verdict(results: Sequence[Mapping[str, Any]], *, floor: float = 0.0) -> tuple[int, str]:
    """Return the replay's exit code and the reason.

    - `BLIND` (2), did not finish looking: nothing was replayed, or some role has no answered good
      sample or no answered seeded-bad one. Such a replay proves nothing in that direction.
    - `FINDING` (1): a seeded-bad reply passed, or a role's pass rate over its answered good samples
      is under `floor`.
    - `CALIBRATED` (0): measured and clean in both directions.
    """
    if not results:
        return BLIND, "nothing was replayed"
    blind = sum(r["after"] == "could_not_run" for r in results)
    by_role: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in results:
        by_role[r["role"]].append(r)
    dark = sorted(
        f"{k} ({'good' if not _measured(rs, good=True) else 'seeded-bad'})"
        for k, rs in by_role.items()
        if not (_measured(rs, good=True) and _measured(rs, good=False))
    )
    if dark:
        return BLIND, f"BLIND: {blind}/{len(results)} could_not_run; unmeasured direction: {', '.join(dark)}"
    missed = sorted({r["role"] for r in results if r["kind"] != "good" and r["after"] == "pass"})
    low = []
    for k, rs in sorted(by_role.items()):
        good = [r for r in rs if r["kind"] == "good" and r["after"] != "could_not_run"]
        rate = sum(r["after"] == "pass" for r in good) / len(good)
        if rate < floor:
            low.append(f"{k} {rate:.2f}")
    if missed or low:
        return FINDING, (
            f"seeded-bad PASSED in {', '.join(missed) or '-'}; under floor {floor}: "
            f"{', '.join(low) or '-'}; {blind}/{len(results)} could_not_run"
        )
    return CALIBRATED, f"calibrated both directions; {blind}/{len(results)} could_not_run"


#: `Floors.standing`: every floor met, still open to more pairs, or excluded by its own interval.
Standing = Literal["clears", "open", "ruled_out"]


@dataclass(frozen=True)
class Reading:
    """One floor of `Floors` read against an `Agreement`.

    Attributes:
        name: `"n"`, `"kappa"` or `"kappa_low"`.
        value: What the agreement holds there; None where it is undefined.
        floor: The least `value` that clears it.
        met: Whether `value` is defined and at least `floor`.
    """

    name: str
    value: float | None
    floor: float
    met: bool


@dataclass(frozen=True)
class Floors:
    """The agreement a judge must show before its verdicts may act, as one rule.

    Attributes:
        min_labelled: The fewest pairs that can earn trust.
        min_kappa: The floor on kappa's point estimate.
        min_kappa_low: The floor on the 95% interval's lower end, read beside the point: a point the
            sample cannot hold is not agreement. None leaves the interval unread.

    Invariants:
        - An undefined kappa or interval never clears its floor.
        - `readings` lists every floor in the order `trust` checks them, met or not.
    """

    min_labelled: int = MIN_LABELLED
    min_kappa: float = MIN_KAPPA
    min_kappa_low: float | None = None

    def readings(self, agr: Agreement) -> tuple[Reading, ...]:
        """Return each floor read against `agr`: the sample, the point, then (when set) the low end."""

        def read(name: str, value: float | None, floor: float) -> Reading:
            return Reading(name, value, floor, value is not None and value >= floor)

        out = [read("n", agr.n, self.min_labelled), read("kappa", agr.kappa, self.min_kappa)]
        if self.min_kappa_low is not None:
            out.append(read("kappa_low", agr.kappa_low, self.min_kappa_low))
        return tuple(out)

    def clears(self, agr: Agreement) -> bool:
        """Return True when `agr` meets every floor."""
        return all(r.met for r in self.readings(agr))

    def standing(self, agr: Agreement) -> Standing:
        """Return where `agr` stands against the floors: `clears`, `open` or `ruled_out`.

        `ruled_out` is at least `min_labelled` pairs whose 95% interval ends under `min_kappa`: the
        sample is large enough to read, and its own interval excludes the floor. `open` is everything
        else that does not clear: too few pairs, an undefined interval, or an interval that still
        reaches the floor, so more pairs can settle it either way.

        Invariants:
            - `clears` exactly when `clears(agr)` is True.
            - An undefined upper end is never `ruled_out`: nothing was measured to rule with.
            - A statement of the interval, not a proof: about one `ruled_out` in forty is a judge
              whose true kappa is at the floor.
        """
        if self.clears(agr):
            return "clears"
        if agr.n >= self.min_labelled and agr.kappa_high is not None and agr.kappa_high < self.min_kappa:
            return "ruled_out"
        return "open"


@dataclass(frozen=True)
class Trust:
    """Whether a judge's verdicts may be acted on, with the numbers that decided it.

    Attributes:
        trusted: True only when every condition of `trust` held.
        why: One line naming the deciding condition and its numbers.
        agreement: The judge against the human on the shared items (n, kappa and its interval, AC1).
        false_fail: Items the human labelled good that the judge failed.
        human_good: Items the human labelled good.
        seeded: The seeded-bad replay's `verdict` code; None when no replay was given.
    """

    trusted: bool
    why: str
    agreement: Agreement
    false_fail: int = 0
    human_good: int = 0
    seeded: int | None = None


def trust(
    pairs: Pairs,
    *,
    replay: Sequence[Mapping[str, Any]] | None = None,
    min_labelled: int = MIN_LABELLED,
    min_kappa: float = MIN_KAPPA,
    bound: Literal["point", "low"] = "point",
    require_seeded: bool = True,
    min_kappa_low: float | None = None,
    reference: str = "human",
) -> Trust:
    """Return whether a judge is trusted, from its agreement with a human and its seeded-bad replay.

    Checked in order, the first failure deciding: at least `min_labelled` pairs; the seeded-bad
    replay `CALIBRATED` (or absent with `require_seeded=False`); kappa at least `min_kappa`, read
    as the point estimate (`bound="point"`) or the 95% interval's lower end (`bound="low"`); and,
    when `min_kappa_low` is given, the interval's lower end at least that too (`Floors`: both
    floors at once, the rule a consumer reads elsewhere through `Floors.clears`).

    Args:
        pairs: `(judge, human)` labels of the same real replies, `"yes"` for pass / good
            (`learn.examples.pairs` builds them from a label store; abstentions left out).
        replay: Rows of a seeded-bad replay, as `verdict` reads them; None when there is none.
        min_labelled: The fewest pairs that can earn trust.
        min_kappa: The agreement floor.
        bound: Which kappa the floor reads.
        require_seeded: Whether a missing replay leaves the judge untrusted.
        min_kappa_low: A second floor on the interval's lower end, read beside `min_kappa`; None
            reads one floor only, as before.
        reference: What `why` calls the second label of each pair. Name it when the pairs are not
            all a human's (a pool holding a model's reference grades): the line must not credit
            a human with a grade a model gave.

    Returns:
        The `Trust`. Never raises.

    Invariants:
        - No pairs is untrusted, never an error: a new judge starts untrusted.
        - An undefined kappa (one-sided labels) never clears the floor.
        - A replay row `verdict` cannot read (a missing key) is a BLIND replay: untrusted.
    """
    agr = Agreement.of(pairs)
    good = [a for a, b in pairs if b == YES]
    ff = sum(a != YES for a in good)
    seeded: int | None = None
    seeded_why = ""
    if replay is not None:
        try:
            seeded, seeded_why = verdict(replay)
        except (KeyError, TypeError, ValueError) as exc:  # a malformed row leaves the replay unread
            seeded, seeded_why = BLIND, f"replay unreadable ({type(exc).__name__}: {exc})"

    def out(trusted: bool, why: str) -> Trust:
        return Trust(trusted, why, agr, false_fail=ff, human_good=len(good), seeded=seeded)

    if agr.n < min_labelled:
        return out(False, f"{agr.n} {reference}-labelled replies, under {min_labelled}")
    if replay is not None and seeded != CALIBRATED:
        return out(False, f"seeded-bad: {seeded_why}")
    if replay is None and require_seeded:
        return out(False, "seeded-bad direction not measured")
    k = agr.kappa if bound == "point" else agr.kappa_low
    shown = "undefined" if agr.kappa is None else f"{agr.kappa:.2f}"
    if agr.kappa_low is not None and agr.kappa_high is not None:
        shown += f" [{agr.kappa_low:.2f}, {agr.kappa_high:.2f}]"
    if k is None or k < min_kappa:
        return out(
            False, f"kappa {shown} under {min_kappa} ({bound}): failed {ff}/{len(good)} {reference}-good replies"
        )
    low = Floors(min_labelled, min_kappa, min_kappa_low).readings(agr)[2:]
    if low and not low[0].met:
        return out(
            False, f"kappa {shown} under {min_kappa_low} (low): failed {ff}/{len(good)} {reference}-good replies"
        )
    return out(True, f"kappa {shown} over {agr.n}" + ("; seeded-bad all caught" if replay is not None else ""))


#: `ReplayScore.verdict` values: every case settled and scored, or not a measurement.
MEASURED, COULD_NOT_RUN = "measured", "could_not_run"
#: `Evidence.state` values, in the order `evidence` checks them (the last one is the only trusted one).
UNREADABLE, NO_MEASUREMENT, STALE, CURRENT = "unreadable", "none", "stale", "current"
_VERDICTS = ("pass", "fail")


@dataclass(frozen=True)
class ReplayScore:
    """A gold set replayed through a judge, scored case by case against the gold's labels.

    Attributes:
        verdict: `MEASURED` only when every gold case reached `pass`/`fail` or abstained and at
            least two reached a verdict; else `COULD_NOT_RUN`.
        reason: Why the replay is not a measurement; empty when `MEASURED`.
        n_cases: Gold cases.
        rows: Gold cases the replay holds an entry for.
        missing: Gold cases with no entry.
        ran: Cases that reached `pass` or `fail`.
        abstained: Cases with no verdict that abstained: settled, scored by nobody.
        could_not_run: Cases with an entry that neither reached a verdict nor abstained.
        coverage: `ran / n_cases`; None with no gold.
        agreement: The judge against the gold over the `ran` cases; None unless `MEASURED`.
        gold_pass_recall: Of the ran cases the gold passes, the share the judge passed.
        gold_fail_catch: Of the ran cases the gold fails, the share the judge failed.

    Invariants:
        - Never a kappa on a subset: a missing or unanswered case makes the replay `COULD_NOT_RUN`.
        - An abstention is never scored wrong, and an unanswered case is never a fail.
    """

    verdict: str
    reason: str
    n_cases: int
    rows: int
    missing: int
    ran: int
    abstained: int
    could_not_run: int
    coverage: float | None
    agreement: Agreement | None = None
    gold_pass_recall: float | None = None
    gold_fail_catch: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """The score as the flat mapping a store keeps and `evidence` reads back.

        Returns:
            The counts and `coverage`; then `reason` when `COULD_NOT_RUN`, or the agreement
            (`kappa`, `kappa_low`, `kappa_high`, `agree`, `ac1`) and the two rates when `MEASURED`.

        Never raises.
        """
        out: dict[str, Any] = {
            "verdict": self.verdict,
            "n_cases": self.n_cases,
            "rows": self.rows,
            "missing": self.missing,
            "ran": self.ran,
            "abstained_cases": self.abstained,
            "could_not_run_cases": self.could_not_run,
            "coverage": self.coverage,
        }
        a = self.agreement
        if self.verdict != MEASURED or a is None:
            return {**out, "reason": self.reason}
        return {
            **out,
            "kappa": a.kappa,
            "kappa_low": a.kappa_low,
            "kappa_high": a.kappa_high,
            "agree": a.agree,
            "ac1": a.ac1,
            "gold_pass_recall": self.gold_pass_recall,
            "gold_fail_catch": self.gold_fail_catch,
        }


def _share(hits: int, of: int) -> float | None:
    return hits / of if of else None


def score_replay(
    verdicts: Mapping[str, str | None],
    gold: Mapping[str, str],
    *,
    abstained: AbstractSet[str] = frozenset(),
) -> ReplayScore:
    """Score one replay of a gold set: the judge's verdict per case against the gold's label.

    Args:
        verdicts: Case id to the judge's verdict. `pass` and `fail` are verdicts; None or any
            other value is a case that did not reach one. A gold case absent here is missing.
        gold: Case id to the gold label; `pass` is a pass, anything else a fail.
        abstained: Cases whose missing verdict is an abstention, not a failure to run. A case
            that reached a verdict counts as ran whatever this holds.

    Returns:
        The `ReplayScore`. Never raises: inputs that raise on read score `COULD_NOT_RUN` with
        every count zero and the exception's type in `reason`.

    Invariants:
        - Only cases in `gold` are read; an extra entry in `verdicts` is ignored.
        - A case with no verdict that is not in `abstained` is `could_not_run`, never a fail.
    """
    try:
        return _score(verdicts, gold, abstained)
    except Exception as exc:  # an input that raises on read is no measurement, never a crash
        return ReplayScore(COULD_NOT_RUN, f"replay unreadable ({type(exc).__name__})", 0, 0, 0, 0, 0, 0, None)


def _score(verdicts: Mapping[str, str | None], gold: Mapping[str, str], abstained: AbstractSet[str]) -> ReplayScore:
    present = {c: verdicts[c] for c in gold if c in verdicts}
    ran = {c: v for c, v in present.items() if v in _VERDICTS}
    held = sum(1 for c in present if c not in ran and c in abstained)
    n, missing = len(gold), len(gold) - len(present)
    unanswered = len(present) - len(ran) - held

    def scored(verdict: str, reason: str, agreement: Agreement | None = None, *rates: float | None) -> ReplayScore:
        return ReplayScore(
            verdict,
            reason,
            n,
            len(present),
            missing,
            len(ran),
            held,
            unanswered,
            _share(len(ran), n),
            agreement,
            *rates,
        )

    if missing:
        return scored(COULD_NOT_RUN, f"replay incomplete: {missing} of {n} case(s) have no verdict yet")
    if unanswered:
        return scored(COULD_NOT_RUN, f"{unanswered} of {n} case(s) could not run: no kappa on a subset")
    if len(ran) < 2:
        return scored(COULD_NOT_RUN, f"only {len(ran)} case(s) reached a verdict")

    def yn(label: str | None) -> str:
        return YES if label == "pass" else "no"

    gp = [c for c in ran if gold[c] == "pass"]
    gf = [c for c in ran if gold[c] != "pass"]
    return scored(
        MEASURED,
        "",
        Agreement.of([(yn(v), yn(gold[c])) for c, v in ran.items()]),
        _share(sum(ran[c] == "pass" for c in gp), len(gp)),
        _share(sum(ran[c] == "fail" for c in gf), len(gf)),
    )


@dataclass(frozen=True)
class Evidence:
    """A stored replay score, read as evidence about the judge configuration that is live now.

    Attributes:
        state: `CURRENT` (a measurement of this configuration), `STALE` (of another one),
            `NO_MEASUREMENT` (no score, or a score that is not a measurement) or `UNREADABLE`.
        why: One line saying which, and why.
        agreement: The measured agreement; set only when `state` is `CURRENT`.
    """

    state: str
    why: str
    agreement: Agreement | None = None


#: Each agreement field a stored measurement must carry, and the closed range it lives in.
_BOUNDS = {
    "agree": (0.0, 1.0),
    "kappa": (-1.0, 1.0),
    "ac1": (-1.0, 1.0),
    "kappa_low": (-1.0, 1.0),
    "kappa_high": (-1.0, 1.0),
}


def _known(identity: object) -> bool:
    if identity is None or (isinstance(identity, str) and not identity):
        return False
    if isinstance(identity, tuple | list):
        return all(_known(part) for part in identity)
    return True


def _in_range(v: object, lo: float, hi: float) -> bool:
    if v is None:
        return True
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi


def evidence(
    measured: ReplayScore | Mapping[str, Any] | None,
    *,
    measured_under: object,
    current: object,
    error: str | None = None,
) -> Evidence:
    """Read the newest stored replay score as evidence about the configuration live now.

    Another configuration's agreement is not evidence about this one, so anything but a
    well-formed measurement taken under `current` reads untrusted, each state saying why.

    Args:
        measured: The newest score: a `ReplayScore`, its `as_dict` mapping as stored, or None
            when there is none.
        measured_under: The configuration identity the score was taken under (any value `==`
            compares, such as a `(fingerprint, model)` tuple).
        current: The live configuration's identity. It is unknown when it is None, an empty
            string, or a tuple or list holding an unknown part: `(None, "m")` is unknown.
        error: Why the store could not be read, when it could not.

    Returns:
        The `Evidence`. Never raises: an identity or score that raises on comparison or read is
        `UNREADABLE`.

    Invariants:
        - Checked in order: `error`, an unknown `current`, no score, another configuration, a
          malformed score (`UNREADABLE`), a well-formed score that is not a measurement.
        - A measurement is malformed unless it carries `ran` (a non-negative int) and every
          agreement field: `agree` in [0, 1]; `kappa`, `ac1` and the interval in [-1, 1];
          `kappa_low` at most `kappa_high`. A field may be None (undefined), never absent.
        - Only `CURRENT` carries an agreement.
    """
    if error is not None:
        return Evidence(UNREADABLE, f"the replay score could not be read ({error})")
    try:
        return _evidence(measured, measured_under, current)
    except Exception as exc:  # an identity or mapping that raises is unreadable, never a crash
        return Evidence(UNREADABLE, f"the replay score could not be read ({type(exc).__name__})")


def _evidence(measured: ReplayScore | Mapping[str, Any] | None, measured_under: object, current: object) -> Evidence:
    if not _known(current):
        return Evidence(UNREADABLE, "the current configuration is unknown")
    if measured is None:
        return Evidence(NO_MEASUREMENT, "no replay score exists yet")
    if bool(measured_under != current):
        return Evidence(
            STALE,
            f"the newest replay score is of configuration {measured_under!r}, not the current {current!r}: "
            "another configuration's agreement is not evidence about this one",
        )
    m = measured.as_dict() if isinstance(measured, ReplayScore) else measured
    if not isinstance(m, Mapping) or not isinstance(m.get("verdict"), str):
        return Evidence(UNREADABLE, "the replay score is malformed: no verdict")
    if m["verdict"] != MEASURED:
        return Evidence(NO_MEASUREMENT, f"the replay score carries no measurement ({m['verdict']})")
    ran = m.get("ran")
    if isinstance(ran, bool) or not isinstance(ran, int) or ran < 0:
        return Evidence(UNREADABLE, f"the replay score is malformed: ran is {ran!r}")
    absent = [f for f in _BOUNDS if f not in m]
    if absent:
        return Evidence(UNREADABLE, f"the replay score is malformed: {', '.join(absent)} absent")
    bad = [f for f, (lo, hi) in _BOUNDS.items() if not _in_range(m[f], lo, hi)]
    if bad:
        return Evidence(UNREADABLE, f"the replay score is malformed: {', '.join(bad)} not a number in range")
    low, high = m["kappa_low"], m["kappa_high"]
    if low is not None and high is not None and low > high:
        return Evidence(UNREADABLE, "the replay score is malformed: kappa_low above kappa_high")
    a = Agreement(ran, m["agree"], m["kappa"], m["ac1"], low, high)
    return Evidence(CURRENT, "a replay score of the current configuration", a)


def trust_from_evidence(ev: Evidence, floors: Floors | None = None) -> Trust:
    """Return whether a judge is trusted on its replay evidence alone.

    Args:
        ev: The `evidence` read of the newest replay score.
        floors: The agreement the judge must show; `Floors()` when None.

    Returns:
        The `Trust`: untrusted (fail closed) unless `ev` is `CURRENT` and its agreement clears
        every floor, `why` naming the state or each unmet floor. Never raises.

    Invariants:
        - Trust is never carried over from another configuration's score.
    """
    rule = floors or Floors()
    if ev.state != CURRENT or ev.agreement is None:
        return Trust(False, f"{ev.state}, read untrusted (fail closed): {ev.why}", Agreement.of([]))
    a = ev.agreement
    unmet = [r.name for r in rule.readings(a) if not r.met]
    if unmet:
        return Trust(False, f"replay agreement under the floors ({', '.join(unmet)} unmet)", a)
    return Trust(True, f"replay agreement clears the floors over {a.n} case(s)", a)


@dataclass(frozen=True)
class Pool:
    """Pairs from several named references, pooled, each reference's share kept.

    Attributes:
        pairs: Every pair, in the order the references were given.
        sources: `(reference, pairs it gave)` for each reference that gave at least one.
    """

    pairs: tuple[tuple[str, str], ...] = ()
    sources: tuple[tuple[str, int], ...] = ()

    @property
    def said(self) -> str:
        """Return the breakdown as one phrase, `"human 20, grader 34"`; empty when nothing was pooled."""
        return ", ".join(f"{name} {n}" for name, n in self.sources)


def pool(sources: Iterable[tuple[str, Pairs]]) -> Pool:
    """Pool `(judge, reference)` pairs from several references, keeping who gave how many.

    A kappa over a pool is read against every reference in it. The breakdown travels with the
    pairs so a line that reports the kappa can say which references it was measured against.

    Args:
        sources: `(reference name, pairs)` in the order to pool them. A name given twice is one
            reference.

    Returns:
        The `Pool`. Never raises.

    Invariants:
        - A reference with no pairs is absent from `sources`.
        - `sum(n for _, n in sources) == len(pairs)`.
    """
    held = [(name, tuple(ps)) for name, ps in sources]
    counts: dict[str, int] = {}
    for name, ps in held:
        if ps:
            counts[name] = counts.get(name, 0) + len(ps)
    return Pool(tuple(p for _, ps in held for p in ps), tuple(counts.items()))


#: `state` values: may act; more pairs can settle it; its own interval excludes the floor; nothing
#: current measured it.
State = Literal["trusted", "pending", "rejected", "unknown"]


def state(trusted: bool, agreement: Agreement, floors: Floors | None = None, *, measured: str | None = None) -> State:
    """Return where a judge stands, as one of four states.

    Untrusted is three different things to the person who must act on it. `pending` wants more
    labels. `rejected` does not: the sample is large enough and its interval ends under the floor
    (`Floors.standing` `ruled_out`). `unknown` wants a measurement: the judge is decided by a
    stored replay (`evidence`) and none of the current configuration exists.

    Args:
        trusted: The verdict already reached (`Trust.trusted`).
        agreement: The agreement that verdict was read from.
        floors: The floors it was held to; `Floors()` when None.
        measured: The `Evidence.state` of the replay that decides, when a replay decides; None
            when pairs decide.

    Returns:
        The `State`. Never raises.

    Invariants:
        - `trusted` exactly when `trusted` is True.
        - `unknown` outranks `rejected` and `pending`: with no current measurement there is no
          agreement to read a standing from.
    """
    if trusted:
        return "trusted"
    if measured is not None and measured != CURRENT:
        return "unknown"
    return "rejected" if (floors or Floors()).standing(agreement) == "ruled_out" else "pending"


__all__ = [
    "BLIND",
    "CALIBRATED",
    "COULD_NOT_RUN",
    "CURRENT",
    "FIGURE",
    "FINDING",
    "MEASURED",
    "MIN_KAPPA",
    "MIN_LABELLED",
    "NO_MEASUREMENT",
    "PLACEHOLDER",
    "STALE",
    "UNREADABLE",
    "YES",
    "Evidence",
    "Floors",
    "Pairs",
    "Pool",
    "Reading",
    "ReplayScore",
    "Standing",
    "State",
    "Trust",
    "cohen_kappa",
    "evidence",
    "gwet_ac1",
    "pool",
    "score_replay",
    "seed_figure",
    "seed_placeholder",
    "state",
    "tally",
    "trust",
    "trust_from_evidence",
    "verdict",
]
