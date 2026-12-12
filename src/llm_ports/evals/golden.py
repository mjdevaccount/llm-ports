"""Golden-set evaluation of a prompt pack: fire each item through the call path, grade on one board.

A golden item is a mapping with an `id` and the pack's template context under `slots` (omitted
for a pack with no slots). An item that also carries `user` fires as a system and user pair: the
rendered pack is the system prompt and `user` is the prompt, the shape of a producer whose fixed
instructions ride as the system so a prefix cache holds them. Every other key of the item (a
stratum, the keys a reply may cite) rides onto the graded row, where a grader can read it. An
item's `images`, a sequence of `(bytes, media type)` pairs, ride beside the prompt
(`generate(images=...)`) and onto the row as their count; a board with any image item drops
`call.graders.TEXT_ONLY_GRADERS`, as the live call does. The flow:

    fire:   rendered = pack.render_source(source, **item.get("slots", {}))
            result   = generate(role, prompt=rendered, output=output(item), generator=generator)
                       or, with `user`: generate(role, prompt=user, system=rendered, ...)
    grade:  the role's call graders (`call.graders.board_graders`) plus any extra row graders,
            through one `Evaluator`, over `{**item, prompt, value, outcome, reason, retries}` rows

`fire_pack(resolved, ...)` is the whole run for a resolved pack (`prompts.resolve`, or
`resolve_pack` here, which falls back to the built-in call graders): it reads the golden set the
manifest names (a JSON list of items, a JSON object with an `items` list, or JSON lines), fires it
through the pack's own source and output type, grades it on the pack's graders, and stamps the run
and every row with the pack's `identity`. A run that cannot start (no golden set or no graders, a
missing, unreadable or empty file, an item with no `id` or whose slots do not render) is
`could_not_run` with the reason, never a pass over zero items. So is a run where the model never
answered an item (`unanswered`: the gate refused, or the server gave no reply): its pass rate
would measure the model server, not the prompt. Rationale: ADR-0086.

`holdout(items, seed=...)` is the seeded per-stratum split a prompt tuner never trains on, so a
candidate is graded out of sample.

`source` is the template text under evaluation, so a candidate revision is graded before it is
installed. `output(item)` is the `output=` type the producer itself compiles: a grammar that
differs from the live one grades a different model. `generator_for()` returns a fresh `Generator`
per item and the list its raw attempts land in (`adapters.pydantic_ai.replay.recording` builds
one), so a recording keeps every attempt and not only the last.

Invariants:
    - `fire` and `fire_pack` never raise for a model or wire failure: the item's outcome names it.
    - A row whose model never answered fails every call grader with its reason; the board names the
      outage instead of grading an absence. `fire_pack` does not grade such a run at all.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from llm_ports.call import batch
from llm_ports.call import generate as call_generate
from llm_ports.call.graders import GRADERS, TEXT_ONLY_GRADERS, CallGrader, board_graders
from llm_ports.call.roles import Role
from llm_ports.evals._gauntlet import GauntletEvaluator
from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import Evaluator, Generated, Generator, Grader
from llm_ports.prompts import AnyGrader, GraderRegistry, Pack, Registry, ResolvedPack, resolve

#: `(item) -> the output= type` the producer generates under.
OutputFor = Callable[[Mapping[str, Any]], Any]
#: `() -> (a fresh Generator, the list its attempts land in)`.
GeneratorFor = Callable[[], tuple[Generator, list[Any]]]
#: The call path: `call.generate`, or a consumer's facade with the same keyword arguments.
Generate = Callable[..., Awaitable[Generated[Any]]]
#: Items fired concurrently by default.
PARALLEL = 2
_REASON_CAP = 200


async def fire_one(
    item: Mapping[str, Any],
    *,
    role: Role,
    pack: Pack,
    source: str,
    output: OutputFor,
    generator_for: GeneratorFor,
    gate: asyncio.Semaphore,
    generate: Generate = call_generate,
    on_event: EventHook | None = None,
) -> dict[str, Any]:
    """Fire one golden item and return its result.

    Returns:
        `{id, verdict, outcome, reason, retries, prompt, system, value, attempts, scores}`:
        `verdict` is `ok`, `gated` or `error`; `prompt` and `system` are what the model was sent
        (`system` empty unless the item carries `user`); `scores` holds each call grader's score
        as a dict.
    """
    rendered = pack.render_source(source, **(item.get("slots") or {}))
    user = item.get("user")
    prompt, system = (rendered, "") if user is None else (str(user), rendered)
    gen, attempts = generator_for()
    kw: dict[str, Any] = {"system": system} if system else {}  # a facade with no `system` keyword still fits
    if images := tuple(item.get("images") or ()):
        kw["images"] = images
    async with gate:
        res = await generate(role, prompt=prompt, output=output(item), generator=gen, **kw)
    verdict = res.outcome if res.outcome in ("ok", "gated") else "error"
    guarded_events(on_event, "llm_ports.evals.golden")(
        logging.INFO,
        "golden_item",
        {"pack": pack.id, "identity": pack.identity, "id": item["id"], "outcome": res.outcome, "retries": res.retries},
    )
    return {
        "id": item["id"],
        "verdict": verdict,
        "attempts": attempts,
        "value": res.value,
        "prompt": prompt,
        "system": system,
        "reason": res.reason,
        "outcome": res.outcome,
        "retries": res.retries,
        "scores": [vars(s) for s in res.stamp.get("scores", ())],
    }


async def fire(
    items: Sequence[Mapping[str, Any]],
    *,
    role: Role,
    pack: Pack,
    source: str,
    output: OutputFor,
    generator_for: GeneratorFor,
    generate: Generate = call_generate,
    parallel: int = PARALLEL,
    on_event: EventHook | None = None,
) -> dict[str, dict[str, Any]]:
    """Fire the items, at most `parallel` at a time; return a result (`fire_one`) for every item id.

    The run goes through `call.batch.run`: the first result the model never answered
    (`UNANSWERED`) stops it, so a model server that is down costs the calls already sent and not
    one per item. An item the run never sent still has a result (`NOT_SENT`): `verdict` is `error`,
    `outcome` is `not_run`, and `reason` names what stopped the run.
    """
    gate = asyncio.Semaphore(parallel)

    async def one(it: Mapping[str, Any]) -> dict[str, Any]:
        return await fire_one(
            it,
            role=role,
            pack=pack,
            source=source,
            output=output,
            generator_for=generator_for,
            gate=gate,
            generate=generate,
            on_event=on_event,
        )

    got = await batch.run(one, items, concurrency=parallel, judge=_fate, tokens=lambda _o: (None, None))
    outs = {ran.result["id"]: ran.result for ran in (*got.done, *got.failed)}
    outs |= {d.result["id"]: d.result for d in got.deferred if d.result is not None}
    why = next((f"{o['outcome']}: {o['reason']}" for o in outs.values() if _fate(o) == "outage"), got.stopped)
    for d in got.deferred:
        if d.result is None:
            outs[d.item["id"]] = _not_sent(d.item, f"{NOT_SENT}: {why}")
    return {it["id"]: outs[it["id"]] for it in items}


#: The start of `reason` on the result of an item the run stopped before sending.
NOT_SENT = "not sent, the run stopped"


def _fate(out: Mapping[str, Any]) -> batch.Fate:
    """Return `outage` for a result the model never answered; else `done`, since a bad reply is graded."""
    return "outage" if out.get("outcome") in UNANSWERED else "done"


def _not_sent(item: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """Return the `fire_one` result of an item that was never fired."""
    return {
        "id": item["id"],
        "verdict": "error",
        "attempts": [],
        "value": None,
        "prompt": None,
        "system": "",
        "reason": reason,
        "outcome": "not_run",
        "retries": 0,
        "scores": [],
    }


def rows_of(items: Sequence[Mapping[str, Any]], outs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the graded row per item: the item's own keys except `slots`, under the reply.

    An item with no result is `outcome="not_run"` with no value. An item's `images` become their
    count: the row is a report, and image bytes are not.
    """
    rows = []
    for it in items:
        o = outs.get(it["id"]) or {}
        rows.append(
            {
                **{k: v for k, v in it.items() if k != "slots"},
                **({"images": len(it["images"])} if it.get("images") else {}),
                "prompt": o.get("prompt"),
                "system": o.get("system") or "",
                "value": o.get("value"),
                "outcome": o.get("outcome", "not_run"),
                "reason": o.get("reason"),
                "retries": o.get("retries"),
            }
        )
    return rows


def monitors(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the board's rates: rows `answered`, and their `mean_retries` (None when none answered)."""
    answered = [r for r in rows if r.get("value") is not None]
    retries = [r["retries"] for r in answered if isinstance(r.get("retries"), int)]
    return {"answered": len(answered), "mean_retries": round(sum(retries) / len(retries), 3) if retries else None}


def grade(
    items: Sequence[Mapping[str, Any]],
    outs: Mapping[str, Mapping[str, Any]],
    role: Role,
    evaluator: Evaluator,
    *,
    extra: Mapping[str, Grader] | None = None,
    table: Mapping[str, CallGrader] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Grade fired items on one board: the role's call graders plus `extra` row graders.

    Args:
        items: The golden items.
        outs: `fire`'s results by item id.
        role: The judged role; its graders name the call graders, its pack (else its name) the
            board's surface.
        evaluator: The board's `Evaluator`.
        extra: Row graders beyond the call graders, by name.
        table: The call-grader table; None means `call.graders.GRADERS`.

    Returns:
        The board and the graded rows.
    """
    board = board_graders(role, table)
    if any(it.get("images") for it in items):  # what the live call drops for an image beside the prompt
        board = {n: g for n, g in board.items() if n not in TEXT_ONLY_GRADERS}
    graders = {**board, **(extra or {})}
    rows = rows_of(items, outs)
    return evaluator.run(role.pack or role.name, rows, graders, monitors=monitors), rows


def citations_resolve(cited: str, known: str) -> Grader:
    """Return a row grader: every key the reply lists under `cited` is one the row lists under `known`.

    It reads the raw reply, before any production step drops unknown citations, so a reply that
    cites what its evidence never carried fails here.
    """

    def grader(row: dict[str, Any]) -> tuple[bool, str]:
        value = row.get("value")
        if not isinstance(value, Mapping):
            return False, "no reply to read citations from"
        keys = value.get(cited) or []
        if not isinstance(keys, list):
            return False, f"{cited} is {type(keys).__name__}, not a list"
        have = {str(k) for k in row.get(known) or []}
        unknown = [k for k in keys if str(k) not in have]
        return (False, f"cited keys resolve to nothing: {unknown[:3]}") if unknown else (True, "")

    return grader


class _Chained:
    """A grader registry over the caller's, falling back to the built-in call graders."""

    def __init__(self, first: GraderRegistry | Registry | None) -> None:
        self._first = first

    def get(self, name: str) -> AnyGrader:
        first = self._first
        try:
            fn = None if first is None else first[name] if isinstance(first, Mapping) else first.get(name)
        except KeyError:
            fn = None
        return fn if fn is not None else GRADERS[name]


def resolve_pack(
    pack: Pack, *, registry: GraderRegistry | Registry | None = None, import_roots: Sequence[str] = ()
) -> ResolvedPack:
    """Return `prompts.resolve(pack, ...)` with `call.graders.GRADERS` behind `registry`.

    A grader name the caller's registry lacks resolves to the built-in grader of that name.

    Raises:
        PromptPackInvalid: A manifest pointer does not resolve; the message names the field.
    """
    return resolve(pack, registry=_Chained(registry), import_roots=import_roots)


#: Outcomes of a call the model never answered: the gate refused it, or the model server could not
#: be reached or gave no reply. Every other outcome is the model's answer to this prompt, good or bad.
UNANSWERED = frozenset({"gated", "unavailable"})


def unanswered(outs: Mapping[str, Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return the fired results (`fire_one`) the model never answered, in `outs` order.

    A pass rate over such a run measures the model server, not the prompt. `request_fault`,
    `truncated`, `invalid` and `refused` are not in it: each is what this prompt got back.
    """
    return [o for o in outs.values() if o.get("outcome") in UNANSWERED]


@dataclass(frozen=True)
class GoldenRun:
    """One golden run of a resolved pack.

    Attributes:
        status: `ran`, or `could_not_run` when nothing was fired or the model never answered an
            item (`unanswered`).
        reason: Why the run could not run; empty when it ran.
        stamp: The pack's stamp (`pack`, `version`, `sha`, `identity`), the role's `tier` and
            `model`, `table_fingerprint` (None when the caller passed none) and
            `output_schema_sha` (None for a prose pack; `identity` covers the manifest's pointer,
            not the model it names). Two runs are comparable only when `identity` and
            `output_schema_sha` match.
        rows: The graded rows (`rows_of`), each carrying `identity`.
        outs: `fire`'s results by item id; kept on a run the model never answered, as the evidence.
        board: The evaluator's board; None when the run could not run.
    """

    status: Literal["ran", "could_not_run"]
    reason: str
    stamp: Mapping[str, str | None]
    rows: list[dict[str, Any]] = field(default_factory=list)
    outs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    board: Mapping[str, Any] | None = None


def read_golden(path: Path) -> list[dict[str, Any]]:
    """Read a golden set: a JSON list of items, a JSON object with an `items` list, or JSON lines (`.jsonl`).

    Returns:
        The items, in file order.

    Raises:
        ValueError: The file is not one of those shapes, or an item is not a mapping with an `id`.
        OSError: The file cannot be read.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        doc: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        doc = json.loads(text)
    items = doc.get("items") if isinstance(doc, dict) else doc
    if not isinstance(items, list):
        raise ValueError("not a list of items, nor an object with an `items` list")
    for i, it in enumerate(items):
        if not isinstance(it, dict) or "id" not in it:
            raise ValueError(f"item {i} is not a mapping with an `id`")
    return items


async def fire_pack(
    resolved: ResolvedPack,
    *,
    role: Role,
    generator_for: GeneratorFor,
    generate: Generate = call_generate,
    parallel: int = PARALLEL,
    on_event: EventHook | None = None,
    evaluator: Evaluator | None = None,
    table_fingerprint: str | None = None,
) -> GoldenRun:
    """Fire a resolved pack's golden set through its own source and output type, and grade it.

    Args:
        resolved: The pack with its manifest resolved (`prompts.resolve` or `resolve_pack`).
        role: The role the items fire under; its tier and model are stamped on the run.
        generator_for: A fresh generator per item and the list its attempts land in.
        generate: The call path.
        parallel: Items fired concurrently.
        on_event: The event sink; defaults to the stdlib logger `llm_ports.evals.golden`. Emits one
            `golden_item` per item and one `golden_run` per run (a WARNING when it could not run).
        evaluator: The board's evaluator; defaults to `GauntletEvaluator()`.
        table_fingerprint: The tier table's fingerprint, stamped on the run; None when unknown.

    Returns:
        The run. No golden set or no graders declared, a missing, unreadable or empty golden file,
        an item whose slots do not render the pack's template, or one item the model never
        answered (`unanswered`) is `could_not_run` with the reason, never a pass over zero items
        or zero graders and never a fail the model server earned. The board grades the pack's own
        graders.

    Invariants:
        - Never raises for a model, wire or golden-file failure.
    """
    pack = resolved.pack
    emit = guarded_events(on_event, __name__)
    stamp: dict[str, str | None] = {
        **pack.stamp(),
        "tier": role.tier,
        "model": role.resolved_model,
        "table_fingerprint": table_fingerprint,
        "output_schema_sha": resolved.output_schema_sha,
    }

    def could_not_run(reason: str, outs: Mapping[str, Mapping[str, Any]] | None = None) -> GoldenRun:
        emit(logging.WARNING, "golden_run", {**stamp, "status": "could_not_run", "reason": reason})
        return GoldenRun("could_not_run", reason, stamp, outs=outs or {})

    if resolved.golden is None:
        return could_not_run("the pack declares no golden set")
    if not resolved.graders:
        return could_not_run("the pack declares no graders: a run would grade nothing")
    if not resolved.golden.is_file():
        return could_not_run(f"golden file missing: {pack.manifest.golden!r} resolved to {resolved.golden}")
    try:
        items = read_golden(resolved.golden)
    except (OSError, ValueError) as exc:  # a JSON or UTF-8 decode error is a ValueError
        return could_not_run(f"golden file unreadable: {type(exc).__name__}: {exc}"[:_REASON_CAP])
    if not items:
        return could_not_run("golden set is empty")
    for it in items:
        try:
            pack.render_source(pack.source, **(it.get("slots") or {}))
        except Exception as exc:  # any render failure is this item's defect, named before anything fires
            why = f"golden item {it['id']!r} does not render: {type(exc).__name__}: {exc}"
            return could_not_run(why[:_REASON_CAP])
    output: Any = resolved.output if resolved.output is not None else str
    outs = await fire(
        items,
        role=role,
        pack=pack,
        source=pack.source,
        output=lambda _item: output,
        generator_for=generator_for,
        generate=generate,
        parallel=parallel,
        on_event=on_event,
    )
    if dead := unanswered(outs):
        first = f"{dead[0].get('outcome')}: {dead[0].get('reason')}"
        unsent = sum(o.get("outcome") == "not_run" for o in outs.values())
        why = f"the model never answered {len(dead)}/{len(outs)} item(s) ({first})"
        why += f"; {unsent} not sent" if unsent else ""
        return could_not_run(why[:_REASON_CAP], outs)
    board_role = replace(role, graders=tuple(resolved.graders))
    board, rows = grade(items, outs, board_role, evaluator or GauntletEvaluator(), table=resolved.graders)
    rows = [{**r, "identity": pack.identity} for r in rows]
    emit(logging.INFO, "golden_run", {**stamp, "status": "ran", "n": len(rows), "rows_failed": board["rows_failed"]})
    return GoldenRun("ran", "", stamp, rows, outs, board)


#: The share of each stratum `holdout` keeps out of tuning.
HOLDOUT_SHARE = 0.2


def holdout(
    items: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    share: float = HOLDOUT_SHARE,
    stratum: str = "stratum",
    default_stratum: str = "other",
) -> list[Mapping[str, Any]]:
    """Return the seeded per-stratum share of a golden set that a prompt tuner never trains on.

    Items are grouped by `item[stratum]` (`default_stratum` when absent), each group is ordered by
    `id`, and `max(1, round(len(group) * share))` items are drawn from it with one
    `random.Random(seed)` walked over the groups in sorted order. Grade a candidate on this split
    and tune on the rest, so a score on it is out of sample.

    Args:
        items: The golden items; each carries an `id`.
        seed: The split's seed. Hold it fixed: the same seed and ids give the same split in every
            run and process, whatever order the items arrive in.
        share: The fraction of each stratum held out; every stratum keeps at least one item.
        stratum: The item key that names its stratum.
        default_stratum: The stratum of an item without that key.

    Returns:
        The held-out items, ordered by `id`.

    Raises:
        KeyError: An item has no `id`.
    """
    rng = random.Random(seed)  # a reproducible split, not a secret
    by: dict[str, list[Mapping[str, Any]]] = {}
    for it in sorted(items, key=lambda i: str(i["id"])):
        by.setdefault(str(it.get(stratum, default_stratum)), []).append(it)
    out: list[Mapping[str, Any]] = []
    for name in sorted(by):
        group = by[name]
        out.extend(rng.sample(group, max(1, round(len(group) * share))))
    return sorted(out, key=lambda i: str(i["id"]))


__all__ = [
    "HOLDOUT_SHARE",
    "NOT_SENT",
    "PARALLEL",
    "UNANSWERED",
    "Generate",
    "GeneratorFor",
    "GoldenRun",
    "OutputFor",
    "citations_resolve",
    "fire",
    "fire_one",
    "fire_pack",
    "grade",
    "holdout",
    "monitors",
    "read_golden",
    "resolve_pack",
    "rows_of",
    "unanswered",
]
