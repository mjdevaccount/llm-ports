"""Deterministic graders over one generation: the prompt in, the value out.

Pure. A `CallGrader` is `(prompt, value, role) -> CallScore`: a numeric value (what a trace score
and a dashboard can sum), a pass or fail against the grader's own bar, and a reason that names the
violated property on failure. `call.generate` runs the graders a `Role.graders` names on every
`ok` reply and writes each as a score on the call's trace observation. A golden eval runs the same
functions over a pack's golden set (`board_graders`), so the live score and the offline verdict
agree on what "complete" or "echoed" means.

Built-in graders, for structured outputs (a dict or pydantic value under a grammar):

- `schema_complete`: the share of fields that carry a value. A strict grammar admits `""` for
  every required key, so a parsed reply is not necessarily an answered one. An empty list is an
  answer; only None and blank text count as unanswered. On a pydantic value, None on a field whose
  annotation admits None (`float | None`, `Optional[X]`) is an answer too, while None on a required
  field fails. A dict value has no annotations to read, so every None in it is unanswered, unless
  the caller declares the answer paths: `schema_complete(..., model=Out)` reads them off a model,
  `nullable={"items[].stop"}` names them, and `partial(schema_complete, nullable=...)` binds them
  into a table entry, and `schema_complete_by_pack` reads them per call off the role's prompt
  pack (the manifest's `nullable`). `nullish=True` also counts an abstention spelled as text (`NULLISH`: "N/A",
  "none", "tbd", ...) as unanswered: a grammar admits the string where the schema meant null.
- `numbers_from_inputs`: figures in the reply's prose that no part of the prompt rendered, digit
  runs by value and spelled numbers alike (`numbers.loose`): the number law, per call. A figure
  that shows one prompt value again, coarser (rounded, in millions, as a percentage), is that
  value (`numbers.rerenders`).
- `echo`: the share of the reply's sentences copied verbatim from the prompt. A URL is a
  citation, not prose: the reply's URLs are blanked before its sentences are split.
- `cites_url`: the distinct http(s) URLs the reply carries, in any string field. A web-fetching
  tier's reply that cites nothing cannot be checked against its pages. Web calls only.
- `no_refusal`: the stock phrases of an ungrounded refusal ("I don't have real-time access", "as of
  my training data", "please consult ..."). An honest "the sources do not cover X" is not matched.

A consumer adds its own graders by passing a table (`{**GRADERS, "mine": fn}`) to `score_all`,
`board_graders` or `call.Hooks(graders=...)`, or a registry to `prompts.resolve`. `GRADERS` is a
read-only mapping: assigning into it raises `TypeError`, so one consumer's grader cannot leak into
another's table.

Invariants:
    - `score_one` and `score_all` never raise. A grader's exception becomes a failed score of value
      `CRASHED` (-1, below every honest value, all of which are >= 0) whose reason names the
      exception, so a crashed grader never reads as a pass.

Rationale: ADR-0003.
"""

from __future__ import annotations

import re
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel

from llm_ports.call.roles import Role
from llm_ports.grounding.numbers import digits, loose
from llm_ports.ports.outcomes import REASON_MAX

ECHO_MAX_SHARE = 0.5  # `echo` fails at or above this share of copied sentences
ECHO_MIN_CHARS = 40  # a sentence shorter than this is a label ("unclear", a key), not prose
CRASHED = -1.0  # the value of a grader that raised; every honest value is >= 0
_QUOTE_MAX = 60  # the copied sentence `echo` quotes in its reason
_SENTENCE = re.compile(r"[.!?\n]+")
_WS = re.compile(r"\s+")
_INDEX = re.compile(r"\[\d+\]")  # `items[3].price` -> `items[].price`: the field, not the row
_URL = re.compile(r"https?://[^\s)\]>\"'`]+")
#: Whole-claim refusal phrases; kept narrow so a stray word in honest prose never matches.
#: "cannot confirm" is left out on purpose: a grounded reply says it about one disputed figure.
#: So is "no data was available": that is how an honest reply names a gap in its sources.
_REFUSAL = re.compile(
    r"\b(?:i (?:do not|don'?t|cannot|can'?t) (?:have )?(?:access|browse|real-?time)"
    r"|i (?:do not|don'?t) have (?:enough|current|up-to-date)"
    r"|i (?:cannot|can'?t|am not able to) (?:determine|find|provide)"
    r"|unable to (?:provide|retrieve|access|browse|find|determine)"
    r"|as of my (?:last )?(?:training|knowledge|update)"
    r"|my (?:training|knowledge) (?:data|cutoff)"
    r"|(?:the )?search (?:did not|didn'?t) return"
    r"|no (?:relevant |specific |useful )?results? (?:were |was )?(?:found|returned)"
    r"|please (?:check|consult|refer to)"
    r"|recommend (?:checking|consulting|visiting))\b",
    re.I,
)
#: A reply that cites a URL and carries at least this many distinct figures is an answer,
#: however much it hedges, so its refusal phrases are not counted (`ungrounded_refusals`).
GROUNDED_MIN_FIGURES = 3


@dataclass(frozen=True)
class CallScore:
    """One grader's verdict on one reply.

    Attributes:
        name: The grader's name.
        value: The numeric score; `CRASHED` when the grader raised.
        passed: Whether the value meets the grader's own bar.
        reason: Empty on a pass; names the violated property on a failure.
    """

    name: str
    value: float
    passed: bool
    reason: str = ""


CallGrader = Callable[[str, Any, Role], CallScore]


def leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yield `(path, scalar)` for every leaf of a dict, pydantic or list value, in order.

    Pure. An empty list is itself a leaf.
    """
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        value = dump()
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        if not value:
            yield path, value  # an empty list is a leaf: the field answered nothing
        for i, v in enumerate(value):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, value


def prose(value: Any) -> list[str]:
    """Return every string leaf of the reply: what the number law and the echo check read."""
    return [v for _p, v in leaves(value) if isinstance(v, str)]


#: The spellings a model writes for "no value" inside a string field, compared stripped and
#: case-folded. A grammar enforces the type, not the meaning: a field typed `string | null` accepts
#: the four characters "none", which then reads as an answer to every `is None` check downstream.
NULLISH: frozenset[str] = frozenset(
    {
        "",
        "-",
        "--",
        "n/a",
        "na",
        "nil",
        "none",
        "not applicable",
        "not disclosed",
        "not specified",
        "not stated",
        "null",
        "tbd",
        "unknown",
        "unstated",
    }
)


def is_nullish(v: Any) -> bool:
    """Return whether `v` is None or a string that spells no value (`NULLISH`)."""
    return v is None or (isinstance(v, str) and v.strip().casefold() in NULLISH)


def nullish_to_none(v: Any) -> Any:
    """Return None for a nullish string (`NULLISH`); return every other value unchanged.

    Pure. For a `mode="before"` field validator on an optional field, so the abstention validates
    as None instead of failing a number parse or reading as an answer. Anything else passes
    through: a malformed value still fails validation, where it is seen.
    """
    return None if isinstance(v, str) and v.strip().casefold() in NULLISH else v


def _empty(v: Any, nullish: bool = False) -> bool:
    return is_nullish(v) if nullish else v is None or (isinstance(v, str) and not v.strip())


def _admits_none(ann: Any) -> bool:
    """Return whether the annotation accepts None (`X | None`, `Optional[X]`, `Annotated[X | None, ...]`)."""
    if ann is None or ann is type(None):
        return True
    origin = get_origin(ann)
    if origin is Annotated:
        return _admits_none(get_args(ann)[0])
    return origin in (Union, types.UnionType) and any(_admits_none(a) for a in get_args(ann))


def _models_in(ann: Any, suffix: str = "") -> Iterator[tuple[str, type[BaseModel]]]:
    """Yield `(path suffix, model)` for every `BaseModel` an annotation reaches.

    The suffix is `""` for the model itself or through a union, plus `[]` per list, tuple or set
    layer: the spelling `leaves` emits, without indexes.
    """
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        yield suffix, ann
        return
    origin, args = get_origin(ann), get_args(ann)
    if origin is Annotated or origin in (Union, types.UnionType):
        for a in args[:1] if origin is Annotated else args:
            yield from _models_in(a, suffix)
    elif isinstance(origin, type) and issubclass(origin, (list, tuple, set, frozenset)):
        for a in args:
            if a is not Ellipsis:
                yield from _models_in(a, suffix + "[]")


def nullable_paths(model: type[BaseModel], prefix: str = "", _seen: frozenset[type] = frozenset()) -> frozenset[str]:
    """Return the index-free leaf paths of every field whose annotation admits None.

    Pure. Paths (`items[].price`) run through nested models and lists of models. They are read off
    the class, so they never depend on which rows a reply carried. A self-referential model stops at
    its own repeat.
    """
    out: set[str] = set()
    seen = _seen | {model}
    for name, field in model.model_fields.items():
        path = f"{prefix}.{name}" if prefix else name
        if _admits_none(field.annotation):
            out.add(path)
        for suffix, sub in _models_in(field.annotation):
            if sub not in seen:
                out |= nullable_paths(sub, path + suffix, seen)
    return frozenset(out)


def declared_nulls(listed: Iterable[str], model: type[BaseModel] | None) -> frozenset[str]:
    """Return the paths where None is an answer: listed by the prompt and typed nullable by `model`.

    A prompt pack lists the paths its prompt asks for null on (`PackManifest.nullable`); the output
    model says which fields admit None at all. A path counts only when both agree, so a path left
    on the list after the model stopped typing it nullable is not exempted.

    Args:
        listed: The index-free paths the prompt makes nullable.
        model: The declared output model, or None when the reply has no model.

    Returns:
        The listed paths `nullable_paths(model)` also holds; empty with no model or nothing listed.
    """
    allowed = frozenset(listed)
    return allowed & nullable_paths(model) if allowed and model is not None else frozenset()


def schema_complete(
    _prompt: str,
    value: Any,
    _role: Role,
    *,
    model: type[BaseModel] | None = None,
    nullable: Iterable[str] | None = None,
    nullish: bool = False,
) -> CallScore:
    """Score the share of the reply's fields that carry a value.

    Passes only when no field is unanswered. None and blank text are unanswered; an empty list is an
    answer, and so is None on a path declared nullable.

    Args:
        _prompt: The rendered prompt (unused).
        value: The reply: a dict, a list or a pydantic value.
        _role: The call's role (unused).
        model: The declared output model; its `nullable_paths` are the answer paths for any value,
            a dict reply included.
        nullable: Answer paths named directly, index-free (`items[].stop`). Taken with `model`, the
            two sets are joined.
        nullish: Also count a nullish string (`NULLISH`) as unanswered. A schema whose own choices
            include such a word (an enum value "none") declares that path in `nullable`.

    Returns:
        A `CallScore`; never raises on a value `leaves` can walk.

    Invariants:
        - With neither `model` nor `nullable`, a pydantic value's own annotations decide and a dict's
          every None is unanswered: the grader the built-in table carries.
        - A declared path exempts None, blank text and (with `nullish`) a nullish string only; any
          other value scores the same.
        - `nullish=False`, the default and the built-in table's entry, scores exactly as before.
    """
    fields = list(leaves(value))
    if not fields:
        return CallScore("schema_complete", 0.0, False, "the reply carries no fields")
    if model is None and nullable is None:
        exempt = nullable_paths(type(value)) if isinstance(value, BaseModel) else frozenset()
    else:
        exempt = (nullable_paths(model) if model is not None else frozenset()) | frozenset(nullable or ())
    empty = [p for p, v in fields if _empty(v, nullish) and _INDEX.sub("[]", p) not in exempt]
    share = round(1 - len(empty) / len(fields), 4)
    return CallScore("schema_complete", share, not empty, f"empty: {empty[:4]}" if empty else "")


def schema_complete_by_pack(nullable_of: Callable[[str], Iterable[str]]) -> CallGrader:
    """Return `schema_complete` whose answer paths are read per call off the role's prompt pack.

    A dict reply has no annotations to read, so a field the prompt makes nullable by meaning ("else
    null") fails every honest null under the built-in entry. The pack states those paths
    (`prompts.PackManifest.nullable`); this grader looks them up by `role.pack` on each call.

    Args:
        nullable_of: Pack id to the index-free paths where a None is an answer, e.g.
            `lambda pid: load(pid, root).manifest.nullable`. Called only for a dict reply on a role
            that names a pack.

    Returns:
        A `CallGrader` for a table entry: `{**GRADERS, "schema_complete": schema_complete_by_pack(f)}`.

    Invariants:
        - A role with no pack, a non-dict reply, or a pack that declares no path scores exactly as
          the built-in entry (a pydantic value still reads its own annotations).
        - A lookup that raises becomes a `CRASHED` score through `score_one`, never a quiet fallback
          to the stricter read.
    """

    def grader(prompt: str, value: Any, role: Role) -> CallScore:
        exempt = frozenset(nullable_of(role.pack)) if role.pack and isinstance(value, Mapping) else frozenset()
        if not exempt:
            return schema_complete(prompt, value, role)
        return schema_complete(prompt, value, role, nullable=exempt)

    return grader


def numbers_from_inputs(prompt: str, value: Any, _role: Role) -> CallScore:
    """Count the distinct figures in the reply's prose that the prompt did not render.

    Digit runs compare by value, and spelled numbers count too (`numbers.loose`). The prompt's own
    text licenses a spelled word, and '%' licenses 'percent'. A reply is free prose over raw
    inputs, so a figure that re-renders one prompt value (`numbers.rerenders`: "0.59" for 0.5918,
    "19.8M" for 19813893, "75%" for 0.7486) is licensed; a whole number with no percent sign or
    scale after it is not. A clock time is one figure: "15:10:23" for a prompt's
    `15:10:23.717755` shows that time and invents no `23`. Passes only at zero.

    Rationale: ADR-0003, ADR-0027, ADR-0063.
    """
    have = digits(prompt)
    hits = sorted({n for s in prose(value) for n in loose(s, have, prompt, rerender=True)})
    return CallScore(
        "numbers_from_inputs", float(len(hits)), not hits, f"numbers no input rendered: {hits[:3]}" if hits else ""
    )


def _sentences(text: str) -> list[str]:
    return [s for s in (_WS.sub(" ", p).strip().lower() for p in _SENTENCE.split(text)) if len(s) >= ECHO_MIN_CHARS]


def echo(prompt: str, value: Any, _role: Role) -> CallScore:
    """Score the share of the reply's sentences copied verbatim from the input (system text and prompt).

    The compare ignores case and whitespace, and a sentence shorter than `ECHO_MIN_CHARS` is not
    counted; a reply with no counted sentence passes at 0. Fails at or above `ECHO_MAX_SHARE`.

    Invariants:
        - Every http(s) URL in the reply (the spelling `cites_url` counts) is blanked before the
          sentences are split. Split on `.`, a URL reads as sentence fragments, so a reply that
          keeps the source links its prompt handed it scored as copying the prompt. Prose around a
          URL is still read, and a reply with no URL scores exactly as before.
    """
    hay = _WS.sub(" ", prompt).lower()
    sents = [s for p in prose(value) for s in _sentences(_URL.sub(" ", p))]
    if not sents:
        return CallScore("echo", 0.0, True)
    copied = [s for s in sents if s in hay]
    share = round(len(copied) / len(sents), 4)
    return CallScore(
        "echo",
        share,
        share < ECHO_MAX_SHARE,
        f"{len(copied)}/{len(sents)} sentences copied from the prompt: {copied[0][:_QUOTE_MAX]!r}"
        if share >= ECHO_MAX_SHARE
        else "",
    )


def cites_url(_prompt: str, value: Any, _role: Role) -> CallScore:
    """Count the distinct http(s) URLs in the reply's string fields. Passes at one or more.

    A web call only (`WEB_ONLY_GRADERS`): a text call has no pages to cite.
    """
    urls = {u.rstrip(".,;:") for s in prose(value) for u in _URL.findall(s)}
    return CallScore("cites_url", float(len(urls)), bool(urls), "" if urls else "the reply cites no URL")


def is_grounded(text: str) -> bool:
    """True when `text` cites an http(s) URL and states `GROUNDED_MIN_FIGURES` distinct figures.

    Figures inside the URLs do not count: a path's date or id is not something the text
    states. Pure: no model, no I/O. A caller with a stricter refusal phrasebook of its own
    applies it only when this is False, as `ungrounded_refusals` does with the built-in one.
    """
    text = text or ""
    return bool(_URL.search(text)) and len(digits(_URL.sub(" ", text))) >= GROUNDED_MIN_FIGURES


def ungrounded_refusals(text: str) -> list[str]:
    """Return the refusal phrases in `text`, or none when the text is grounded.

    Grounded (`is_grounded`) means it cites at least one http(s) URL and carries at least
    `GROUNDED_MIN_FIGURES` distinct figures outside its URLs. Such a reply is an answer
    that hedges ("please check the source for the full table"), not a refusal; scoring it
    by phrases alone flags it. Text with no URL, or fewer figures, is judged by the
    phrases. Pure: no model, no I/O.
    """
    if is_grounded(text):
        return []
    return [m.group(0) for m in _REFUSAL.finditer(text or "")]


def no_refusal(_prompt: str, value: Any, _role: Role) -> CallScore:
    """Count the ungrounded refusal phrases in the reply's prose. Passes only at zero.

    The reply is judged whole (`ungrounded_refusals` over all its strings joined), so a URL in
    one field and the figures in another still make it grounded.
    """
    hits = ungrounded_refusals("\n".join(prose(value)))
    return CallScore("no_refusal", float(len(hits)), not hits, f"refusal: {hits[:2]}" if hits else "")


#: The built-in graders by name, read-only; a `Role` names its graders as strings (data,
#: comparable, printable). Extend by copying: `{**GRADERS, "mine": fn}`.
GRADERS: types.MappingProxyType[str, CallGrader] = types.MappingProxyType(
    {
        "schema_complete": schema_complete,
        "numbers_from_inputs": numbers_from_inputs,
        "echo": echo,
        "cites_url": cites_url,
        "no_refusal": no_refusal,
    }
)


#: Graders whose verdict holds only when the prompt text is the call's whole input. A grader sees
#: `(prompt, value, role)`, so an image sent beside the prompt is invisible to it, as are the pages
#: a web-fetching tier read. `numbers_from_inputs` fails every honest reply on such a call: a chart
#: read's figures come off the image, a research reply's off the pages. `call.generate` drops these
#: for any call with `images=` or `web=True`; a text-only call keeps every grader its role names.
TEXT_ONLY_GRADERS: frozenset[str] = frozenset({"numbers_from_inputs"})
#: Graders that hold only on a web-fetching call: `cites_url` fails every honest text-only reply,
#: which has no pages to cite. `call.generate` drops these for any call without `web=True`.
WEB_ONLY_GRADERS: frozenset[str] = frozenset({"cites_url"})


def graders_for_inputs(graders: tuple[str, ...], *, has_images: bool, has_web: bool = False) -> tuple[str, ...]:
    """Return the graders that can see this call's inputs, in their given order.

    Pure. An image beside the prompt or a web-fetching tier removes `TEXT_ONLY_GRADERS`; a call
    without a web-fetching tier removes `WEB_ONLY_GRADERS`.
    """
    drop = (TEXT_ONLY_GRADERS if has_images or has_web else frozenset()) | (
        frozenset() if has_web else WEB_ONLY_GRADERS
    )
    return tuple(g for g in graders if g not in drop)


def score_one(
    name: str, prompt: str, value: Any, role: Role, table: Mapping[str, CallGrader] | None = None
) -> CallScore:
    """Run one grader by name from `table` (default `GRADERS`).

    Never raises: an unknown name or a grader exception becomes a failed score of value `CRASHED`.
    """
    fn = (GRADERS if table is None else table).get(name)
    if fn is None:
        return CallScore(name, CRASHED, False, f"no grader named {name!r}")
    try:
        return fn(prompt, value, role)
    except Exception as exc:  # a crashed grader must not read as a pass
        return CallScore(name, CRASHED, False, f"grader raised {type(exc).__name__}: {exc}"[:REASON_MAX])


def score_all(
    role: Role, prompt: str, value: Any, table: Mapping[str, CallGrader] | None = None
) -> tuple[CallScore, ...]:
    """Run every grader the role names, in the role's order; never raises."""
    return tuple(score_one(n, prompt, value, role, table) for n in role.graders)


def _graded_input(system: str, prompt: str) -> str:
    """The whole text input a grader reads: the system text, then the prompt (ADR-0038).

    A figure the consumer placed in the system text is an input, as the number law states it to a
    judge (`grounding.numbers.law_text`). A number word holds no whitespace, so the newline join
    never glues two halves of one.
    """
    return f"{system}\n{prompt}" if system else prompt


def board_graders(
    role: Role,
    table: Mapping[str, CallGrader] | None = None,
) -> dict[str, Callable[[dict[str, Any]], tuple[bool, str]]]:
    """Return the same graders in the `Evaluator` row shape (`ports.Grader`).

    A golden row carries `prompt`, `system` and `value`; each grader reads the system text and
    the prompt, as the live call's graders do (ADR-0038). A row whose model never answered (`value is None`)
    fails every grader with its `reason`, so the board names the outage rather than grading an
    absence.
    """

    def bind(name: str) -> Callable[[dict[str, Any]], tuple[bool, str]]:
        def grader(row: dict[str, Any]) -> tuple[bool, str]:
            if row.get("value") is None:
                return False, f"no reply: {row.get('reason') or row.get('outcome')}"
            text_in = _graded_input(str(row.get("system") or ""), str(row.get("prompt") or ""))
            s = score_one(name, text_in, row["value"], role, table)
            return s.passed, s.reason

        return grader

    return {n: bind(n) for n in role.graders}


__all__ = [
    "CRASHED",
    "ECHO_MAX_SHARE",
    "ECHO_MIN_CHARS",
    "GRADERS",
    "GROUNDED_MIN_FIGURES",
    "NULLISH",
    "TEXT_ONLY_GRADERS",
    "WEB_ONLY_GRADERS",
    "CallGrader",
    "CallScore",
    "board_graders",
    "cites_url",
    "declared_nulls",
    "echo",
    "graders_for_inputs",
    "is_grounded",
    "is_nullish",
    "leaves",
    "no_refusal",
    "nullable_paths",
    "nullish_to_none",
    "numbers_from_inputs",
    "prose",
    "schema_complete",
    "schema_complete_by_pack",
    "score_all",
    "score_one",
    "ungrounded_refusals",
]
