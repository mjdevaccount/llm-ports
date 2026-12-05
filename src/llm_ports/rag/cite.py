"""Citation-grounded generation: a working `Citer`, its citation grammar, and the entailment check.

Three pieces, used in order:

- `citation_schema(chunk_ids)` builds the strict per-call output type. A claim's `evidence_ids` is
  a list of literals drawn from THIS call's chunk ids, so an id the model was not given cannot be
  typed: a server that compiles a JSON schema into a grammar refuses it token by token. The claim
  text's length cap sits inside its pattern (`grounding.slots.capped_pattern`), because a
  schema-to-grammar compiler may drop `maxLength` on a patterned string.
- `GenerateCiter` is the `Citer` port over `call.generate`: no chunks means no model call; one
  grammar-bound generation per question; an optional validator earns ONE re-ask, after which its
  problems are REPORTED in `extras["problems"]`, never hidden. The caller decides what to drop.
- `verify(items, grounder)` sends each cited claim, with the spans it cites, through a `Grounder`,
  fail-soft: the result says `not_configured`, `ok` or `unavailable`, and an unreachable judge
  stops the run without guessing a verdict for the claims after it.

`render(answer, citations=...)` prints the kept claims, with numbered markers and a source list
when `citations` is true. Whether a surface may turn citations off is the source's usage
(`call.roles.prints_citations`), not the surface's choice.

Invariants:
    - `GenerateCiter.answer` keeps the `Citer` contract: every `evidence_ids` is a subset of the
      chunk ids it was given (the grammar makes it so; `CitedAnswer.unknown_ids()` is empty).
    - `verify` never invents a verdict: a claim it did not judge has `None`, never `supported`.
    - `render` numbers sources in order of first citation; an id not in `answer.chunks` gets no
      marker, so a printed marker always resolves to a listed source.

Rationale: ADR-0040, ADR-0059 (`render`).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from llm_ports.call import Hooks, generate, require_ok
from llm_ports.call.roles import Role
from llm_ports.grounding.slots import PROSE_CHARS, capped_str, literal_of
from llm_ports.ports import (
    Chunk,
    CitedAnswer,
    Claim,
    Generated,
    Generator,
    Grounder,
    GrounderUnavailable,
    GroundingVerdict,
    RetryMessage,
)

#: The longest claim text `citation_schema` lets the model type, by default.
CLAIM_TEXT_MAX = 220
#: The most claims per answer, by default.
MAX_CLAIMS = 3
#: The most chunk ids one claim may cite, by default.
MAX_EVIDENCE = 3
#: The longest reason `verify` keeps from a verdict or an unavailable judge.
REASON_MAX = 300
#: The per-claim field names `citation_schema` owns; a caller's claim field may not reuse one.
CLAIM_RESERVED = frozenset({"text", "evidence_ids"})
#: The top-level field name `citation_schema` owns; a `before` or `after` field may not reuse it.
TOP_RESERVED = frozenset({"claims"})
#: The default description of the claim text, which the model reads in the schema.
TEXT_DESCRIPTION = "one claim the cited chunks state"

#: Builds the per-call output type from the chunks the call was given.
SchemaFor = Callable[[Sequence[Chunk]], type[BaseModel]]
#: Audits the parsed output (as a dict); a non-empty result earns one re-ask.
CardCheck = Callable[[Mapping[str, Any]], Sequence[Any]]
#: A call path with `call.generate`'s keywords: `GenerateCiter` calls it with `role` positionally and
#: `prompt`, `output`, `generator`, `validate`, `retry_message`, `metadata` as keywords, plus `system`
#: when one was given and `hooks` when they were given.
CallPath = Callable[..., Awaitable[Generated[Any]]]
#: How a `verify` run ended.
VerifyStatus = Literal["not_configured", "ok", "unavailable"]

_STRICT = ConfigDict(extra="forbid")


def citation_schema(
    chunk_ids: Iterable[str],
    *,
    text_chars: str = PROSE_CHARS,
    text_max: int = CLAIM_TEXT_MAX,
    max_claims: int = MAX_CLAIMS,
    max_evidence: int = MAX_EVIDENCE,
    claim_fields: Mapping[str, Any] | None = None,
    before: Mapping[str, Any] | None = None,
    after: Mapping[str, Any] | None = None,
    name: str = "CitedCard",
    claim_name: str = "",
    text_description: str = TEXT_DESCRIPTION,
) -> type[BaseModel]:
    """Return the strict output type for one call: claims that cite only `chunk_ids`.

    The model is `{**before, "claims": [{"text", "evidence_ids", **claim_fields}], **after}`, in that
    property order (a `reasoning` field in `before` is the model's room to think before it
    commits). Every level forbids extra keys.

    Args:
        chunk_ids: The ids this call may cite. Duplicates are collapsed.
        text_chars: One regex character class the claim text is drawn from. The default is the
            digit-free `PROSE_CHARS`; a caller whose claims carry figures widens it and checks them
            with `grounding.numbers`.
        text_max: The longest claim text, enforced inside the pattern.
        max_claims: The most claims.
        max_evidence: The most ids one claim cites (at least one is required).
        claim_fields: Extra per-claim fields, as `create_model` field definitions.
        before: Top-level fields placed before `claims`.
        after: Top-level fields placed after `claims`.
        name: The model's name, which a test stub may dispatch on.
        claim_name: The claim model's name; empty means `name + "Claim"`. Both names appear in
            the schema the model reads.
        text_description: The claim text's description, which the model reads in the schema.

    Returns:
        A pydantic model class.

    Raises:
        ValueError: `chunk_ids` is empty (a call that can only fail is not made), a bound is below
            one, a claim field reuses a name in `CLAIM_RESERVED`, or a `before` or `after`
            field reuses `TOP_RESERVED` or appears in both.
    """
    ids = sorted(set(chunk_ids))
    if not ids:
        raise ValueError("no chunk id to cite")
    if min(text_max, max_claims, max_evidence) < 1:
        raise ValueError("text_max, max_claims and max_evidence must each be at least 1")
    extra_claim, head, tail = dict(claim_fields or {}), dict(before or {}), dict(after or {})
    clash = sorted(
        {n for n in extra_claim if n in CLAIM_RESERVED}
        | {n for n in [*head, *tail] if n in TOP_RESERVED}
        | (head.keys() & tail.keys())
    )
    if clash:
        raise ValueError(f"field name(s) {clash} are reserved or repeated")
    cite: Any = literal_of(ids)
    claim = create_model(
        claim_name or f"{name}Claim",
        __config__=_STRICT,
        text=capped_str(text_chars, text_max, description=text_description),
        evidence_ids=(list[cite], Field(min_length=1, max_length=max_evidence)),
        **extra_claim,
    )
    fields: dict[str, Any] = {**head, "claims": (list[claim], Field(max_length=max_claims)), **tail}  # type: ignore[valid-type]  # a model class built at runtime
    return create_model(name, __config__=_STRICT, **fields)


def default_retry_message(problems: Sequence[Any]) -> str:
    """Return the re-ask text: the problems, joined, after one instruction line."""
    return "Fix these and answer again: " + "; ".join(str(p) for p in problems)


def _default_schema(chunks: Sequence[Chunk]) -> type[BaseModel]:
    return citation_schema(c.id for c in chunks)


def claims_of(output: Mapping[str, Any]) -> tuple[Claim, ...]:
    """Return the parsed output's claims as port `Claim`s.

    `text` and `evidence_ids` map onto the claim; every other key the grammar wrote goes under
    `Claim.meta`, so a caller can rebuild its own shape. Pure; never raises.
    """
    out: list[Claim] = []
    for c in output.get("claims") or []:
        meta = {k: v for k, v in c.items() if k not in ("text", "evidence_ids")}
        ids = tuple(str(i) for i in c.get("evidence_ids") or [])
        out.append(Claim(str(c.get("text") or ""), ids, meta=meta))
    return tuple(out)


class GenerateCiter:
    """The `Citer` port as one grammar-bound `call.generate` per question.

    The question is the prompt as given: rendering the chunks into it (or into `system`) is the
    caller's, since only the caller knows its corpus's shape. Per-question context belongs in the
    constructor's closures; one `GenerateCiter` per question is the intended life.

    Args:
        role: The role the call runs as.
        generator: The `Generator` the call goes through. None only with a `call_path` that
            resolves its own.
        schema_for: Builds the output type from the call's chunks; default `citation_schema` over
            their ids.
        validate: Audits the parsed output as a dict; a non-empty result earns one re-ask, after
            which it is reported in `extras["problems"]`.
        hooks: The call path's hooks.
        system: The system text.
        retry_message: The re-ask text from the problems; default `default_retry_message`.
        metadata: Passed to the call path's trace.
        call_path: The call to make; default `call.generate`. A consumer whose own facade wraps
            `call.generate` (admission, clocks, per-call hooks) passes it here, so the citer
            changes nothing about how its calls are made.

    Raises:
        ValueError: `generator` is None and no `call_path` was given.
    """

    def __init__(
        self,
        role: Role,
        generator: Generator | None,
        schema_for: SchemaFor = _default_schema,
        validate: CardCheck | None = None,
        *,
        hooks: Hooks | None = None,
        system: str = "",
        retry_message: RetryMessage = default_retry_message,
        metadata: Mapping[str, Any] | None = None,
        call_path: CallPath | None = None,
    ) -> None:
        if generator is None and call_path is None:
            raise ValueError("a generator is required unless call_path resolves its own")
        self._call: CallPath = call_path if call_path is not None else generate
        self._role = role
        self._generator = generator
        self._schema_for = schema_for
        self._validate = validate
        self._hooks = hooks
        self._system = system
        self._retry_message = retry_message
        self._metadata = dict(metadata) if metadata else None
        self.model_name: str = role.resolved_model

    async def answer(self, q: str, chunks: Sequence[Chunk]) -> CitedAnswer:
        """Answer `q` from `chunks`; each claim cites only the ids of `chunks`.

        No chunks: an empty answer and no model call. `extras` carries `output` (the parsed output
        as a dict, every field the grammar wrote), `retries`, `latency_ms` and `problems`.

        Raises:
            GenerationFailed: The call did not end `ok` (`gated` included), with its outcome and
                reason. The `Citer` contract is that a failure propagates; the caller fails soft.
            ValueError: `schema_for` refused the chunks.
        """
        by_id = {c.id: c for c in chunks}
        if not chunks:
            return CitedAnswer(question=q, claims=(), chunks=by_id, model=self.model_name)
        check = self._validate

        def _check(out: BaseModel) -> list[Any]:
            return list(check(out.model_dump())) if check is not None else []

        optional: dict[str, Any] = {}
        if self._system:
            optional["system"] = self._system
        if self._hooks is not None:
            optional["hooks"] = self._hooks
        t0 = time.monotonic()
        res = await self._call(
            self._role,
            prompt=q,
            output=self._schema_for(chunks),
            generator=self._generator,
            validate=_check if check is not None else None,
            retry_message=self._retry_message,
            metadata=self._metadata,
            **optional,
        )
        output = require_ok(res).model_dump()
        extras = {
            "output": output,
            "retries": res.retries,
            "latency_ms": int((time.monotonic() - t0) * 1000),
            "problems": list(res.problems),
        }
        model = (res.answered.model if res.answered is not None else "") or res.model or self.model_name
        return CitedAnswer(question=q, claims=claims_of(output), chunks=by_id, model=model, extras=extras)


@dataclass(frozen=True)
class Verified:
    """What `verify` returns.

    Attributes:
        status: `not_configured` (no grounder: nothing ran), `ok` (every cited claim judged) or
            `unavailable` (the judge stopped answering; the claims after it are unjudged).
        verdicts: One per item, in order: the verdict, or None for a claim not judged (it cites
            nothing, or the judge was unavailable by then).
        checker: The checker the last verdict named, else the grounder's `checker` attribute,
            else empty.
        reason: Why the judge was unavailable, capped at `REASON_MAX`; empty otherwise. A
            verdict's own `reason` is capped the same way.

    Invariants:
        - `len(verdicts)` equals the number of items given.
        - A None verdict is never read as supported.
    """

    status: VerifyStatus
    verdicts: tuple[GroundingVerdict | None, ...]
    checker: str = ""
    reason: str = ""

    @property
    def checked(self) -> int:
        """The number of claims judged."""
        return sum(v is not None for v in self.verdicts)

    @property
    def unsupported(self) -> tuple[int, ...]:
        """The indexes of judged claims the grounder did not support: the caller's drops."""
        return tuple(i for i, v in enumerate(self.verdicts) if v is not None and not v.supported)


def cited(answer: CitedAnswer) -> tuple[tuple[Claim, tuple[Chunk, ...]], ...]:
    """Return each claim of `answer` with the chunks it cites, resolved from `answer.chunks`.

    An id not in `answer.chunks` is skipped. Pure; never raises.
    """
    return tuple((c, tuple(answer.chunks[i] for i in c.evidence_ids if i in answer.chunks)) for c in answer.claims)


async def verify(items: Sequence[tuple[Claim, Sequence[Chunk]]], grounder: Grounder | None) -> Verified:
    """Judge each claim against the spans it cites, fail-soft.

    A claim with no `evidence_ids` is not judged. `Grounder.verdict` is synchronous by the port's
    contract, so it runs in a thread and a slow judge never stalls the event loop.

    Args:
        items: Claims, each with the chunks it cites, already resolved (`cited(answer)` does it for
            a `CitedAnswer`).
        grounder: The judge; None skips the step (`not_configured`).

    Returns:
        The verdicts and how the run ended.

    Raises:
        Exception: Whatever the grounder raises other than `GrounderUnavailable`: a bug, not an
            outage, and never read as a verdict.
    """
    n = len(items)
    if grounder is None:
        return Verified("not_configured", (None,) * n)
    checker = str(getattr(grounder, "checker", "") or "")
    verdicts: list[GroundingVerdict | None] = []
    for claim, spans in items:
        if not claim.evidence_ids:
            verdicts.append(None)
            continue
        try:
            v = await asyncio.to_thread(grounder.verdict, claim, tuple(spans))
        except GrounderUnavailable as exc:
            rest = (None,) * (n - len(verdicts))
            return Verified("unavailable", (*verdicts, *rest), checker, str(exc)[:REASON_MAX])
        checker = v.checker or checker
        verdicts.append(replace(v, reason=v.reason[:REASON_MAX]) if len(v.reason) > REASON_MAX else v)
    return Verified("ok", tuple(verdicts), checker)


def render(answer: CitedAnswer, *, citations: bool, keep: Iterable[int] | None = None) -> str:
    """Print an answer's claims, with citation markers and a source list when `citations` is true.

    Args:
        answer: The cited answer.
        citations: Print `[n]` after each claim and a `Sources:` list of `[n] title <url>` lines.
            Pass `call.roles.prints_citations(usage, flag)` so a source's usage decides.
        keep: The claim indexes to print (the caller's prune, e.g. without `Verified.unsupported`);
            None prints every claim.

    Returns:
        The text: claims joined by a space, then, with citations, a blank line and the sources.
        Empty when no claim is kept. Never raises.
    """
    wanted = None if keep is None else set(keep)
    claims = [c for i, c in enumerate(answer.claims) if wanted is None or i in wanted]
    if not citations:
        return " ".join(c.text.strip() for c in claims)
    number: dict[str, int] = {}
    parts: list[str] = []
    for c in claims:
        marks = []
        for cid in c.evidence_ids:
            if cid in answer.chunks:
                marks.append(number.setdefault(cid, len(number) + 1))
        tag = "".join(f"[{k}]" for k in sorted(set(marks)))
        parts.append(f"{c.text.strip()} {tag}" if tag else c.text.strip())
    body = " ".join(parts)
    if not number:
        return body
    lines = []
    for cid, k in number.items():
        ch = answer.chunks[cid]
        label = ch.title or ch.source or cid
        lines.append(f"[{k}] {label}" + (f" <{ch.url}>" if ch.url else ""))
    return body + "\n\nSources:\n" + "\n".join(lines)


__all__ = [
    "CLAIM_RESERVED",
    "CLAIM_TEXT_MAX",
    "MAX_CLAIMS",
    "MAX_EVIDENCE",
    "REASON_MAX",
    "TEXT_DESCRIPTION",
    "TOP_RESERVED",
    "CallPath",
    "CardCheck",
    "GenerateCiter",
    "SchemaFor",
    "Verified",
    "VerifyStatus",
    "citation_schema",
    "cited",
    "claims_of",
    "default_retry_message",
    "render",
    "verify",
]
