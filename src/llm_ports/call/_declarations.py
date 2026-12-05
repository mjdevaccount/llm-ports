"""Declarations a consumer keeps beside its roles: shadow gates, grounding modes, source usage.

Three tables a consumer owns, and the checks that hold each against the registered roles:

- SHADOW GATES (`{role: (grader, ...)}`): graders a role would be gated on, but is not yet. The
  reply is kept exactly as an ungated role's reply; the consumer counts the failure as "would
  refuse". An ENFORCED gate is never declared here: it is `Role.gates`, read off the roles by
  `enforced`, so the two can never be declared twice.
- GROUNDING MODES (`{role: mode}`): how each role keeps a figure it did not see out of the text it
  ships, one word per role, `none:<why>` when the reply shows no figure a reader acts on.
- SOURCE USAGE (`{source: Usage}`, with `{role: (source, ...)}` saying what each role reads): how
  the words of an authored source may be used, one policy per source, declared with the source
  and never chosen per call. The usage axis is orthogonal to the grounding mode (figures) but
  constrains it: a source that must be cited may only be read by a role whose mode cites.

The tables stay with the consumer (they are its evidence); these functions take the table as an
argument on every call, so a test that swaps the consumer's table sees the swap.

The grounding modes, strongest first:

    slots     grounded by construction: the model cites ids under a digit-free grammar and code
              prints the values.
    spans     each kept claim cites input spans; what the checks cannot see is judged against them.
    verifier  the model restyles a deterministic template; a post-verifier refuses any figure not
              in the template, and the template stands.
    gated     refused after the fact: a grader that sees an unlicensed figure is an acceptance gate
              (`Role.gates`), so a failing reply is never returned `ok`.
    graded    detected, not prevented: a grader counts the invented figure after the call.
    none:<why> the reply carries no figure a reader acts on; the why is required.

The source usages, most faithful first:

    cite           faithful use: every claim is grounded in the source and its citations are
                   printed. A reader of it runs under a citing mode (`CITING_MODES`).
    cite_optional  grounded and cited internally (a citing mode, as `cite`); whether the
                   citations are printed is a render flag (`prints_citations`).
    restate        learn from the source and say it in the writer's own words: no citation is
                   printed, and the text must pass a deterministic overlap check against the
                   source spans under the `OverlapLimit` the source declares (`usage_check`
                   builds it for `call.verified`). A failing text is re-asked or rejected,
                   never shipped; a missing or unusable limit refuses every text.

Invariants:
    - Never raises: a problem is returned as a line, never thrown, so a consumer's test can list
      every disagreement at once.
    - `problems` functions return an empty list exactly when the table and the roles agree.
    - `refused` is true only for an `invalid` reply whose reason starts with `GATE_PREFIX`: a
      malformed reply, a caller's own validator, or a request fault is never a gate refusal.

Rationale: ADR-0048 (gates, grounding), ADR-0059 (source usage).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from llm_ports.grounding._belt import Problem
from llm_ports.grounding.quotes import OverlapLimit, restate_check

#: The reason prefix of a reply an acceptance gate refused: `gate: <grader>: <reason>`.
GATE_PREFIX = "gate:"

#: A grounding mode word (the part of a declaration before any `:`).
GroundingMode = Literal["slots", "spans", "verifier", "gated", "graded", "none"]

#: Every mode word a grounding declaration may use, `none` included.
GROUNDING_MODES: frozenset[str] = frozenset({"slots", "spans", "verifier", "gated", "graded", "none"})

#: How the words of an authored source may be used.
SourceUsage = Literal["cite", "cite_optional", "restate"]

#: Every usage a source declaration may use.
SOURCE_USAGES: frozenset[str] = frozenset({"cite", "cite_optional", "restate"})

#: The grounding modes that tie each kept claim to what it rests on: a reader of a `cite` or
#: `cite_optional` source runs under one of these.
CITING_MODES: frozenset[str] = frozenset({"slots", "spans"})


@dataclass(frozen=True)
class Usage:
    """One source's usage policy.

    Attributes:
        kind: How the source's words may be used.
        limit: The overlap a restatement may have with the source; required for `restate`,
            absent for every other kind.

    Invariants:
        - Constructing never raises; `usage_problems` names a policy that is not usable.
    """

    kind: SourceUsage
    limit: OverlapLimit | None = None


class GatedRole(Protocol):
    """What the gate checks read off a role: its name, graders and enforced gates."""

    @property
    def name(self) -> str:
        """`feature.action`."""
        ...

    @property
    def graders(self) -> tuple[str, ...]:
        """The grader table keys scored on every `ok` reply."""
        ...

    @property
    def gates(self) -> tuple[str, ...]:
        """The graders, among `graders`, that refuse a failing reply."""
        ...


class OutcomeLike(Protocol):
    """A reply or a raised failure that carries a named outcome and a reason."""

    @property
    def outcome(self) -> str:
        """The outcome word (`ok`, `invalid`, ...)."""
        ...

    @property
    def reason(self) -> str | None:
        """The failure reason, None on success."""
        ...


def shadow_gates(table: Mapping[str, tuple[str, ...]], role: str) -> tuple[str, ...]:
    """Return the graders `role` is gated on in shadow.

    Args:
        table: The consumer's shadow table.
        role: A role name.

    Returns:
        The shadow graders; empty for an enforced, ungated or unknown role. Never raises.
    """
    return tuple(table.get(role, ()))


def enforced(roles: Iterable[GatedRole]) -> dict[str, tuple[str, ...]]:
    """Return `{role: gates}` for every role that arms one, read off the roles.

    Args:
        roles: The registered roles.

    Returns:
        One entry per role with a non-empty `gates`. Never raises.
    """
    return {r.name: tuple(r.gates) for r in roles if r.gates}


def refused(res: OutcomeLike) -> bool:
    """Say whether `res` is a reply an acceptance gate refused.

    Args:
        res: A call result, or a raised failure carrying `outcome` and `reason`.

    Returns:
        True for outcome `invalid` with a reason starting `GATE_PREFIX`. False for every other
        `invalid` (a malformed reply, a caller's own validator) and for a request fault whose
        reason also starts `gate:` (a role naming a gate its grader table lacks). Never raises.
    """
    return res.outcome == "invalid" and str(res.reason or "").startswith(GATE_PREFIX)


def shadow_problems(table: Mapping[str, tuple[str, ...]], roles: Iterable[GatedRole]) -> list[str]:
    """List every way a shadow table disagrees with the registered roles.

    Args:
        table: The consumer's shadow table.
        roles: The registered roles.

    Returns:
        One line per problem, sorted by role (empty = consistent): a shadow role that is not
        registered, a shadow gate that is not among the role's graders, and a grader that is
        both a shadow gate and an enforced one. Never raises.
    """
    by_name = {r.name: r for r in roles}
    out: list[str] = []
    for name, graders in sorted(table.items()):
        role = by_name.get(name)
        if role is None:
            out.append(f"{name}: shadow-gated but not registered")
            continue
        out += [f"{name}: shadow gate {g!r} is not among its graders" for g in graders if g not in role.graders]
        out += [f"{name}: {g!r} is both a shadow gate and an enforced one" for g in graders if g in role.gates]
    return out


def grounding_mode(table: Mapping[str, str], role: str) -> GroundingMode | None:
    """Return the mode word `role` declares (`none:<why>` reads as `none`).

    Args:
        table: The consumer's grounding table.
        role: A role name.

    Returns:
        The mode word, or None when the role is undeclared or declares an unknown word. Never
        raises.
    """
    word = table.get(role, "").split(":", 1)[0]
    return cast("GroundingMode", word) if word in GROUNDING_MODES else None


def grounding_problems(table: Mapping[str, str], names: Iterable[str]) -> list[str]:
    """List every way a grounding table disagrees with the registered role names.

    Args:
        table: The consumer's grounding table.
        names: The registered role names.

    Returns:
        One line per problem (empty = consistent): a registered role with no declaration, a
        declaration with no registered role, `none` without a why, and an unknown mode or a mode
        other than `none` carrying a `:` suffix. Never raises.
    """
    have = set(names)
    out = [f"{n}: registered but undeclared" for n in sorted(have - table.keys())]
    out += [f"{n}: declared but not registered" for n in sorted(table.keys() - have)]
    for n, v in sorted(table.items()):
        word, _, why = v.partition(":")
        if word == "none" and not why.strip():
            out.append(f"{n}: 'none' needs a why")
        elif word != "none" and (word not in GROUNDING_MODES or why):
            out.append(f"{n}: unknown mode {v!r}")
    return out


def by_grounding_mode(table: Mapping[str, str], word: str) -> frozenset[str]:
    """Return the roles a grounding table declares under one mode word.

    Args:
        table: The consumer's grounding table.
        word: A mode word.

    Returns:
        The role names whose declaration reads as `word`. Never raises.
    """
    return frozenset(n for n in table if grounding_mode(table, n) == word)


_STRICTNESS: dict[str, int] = {"cite_optional": 0, "cite": 1, "restate": 2}


def _kind(word: str) -> SourceUsage:
    """A usage word as itself, an unknown one as `restate`: the usage that prints nothing and checks."""
    return cast("SourceUsage", word) if word in SOURCE_USAGES else "restate"


def _sources(reads: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Read every role's sources once, so a one-shot iterable is not spent by the first walk."""
    return {r: tuple(srcs) for r, srcs in reads.items()}


def _tightest(limits: Iterable[OverlapLimit]) -> OverlapLimit | None:
    got = list(limits)
    if not got:
        return None
    return OverlapLimit(
        n=min(x.n for x in got),
        max_share=min(x.max_share for x in got),
        max_run=min(x.max_run for x in got),
    )


def usage_of(table: Mapping[str, Usage], reads: Mapping[str, Iterable[str]], role: str) -> Usage | None:
    """Return the usage a role's output is held to: the strictest of the sources it reads.

    Strictness is `restate` over `cite` over `cite_optional`. When several restated sources are
    read, the limit is the tightest of each field. A role reading both a cited and a restated
    source has no consistent usage; `usage_problems` names it, and this returns `restate`, the
    one that never prints a source's words. An unknown usage word also reads as `restate`, so
    a table loaded from data fails closed (`usage_check` then refuses for the missing limit).

    Args:
        table: The consumer's source usage table.
        reads: `{role: sources}`, what each role reads.
        role: A role name.

    Returns:
        The role's usage, or None when it reads no declared source. Never raises.
    """
    got = [table[s] for s in tuple(reads.get(role, ())) if s in table]
    if not got:
        return None
    kind = max((_kind(u.kind) for u in got), key=lambda k: _STRICTNESS[k])
    limit = _tightest(u.limit for u in got if _kind(u.kind) == "restate" and u.limit is not None)
    return Usage(kind=kind, limit=limit if kind == "restate" else None)


def prints_citations(usage: Usage | None, requested: bool) -> bool:
    """Say whether a render shows citations: forced on for `cite`, off for `restate`.

    Args:
        usage: The output's usage (`usage_of`); None (no declared source) honours `requested`.
        requested: The render flag a surface asks for.

    Returns:
        True for `cite`, False for `restate`, `requested` otherwise. Never raises.
    """
    if usage is None or usage.kind == "cite_optional":
        return requested
    return usage.kind == "cite"


def usage_problems(
    table: Mapping[str, Usage],
    reads: Mapping[str, Iterable[str]],
    grounding: Mapping[str, str],
) -> list[str]:
    """List every way a source usage table disagrees with the readers and their grounding modes.

    Args:
        table: The consumer's source usage table.
        reads: `{role: sources}`, what each role reads.
        grounding: The consumer's grounding table.

    Returns:
        One line per problem (empty = consistent): an unknown usage, a `restate` with no limit or
        an unusable one, a limit on a usage that is not `restate`, a source no role reads, a role
        reading an undeclared source, a reader of a cited source whose grounding mode does not
        cite, and a role reading both a cited and a restated source. Never raises.
    """
    out: list[str] = []
    for src, u in sorted(table.items()):
        if u.kind not in SOURCE_USAGES:
            out.append(f"{src}: unknown usage {u.kind!r}")
        elif u.kind == "restate" and u.limit is None:
            out.append(f"{src}: 'restate' needs an OverlapLimit")
        elif u.kind == "restate" and u.limit is not None:
            out += [f"{src}: {p}" for p in u.limit.problems()]
        elif u.limit is not None:
            out.append(f"{src}: an OverlapLimit belongs to 'restate', not {u.kind!r}")
    reads = _sources(reads)
    read = {s for srcs in reads.values() for s in srcs}
    out += [f"{s}: declared but no role reads it" for s in sorted(table.keys() - read)]
    for role, srcs in sorted(reads.items()):
        kinds = {table[s].kind for s in srcs if s in table}
        out += [f"{role}: reads {s!r}, which declares no usage" for s in sorted(set(srcs) - table.keys())]
        mode = grounding_mode(grounding, role)
        cited = sorted(s for s in srcs if s in table and table[s].kind in ("cite", "cite_optional"))
        if cited and mode not in CITING_MODES:
            out.append(
                f"{role}: reads cited {', '.join(map(repr, cited))} under mode {mode!r}; "
                f"a cited source needs one of {sorted(CITING_MODES)}"
            )
        if "restate" in kinds and kinds & {"cite", "cite_optional"}:
            out.append(f"{role}: reads both a cited and a restated source; split the role")
    return out


def by_usage(table: Mapping[str, Usage], reads: Mapping[str, Iterable[str]], kind: str) -> frozenset[str]:
    """Return the roles whose output is held to one usage (`usage_of`).

    Args:
        table: The consumer's source usage table.
        reads: `{role: sources}`.
        kind: A usage word.

    Returns:
        The role names. Never raises.
    """
    held = _sources(reads)
    return frozenset(r for r in held if (u := usage_of(table, held, r)) is not None and u.kind == kind)


#: The `Problem.reason` a `usage_check` returns when a restatement has no usable limit to be held to.
NO_LIMIT_REASON = "the source declares no usable overlap limit, so a restatement of it cannot ship"


def usage_check[T](
    usage: Usage | None,
    sources: Sequence[str | None],
    *,
    text_of: Callable[[T], str | None],
    path: str = "text",
) -> Callable[[T], list[Problem]] | None:
    """Return the wording check a usage puts on an answer, for `call.verified`; None when it has none.

    Args:
        usage: The output's usage (`usage_of`).
        sources: The source spans the answer was written from.
        text_of: Reads the text out of an answer.
        path: The answer part the problems name.

    Returns:
        For `restate`, `grounding.quotes.restate_check` under the declared limit; when the limit
        is missing or unusable, a check that refuses every answer (`NO_LIMIT_REASON`), so a bad
        declaration fails closed. None for `cite`, `cite_optional` and no usage: their wording
        is not checked against the source. Never raises.
    """
    if usage is None or _kind(usage.kind) != "restate":
        return None
    limit = usage.limit
    if limit is None or limit.problems():
        why = "; ".join(limit.problems()) if limit is not None else "none declared"

        def refuse(answer: T) -> list[Problem]:
            return [Problem(path, NO_LIMIT_REASON, why)]

        return refuse
    return restate_check(sources, limit, text_of=text_of, path=path)


__all__ = [
    "CITING_MODES",
    "GATE_PREFIX",
    "GROUNDING_MODES",
    "NO_LIMIT_REASON",
    "SOURCE_USAGES",
    "GatedRole",
    "GroundingMode",
    "OutcomeLike",
    "SourceUsage",
    "Usage",
    "by_grounding_mode",
    "by_usage",
    "enforced",
    "grounding_mode",
    "grounding_problems",
    "prints_citations",
    "refused",
    "shadow_gates",
    "shadow_problems",
    "usage_check",
    "usage_of",
    "usage_problems",
]
