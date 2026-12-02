"""Per-role declarations a consumer keeps beside its roles: shadow gates and grounding modes.

Two tables a consumer owns, and the checks that hold each against the registered roles:

- SHADOW GATES (`{role: (grader, ...)}`): graders a role would be gated on, but is not yet. The
  reply is kept exactly as an ungated role's reply; the consumer counts the failure as "would
  refuse". An ENFORCED gate is never declared here: it is `Role.gates`, read off the roles by
  `enforced`, so the two can never be declared twice.
- GROUNDING MODES (`{role: mode}`): how each role keeps a figure it did not see out of the text it
  ships, one word per role, `none:<why>` when the reply shows no figure a reader acts on.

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

Invariants:
    - Never raises: a problem is returned as a line, never thrown, so a consumer's test can list
      every disagreement at once.
    - `problems` functions return an empty list exactly when the table and the roles agree.
    - `refused` is true only for an `invalid` reply whose reason starts with `GATE_PREFIX`: a
      malformed reply, a caller's own validator, or a request fault is never a gate refusal.

Rationale: ADR-0048.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, Protocol, cast

#: The reason prefix of a reply an acceptance gate refused: `gate: <grader>: <reason>`.
GATE_PREFIX = "gate:"

#: A grounding mode word (the part of a declaration before any `:`).
GroundingMode = Literal["slots", "spans", "verifier", "gated", "graded", "none"]

#: Every mode word a grounding declaration may use, `none` included.
GROUNDING_MODES: frozenset[str] = frozenset({"slots", "spans", "verifier", "gated", "graded", "none"})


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


__all__ = [
    "GATE_PREFIX",
    "GROUNDING_MODES",
    "GatedRole",
    "GroundingMode",
    "OutcomeLike",
    "by_grounding_mode",
    "enforced",
    "grounding_mode",
    "grounding_problems",
    "refused",
    "shadow_gates",
    "shadow_problems",
]
