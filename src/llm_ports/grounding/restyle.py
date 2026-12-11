"""A restyle of a fixed line, held to the line it restyles.

A model is asked to rephrase a template that code already rendered. The template is the fact; the
restyle is accepted only when it adds none. `problem` names the first reason a candidate fails:

- shape: empty, longer than the template allows, or more sentences than allowed;
- number: a number the template does not hold (the number law, `grounding.loose`);
- name: an upper-case token (an acronym, a symbol) that is neither in the template nor in
  `Rules.safe_names`;
- claim: something the template asserted that the restyle no longer does, as the consumer's own
  `Rules.dropped` reports it.

`shape_limit` grows with the template, so a restyle as long as its template is never refused for
length. `token_ceiling` is the output-token limit to send with the call: it always admits a reply
as long as `shape_limit` allows, so a reply the verifier would accept is not cut before it is seen.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from llm_ports.grounding._belt import allowed_numbers, loose

RejectKind = Literal["empty", "too_long", "sentences", "number", "name", "claim"]

#: An upper-case token of two to seven characters: an acronym or a symbol.
NAMES = re.compile(r"\b[A-Z][A-Z0-9]{1,6}\b")

# A terminator followed by a space or the end: the point in "1.8" is not one.
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


@dataclass(frozen=True, slots=True)
class Rules:
    """What a restyle may be.

    `floor`, `slack` and `pad` set the length limit: `max(floor, len(template) * slack + pad)`
    characters. `chars_per_token` is the fewest characters one output token carries for this kind
    of text, and `token_slack` is added on top. `safe_names` are upper-case tokens allowed without
    being in the template. `dropped(template, restyle)` returns the names of the claims the
    restyle lost; None skips the check.
    """

    floor: int = 320
    slack: float = 1.35
    pad: int = 20
    chars_per_token: int = 2
    token_slack: int = 32
    max_sentences: int = 1
    safe_names: frozenset[str] = frozenset()
    names: re.Pattern[str] = NAMES
    dropped: Callable[[str, str], Iterable[str]] | None = None

    def __post_init__(self) -> None:
        if self.slack < 1 or self.pad < 0:
            raise ValueError("slack must be >= 1 and pad >= 0: a restyle as long as its template must fit")
        if self.chars_per_token < 1 or self.token_slack < 0:
            raise ValueError("chars_per_token must be >= 1 and token_slack >= 0")
        if self.floor < 0 or self.max_sentences < 1:
            raise ValueError("floor must be >= 0 and max_sentences >= 1")


@dataclass(frozen=True, slots=True)
class Reject:
    """Why a restyle was refused.

    `detail` is the offending number or name, the two lengths, or the dropped claims; empty when
    the kind says it all.
    """

    kind: RejectKind
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}" if self.detail else self.kind


DEFAULT = Rules()


def clean(value: object) -> str:
    """The candidate as text, without the quotes and spaces a model wraps a line in."""
    return str(value or "").strip().strip('"').strip()


def shape_limit(template: str, rules: Rules = DEFAULT) -> int:
    """The longest restyle of `template` accepted, in characters. Never under `len(template)`."""
    return max(rules.floor, int(len(template) * rules.slack) + rules.pad)


def token_ceiling(template: str, floor: int = 0, rules: Rules = DEFAULT) -> int:
    """The output-token limit to send for one restyle of `template`.

    Never under `floor`, and enough for a reply as long as `shape_limit` allows.
    """
    return max(floor, shape_limit(template, rules) // rules.chars_per_token + rules.token_slack)


def problem(candidate: object, template: str, rules: Rules = DEFAULT) -> Reject | None:
    """The first reason `candidate` is not an acceptable restyle of `template`, or None."""
    text = clean(candidate)
    if not text:
        return Reject("empty")
    limit = shape_limit(template, rules)
    if len(text) > limit:
        return Reject("too_long", f"{len(text)}>{limit}")
    if len(_SENTENCE_END.findall(text)) > rules.max_sentences:
        return Reject("sentences")
    numbers = loose(text, allowed_numbers([template]), template)
    if numbers:
        return Reject("number", numbers[0])
    licensed = set(rules.names.findall(template)) | rules.safe_names
    for name in rules.names.findall(text):
        if name not in licensed:
            return Reject("name", name)
    if rules.dropped is not None:
        lost = sorted(rules.dropped(template, text))
        if lost:
            return Reject("claim", ",".join(lost))
    return None


__all__ = ["DEFAULT", "NAMES", "Reject", "RejectKind", "Rules", "clean", "problem", "shape_limit", "token_ceiling"]
