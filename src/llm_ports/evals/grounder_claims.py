"""A `Grounder` as a claim-level judge: an entailment checker rules the claims code could not settle.

`claim_judge.grade` asks a `ClaimJudge` about each claim code could not settle. A model judge is one
kind; an entailment checker behind the `Grounder` port (an encoder such as LettuceDetect, a rule set
such as the number law) is another, and a different model family errs differently from the model
that wrote the reply. `GrounderClaimJudge` adapts one to the other, so the same decomposition,
pre-match and case rule (ADR-0029) grade a checker and a model on the same claims.

What a grounder can say is narrower than the four labels, and the adapter says only that:

- A `grounding` question is answered `supported` (the facts entail the claim) or `not_in_input`.
  A grounder cannot tell `derived` from `supported` or see a contradiction, so it never answers them.
- A `contradiction` question (a `classify` value, a stated absence) abstains: "the facts do not
  entail this class" is not "a fact contradicts it", and failing a case on it would rule on a
  question the checker was never asked.
- No facts abstains: a claim checked against nothing is not evidence either way.
- `GrounderUnavailable`, or any other error, is the claim's `could_not_run`. Never a guessed label.

The grounder is called in a worker thread (`asyncio.to_thread`), because the port is synchronous
and an HTTP client or a model forward pass blocks.

Invariants:
    - Never raises.
    - Never answers `derived` or `contradicted`.
    - The verdict's `checker` is the grounder's (`GroundingVerdict.checker`), else the name given.

Rationale: ADR-0061.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence

from llm_ports.evals.claim_judge import Ask, ClaimVerdict
from llm_ports.evals.claims import ClaimLabel, Fact
from llm_ports.ports import Chunk, Claim, Grounder

#: Characters of the grounder's reason a verdict keeps.
REASON_CHARS = 160
#: The reason a `contradiction` question abstains with.
NO_CONTRADICTION = "abstained: a grounder cannot rule a contradiction"
#: The reason a claim with no facts abstains with.
NO_FACTS = "abstained: no facts to check against"

#: How one asked claim becomes the text the grounder checks.
ClaimText = Callable[[Ask], str]


def value_text(ask: Ask) -> str:
    """Return the claim's value as written: a prose sentence reads as itself."""
    return ask.value


class GrounderClaimJudge:
    """A `ClaimJudge` over a `Grounder`, one claim per call, every fact as a span.

    Args:
        grounder: The checker.
        name: The checker's name when its verdict names none.
        text_of: How an asked claim becomes the checked text; the value as written by default. A
            consumer whose claims are structured fields may render `path: value` instead.
    """

    def __init__(self, grounder: Grounder, *, name: str = "grounder", text_of: ClaimText = value_text) -> None:
        self._grounder = grounder
        self._name = name
        self._text_of = text_of

    async def judge_claim(self, ask: Ask, facts: Sequence[Fact], *, context: str = "") -> ClaimVerdict:
        """Return the checker's verdict on `ask` against `facts`.

        `context` is not read: a checker has no field contract. Never raises.
        """
        if ask.question == "contradiction":
            return ClaimVerdict(ask.path, None, "abstained", self._name, ask.material, NO_CONTRADICTION)
        if not facts:
            return ClaimVerdict(ask.path, None, "abstained", self._name, ask.material, NO_FACTS)
        spans = [Chunk(id=f.id, text=f.text) for f in facts]
        claim = Claim(self._text_of(ask), tuple(f.id for f in facts))
        try:
            v = await asyncio.to_thread(self._grounder.verdict, claim, spans)
        except Exception as exc:  # GrounderUnavailable or a broken checker: the claim's could_not_run
            why = f"{type(exc).__name__}: {exc}"[:REASON_CHARS]
            return ClaimVerdict(ask.path, None, "could_not_run", self._name, ask.material, why)
        checker = v.checker or self._name
        score = "" if v.score is None else f" (score {v.score:.3f})"
        why = f"{v.reason}{score}"[:REASON_CHARS]
        label: ClaimLabel = "supported" if v.supported else "not_in_input"
        return ClaimVerdict(ask.path, label, "judged", checker, ask.material, why)


__all__ = ["NO_CONTRADICTION", "NO_FACTS", "REASON_CHARS", "ClaimText", "GrounderClaimJudge", "value_text"]
