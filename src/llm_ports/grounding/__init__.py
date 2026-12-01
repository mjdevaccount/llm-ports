"""Grounded prose: the number law (`numbers`), the slot grammar (`slots`), and the belt.

The package exports the shapes every grounded generator shares (`Problem`, the retry text, the
belt), `NumberLawGrounder`, and `Fact` / `FactBook`, the values a slot cites (`facts`).
`claims` lists the comparisons between those values that hold.
`numbers` and `slots` are read module-qualified: each has its own `loose` and `belt`.
"""

from llm_ports.grounding import claims, facts, numbers, slots
from llm_ports.grounding._belt import RETRY_PREFIX, Problem, allowed_numbers, belt, describe, loose, retry_message
from llm_ports.grounding._grounder import NumberLawGrounder
from llm_ports.grounding.facts import Fact, FactBook

__all__ = [
    "RETRY_PREFIX",
    "Fact",
    "FactBook",
    "NumberLawGrounder",
    "Problem",
    "allowed_numbers",
    "belt",
    "claims",
    "describe",
    "facts",
    "loose",
    "numbers",
    "retry_message",
    "slots",
]
