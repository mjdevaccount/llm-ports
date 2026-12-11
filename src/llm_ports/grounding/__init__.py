"""Grounded prose: the number law (`numbers`), the slot grammar (`slots`), and the belt.

The package exports the shapes every grounded generator shares (`Problem`, the retry text, the
belt), `NumberLawGrounder`, and `Fact` / `FactBook`, the values a slot cites (`facts`).
`claims` lists the comparisons between those values that hold. `quotes` keeps an extracted item
only when its quote is in the source and its value is in the quote. `restyle` holds a rephrased
line to the line it rephrases.
`numbers` and `slots` are read module-qualified: each has its own `loose` and `belt`.
"""

from llm_ports.grounding import claims, facts, numbers, quotes, restyle, slots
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
    "quotes",
    "restyle",
    "retry_message",
    "slots",
]
