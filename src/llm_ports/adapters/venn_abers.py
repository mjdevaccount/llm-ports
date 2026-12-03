"""A small-n `Calibrator` on venn-abers (extra `[venn-abers]`): DEPRECATED, a re-export of `learn_kit.adapters.venn_abers`.

Since 1.64.0 every name here (`MIN_PAIRS`, `VennAbersCalibrator`) IS learn-kit's object, documented
there; install learn-kit with its `[venn-abers]` extra and import `learn_kit.adapters.venn_abers`.
What a re-export means here (learn-kit is a groundwork tag, not on PyPI; the values are learn-kit's
types, not `llm_ports` instances): the 1.64.0 CHANGELOG entry. Rationale for the design: ADR-0013.
"""

from __future__ import annotations

from llm_ports._extras import deprecated, moved

with moved("venn-abers"):
    from learn_kit.adapters.venn_abers import MIN_PAIRS, VennAbersCalibrator

deprecated(__name__, "learn_kit.adapters.venn_abers")

__all__ = ["MIN_PAIRS", "VennAbersCalibrator"]
