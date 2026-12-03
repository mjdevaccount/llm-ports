"""An online logit-pool `Combiner` on River (extra `[river]`): DEPRECATED, a re-export of `learn_kit.adapters.river`.

Since 1.64.0 every name here (`FEATURE_EPS`, `WARMUP`, `RiverLogitPool`) IS learn-kit's object,
documented there; install learn-kit with its `[river]` extra and import `learn_kit.adapters.river`.
What a re-export means here (learn-kit is a groundwork tag, not on PyPI; the values are learn-kit's
types, not `llm_ports` instances): the 1.64.0 CHANGELOG entry. Rationale for the design: ADR-0013.
"""

from __future__ import annotations

from llm_ports._extras import deprecated, moved

with moved("river"):
    from learn_kit.adapters.river import FEATURE_EPS, WARMUP, RiverLogitPool

deprecated(__name__, "learn_kit.adapters.river")

__all__ = ["FEATURE_EPS", "WARMUP", "RiverLogitPool"]
