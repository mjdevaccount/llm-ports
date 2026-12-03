"""An online logit-pool `Combiner` on River (extra `[river]`): DEPRECATED, a re-export of `learn_kit.adapters.river`.

The code moved to groundwork's `learn-kit` (`learn_kit.adapters.river`, extra `[river]`). Since
1.64.0 this module re-exports it: `FEATURE_EPS`, `WARMUP`, `RiverLogitPool` are learn-kit's objects
(documented there), and importing this module warns (`DeprecationWarning`). llm-ports 2.0 removes
it. Import the groundwork package instead.

It needs learn-kit installed beside this extra; learn-kit is a groundwork tag, not on PyPI, so no
extra here can require it (without it, the import fails naming the tag). Its values (the
calibrators' maps, the tuner's scores) are learn-kit's and honesty-stats' types: field for field
the frozen `llm_ports.forecast` ones, but not instances of them (an `isinstance` check against an
`llm_ports.forecast` class is False).

Rationale: ADR-0013.
"""

from __future__ import annotations

from llm_ports._extras import deprecated, moved

with moved("river"):
    from learn_kit.adapters.river import FEATURE_EPS, WARMUP, RiverLogitPool

deprecated(__name__, "learn_kit.adapters.river")

__all__ = ["FEATURE_EPS", "WARMUP", "RiverLogitPool"]
