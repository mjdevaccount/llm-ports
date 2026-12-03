"""An isotonic `Calibrator` on scikit-learn (extra `[sklearn]`): DEPRECATED, a re-export of `learn_kit.adapters.sklearn`.

Since 1.64.0 every name here (`MIN_PAIRS`, `IsotonicCalibrator`) IS learn-kit's object, documented
there; install learn-kit with its `[sklearn]` extra and import `learn_kit.adapters.sklearn`. What a
re-export means here (learn-kit is a groundwork tag, not on PyPI; the values are learn-kit's types,
not `llm_ports` instances): the 1.64.0 CHANGELOG entry. Rationale for the design: ADR-0013.
"""

from __future__ import annotations

from llm_ports._extras import deprecated, moved

with moved("sklearn"):
    from learn_kit.adapters.sklearn import MIN_PAIRS, IsotonicCalibrator

deprecated(__name__, "learn_kit.adapters.sklearn")

__all__ = ["MIN_PAIRS", "IsotonicCalibrator"]
