"""An isotonic `Calibrator` on scikit-learn (extra `[sklearn]`): DEPRECATED, a re-export of `learn_kit.adapters.sklearn`.

The code moved to groundwork's `learn-kit` (`learn_kit.adapters.sklearn`, extra `[sklearn]`). Since
1.64.0 this module re-exports it: `MIN_PAIRS`, `IsotonicCalibrator` are learn-kit's objects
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

with moved("sklearn"):
    from learn_kit.adapters.sklearn import MIN_PAIRS, IsotonicCalibrator

deprecated(__name__, "learn_kit.adapters.sklearn")

__all__ = ["MIN_PAIRS", "IsotonicCalibrator"]
