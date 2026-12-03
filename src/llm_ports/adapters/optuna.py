"""Walk-forward hyperparameter search for a `Combiner` on Optuna (extra `[optuna]`): DEPRECATED, a re-export of `learn_kit.adapters.optuna`.

The code moved to groundwork's `learn-kit` (`learn_kit.adapters.optuna`, extra `[optuna]`). Since
1.64.0 this module re-exports it: `ABSTAIN_P`, `APPEND_RETRIES`, `MIN_TRAIN`, `Range`, `SqlJournal`,
`Tuned`, `Unavailable`, `dashboard_app`, `journal_storage`, `objective_brier`, `serve_dashboard`,
`tune` are learn-kit's objects (documented there), and importing this module warns
(`DeprecationWarning`). llm-ports 2.0 removes it. Import the groundwork package instead.

It needs learn-kit installed beside this extra; learn-kit is a groundwork tag, not on PyPI, so no
extra here can require it (without it, the import fails naming the tag). Its values (the
calibrators' maps, the tuner's scores) are learn-kit's and honesty-stats' types: field for field
the frozen `llm_ports.forecast` ones, but not instances of them (an `isinstance` check against an
`llm_ports.forecast` class is False).

Rationale: ADR-0015.
"""

from __future__ import annotations

from llm_ports._extras import deprecated, moved

with moved("optuna"):
    from learn_kit.adapters.optuna import (
        ABSTAIN_P,
        APPEND_RETRIES,
        MIN_TRAIN,
        Range,
        SqlJournal,
        Tuned,
        Unavailable,
        dashboard_app,
        journal_storage,
        objective_brier,
        serve_dashboard,
        tune,
    )

deprecated(__name__, "learn_kit.adapters.optuna")

__all__ = [
    "ABSTAIN_P",
    "APPEND_RETRIES",
    "MIN_TRAIN",
    "Range",
    "SqlJournal",
    "Tuned",
    "Unavailable",
    "dashboard_app",
    "journal_storage",
    "objective_brier",
    "serve_dashboard",
    "tune",
]
