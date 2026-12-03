"""Walk-forward hyperparameter search for a `Combiner` on Optuna (extra `[optuna]`): DEPRECATED, a re-export of `learn_kit.adapters.optuna`.

Since 1.64.0 every name here (`ABSTAIN_P`, `APPEND_RETRIES`, `MIN_TRAIN`, `Range`, `SqlJournal`,
`Tuned`, `Unavailable`, `dashboard_app`, `journal_storage`, `objective_brier`, `serve_dashboard`,
`tune`) IS learn-kit's object, documented there; install learn-kit with its `[optuna]` extra and
import `learn_kit.adapters.optuna`. What a re-export means here (learn-kit is a groundwork tag, not
on PyPI; the values are learn-kit's types, not `llm_ports` instances): the 1.64.0 CHANGELOG entry.
Rationale for the design: ADR-0015.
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
