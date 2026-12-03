"""The learning loop's run ledger and model registry on MLflow (extra `[mlflow]`): DEPRECATED, a re-export.

The code moved to groundwork's `learn-kit` (`learn_kit.adapters.mlflow`, extra `[mlflow]`). Since
1.64.0 this package re-exports it, and importing it warns (`DeprecationWarning`); llm-ports 2.0
removes it. Import the groundwork package instead.

`MlflowRunLedger` and `MlflowModelRegistry` here are learn-kit's classes with one default changed:
`namespace="llm_ports"`. So every tag keeps its name (`llm_ports.kind`, `llm_ports.subject`,
`llm_ports.decision`, `ROW_TAG/000`..., `ROW_PARTS_TAG`, `llm_ports.model`, `llm_ports.run_ref`),
the backing run's artifact path stays `llm_ports` and the registry experiment `llm_ports.registry`:
a store this module wrote before 1.64.0 reads unchanged, and one it writes now reads through
learn-kit with `namespace="llm_ports"`. The behaviour, the never-raise outcomes and the tests are
learn-kit's (see `learn_kit.adapters.mlflow`). The values they return are learn-kit's types
(`Written`, `RowRead`, `LedgerRow`, `ModelVersion`, `VersionRead`), field for field the frozen
`llm_ports.learn` ones, so `llm_ports.learn.loop.run` and `testing.conformance` take them as before;
they are not instances of the `llm_ports.learn` classes.

It needs learn-kit installed beside this extra; learn-kit is a groundwork tag, not on PyPI, so no
extra here can require it (without it, the import fails naming the tag).

Rationale: ADR-0016.
"""

from __future__ import annotations

from llm_ports._extras import deprecated
from llm_ports.adapters.mlflow.ledger import MAX_ROW_JSON, ROW_PARTS_TAG, ROW_TAG, MlflowRunLedger
from llm_ports.adapters.mlflow.registry import MAX_MODEL_JSON, MlflowModelRegistry

deprecated(__name__, "learn_kit.adapters.mlflow")

__all__ = ["MAX_MODEL_JSON", "MAX_ROW_JSON", "ROW_PARTS_TAG", "ROW_TAG", "MlflowModelRegistry", "MlflowRunLedger"]
