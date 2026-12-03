"""`MlflowRunLedger`: learn-kit's MLflow run ledger under the `llm_ports` tag names (see the package docstring)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from llm_ports._extras import moved

with moved("mlflow"):
    from learn_kit.adapters import mlflow as _home

if TYPE_CHECKING:
    from collections.abc import Callable

    from mlflow import MlflowClient

#: The namespace this module's tags keep (learn-kit's own default is `learn_kit`).
_NAMESPACE = "llm_ports"
#: The run-tag prefix of a row's JSON parts (`llm_ports.row/000`, ...).
ROW_TAG = f"{_NAMESPACE}.row"
#: The run tag holding how many parts the row has; written after them.
ROW_PARTS_TAG = f"{_NAMESPACE}.row.parts"
#: The largest row JSON a run holds.
MAX_ROW_JSON = _home.MAX_ROW_JSON


class MlflowRunLedger(_home.MlflowRunLedger):
    """learn-kit's `MlflowRunLedger`, writing and reading the `llm_ports.*` tags by default."""

    def __init__(
        self,
        client: MlflowClient,
        *,
        prefix: str = "",
        artifact_location: str | None = None,
        clock: Callable[[], float] = time.time,
        namespace: str = _NAMESPACE,
    ) -> None:
        """Record runs through `client`, as `learn_kit.adapters.mlflow.MlflowRunLedger` does.

        Args:
            client: The caller's MLflow client.
            prefix: Prepended to a kind to name its experiment.
            artifact_location: Where a new experiment's artifacts go; None for the server's default.
            clock: Wall-clock seconds, for each run's start time; injectable for tests.
            namespace: The prefix of every tag; `llm_ports` keeps a store written before 1.64.0
                readable.
        """
        super().__init__(client, prefix=prefix, artifact_location=artifact_location, clock=clock, namespace=namespace)


__all__ = ["MAX_ROW_JSON", "ROW_PARTS_TAG", "ROW_TAG", "MlflowRunLedger"]
