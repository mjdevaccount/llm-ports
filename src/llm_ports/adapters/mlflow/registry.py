"""`MlflowModelRegistry`: learn-kit's MLflow model registry under the `llm_ports` names (see the package docstring)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from llm_ports._extras import moved

with moved("mlflow"):
    from learn_kit.adapters import mlflow as _home

if TYPE_CHECKING:
    from mlflow import MlflowClient

#: The largest `model` JSON a registry version tag holds.
MAX_MODEL_JSON = _home.MAX_MODEL_JSON


class MlflowModelRegistry(_home.MlflowModelRegistry):
    """learn-kit's `MlflowModelRegistry`, writing and reading the `llm_ports.*` names by default."""

    def __init__(
        self, client: MlflowClient, *, registry_experiment: str | None = None, namespace: str = "llm_ports"
    ) -> None:
        """Register models through `client` (its registry URI), as learn-kit's registry does.

        Args:
            client: The caller's MLflow client.
            registry_experiment: The experiment holding the backing run of a version registered
                with no `artifact_uri`; None for `<namespace>.registry` (`llm_ports.registry`).
            namespace: The prefix of every tag and the backing run's artifact path; `llm_ports`
                keeps a registry written before 1.64.0 readable.
        """
        super().__init__(client, registry_experiment=registry_experiment, namespace=namespace)


__all__ = ["MAX_MODEL_JSON", "MlflowModelRegistry"]
