"""The fitting adapters are re-exports of learn-kit: every name is learn-kit's object, and importing warns.

Their behaviour is learn-kit's and is tested there (groundwork `packages/learn-kit`); what this
package still owes is that each old import path resolves to the same objects, and that it says, once,
where they went. The MLflow re-export keeps its own suite (`test_mlflow.py`): it changes a default.
"""

from __future__ import annotations

import contextlib
import importlib
import subprocess
import sys

import pytest

pytest.importorskip("learn_kit")

from llm_ports import _extras

#: Each re-export, its home, and the vendor module the home needs first.
MOVED = {
    "llm_ports.adapters.optuna": ("learn_kit.adapters.optuna", "optuna"),
    "llm_ports.adapters.river": ("learn_kit.adapters.river", "river"),
    "llm_ports.adapters.sklearn": ("learn_kit.adapters.sklearn", "sklearn"),
    "llm_ports.adapters.venn_abers": ("learn_kit.adapters.venn_abers", "venn_abers"),
}


def _fresh(code: str, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, *flags, "-c", code], capture_output=True, text=True, check=False)


@pytest.mark.parametrize("module", sorted(MOVED))
def test_every_name_is_learn_kits_object(module: str) -> None:
    home, vendor = MOVED[module]
    pytest.importorskip(vendor)
    cached = module in sys.modules  # a cached module cannot warn again; the fresh-interpreter test covers it
    with contextlib.nullcontext() if cached else pytest.warns(DeprecationWarning):
        shim = importlib.import_module(module)
    real = importlib.import_module(home)
    assert shim.__all__, module
    for name in shim.__all__:
        assert getattr(shim, name) is getattr(real, name), f"{module}.{name}"
    assert set(shim.__all__) <= set(real.__all__)


@pytest.mark.parametrize("module", [*sorted(MOVED), "llm_ports.adapters.mlflow"])
def test_the_import_warns_the_importer_naming_the_new_home(module: str) -> None:
    vendor = MOVED[module][1] if module in MOVED else "mlflow"
    pytest.importorskip(vendor)
    for code in (f"import {module}", f"import importlib; importlib.import_module({module!r})"):
        loud = _fresh(code, "-W", "error::DeprecationWarning:__main__")
        assert loud.returncode != 0, f"{code}: no warning attributed to its importer"
        assert "DeprecationWarning" in loud.stderr and _extras.LEARN_KIT_TAG in loud.stderr
        assert "learn_kit.adapters." in loud.stderr and "llm-ports 2.0 removes this module" in loud.stderr
        quiet = _fresh(code, "-W", "error::DeprecationWarning:llm_ports")
        assert quiet.returncode == 0, quiet.stderr  # attributed to the importer, never to llm-ports itself
