"""The core needs no framework: `pip install llm-ports` imports with pydantic, jinja2 and pyyaml.

Every module outside `adapters` (and the `testing.langfuse` rig) is imported in a fresh
interpreter, which then reports every vendor module it loaded; there must be none. The `core-only`
CI job runs this file in an environment with no extra installed, and again with only `http`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_ports import _extras

VENDORS = (
    "claude_agent_sdk",
    "genai_prices",
    "gepa",
    "httpx",
    "httpx2",
    "langfuse",
    "lettucedetect",
    "mcp",
    "mcp_types",
    "numpy",
    "openai",
    "opentelemetry",
    "optuna",
    "optuna_dashboard",
    "pandas",
    "pluggy",
    "pydantic_ai",
    "pydantic_evals",
    "river",
    "scipy",
    "scoringrules",
    "sklearn",
    "sqlglot",
    "torch",
    "transformers",
    "venn_abers",
)
#: Modules that need an extra, by path prefix. The pytest plugin loads only inside pytest.
NEEDS_AN_EXTRA = ("llm_ports.adapters", "llm_ports.testing.langfuse", "llm_ports.testing.pytest_plugin")
#: Each adapter, the extra that installs it, and the vendor module its import needs first.
ADAPTERS = {
    "llm_ports.adapters.claude_agent_sdk": ("agent-sdk", "claude_agent_sdk"),
    "llm_ports.adapters.fastapi": ("serve", "fastapi"),
    "llm_ports.adapters.genai_prices": ("prices", "genai_prices"),
    "llm_ports.adapters.gepa": ("gepa", "gepa"),
    "llm_ports.adapters.http": ("http", "httpx"),
    "llm_ports.adapters.langfuse": ("langfuse", "langfuse"),
    "llm_ports.adapters.litellm_proxy.health": ("http", "httpx"),
    "llm_ports.adapters.litellm_proxy.routes": ("http", "httpx"),
    "llm_ports.adapters.mcp": ("mcp", "mcp"),
    "llm_ports.adapters.numpy_knn": ("knn", "numpy"),
    "llm_ports.adapters.otel": ("otel", "opentelemetry"),
    "llm_ports.adapters.pluggy": ("market", "pluggy"),
    "llm_ports.adapters.pydantic_ai": ("pydantic-ai", "pydantic_ai"),
    "llm_ports.adapters.pydantic_evals": ("evals", "pydantic_evals"),
    "llm_ports.adapters.rapidfuzz": ("fuzzy", "rapidfuzz"),
    "llm_ports.adapters.scoringrules": ("scoringrules", "scoringrules"),
    "llm_ports.adapters.sqlglot": ("sql", "sqlglot"),
    "llm_ports.testing.langfuse": ("langfuse", "httpx"),  # needs httpx at import, the SDK when built
}
#: Each re-export of learn-kit (DEPRECATED since 1.64.0) and the learn-kit extra its message names.
MOVED = {
    "llm_ports.adapters.mlflow": "mlflow",
    "llm_ports.adapters.optuna": "optuna",
    "llm_ports.adapters.river": "river",
    "llm_ports.adapters.sklearn": "sklearn",
    "llm_ports.adapters.venn_abers": "venn-abers",
}


def _package_dir() -> Path:
    spec = importlib.util.find_spec("llm_ports")
    assert spec is not None and spec.submodule_search_locations
    return Path(next(iter(spec.submodule_search_locations)))


def _core_modules() -> list[str]:
    """Every module of the package that needs no extra, read from the files, so nothing is imported."""
    root = _package_dir()
    names = []
    for path in sorted(root.rglob("*.py")):
        parts = ("llm_ports", *path.relative_to(root).with_suffix("").parts)
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if not name.startswith(NEEDS_AN_EXTRA):
            names.append(name)
    return names


CORE = _core_modules()


def _loaded_vendors(*modules: str) -> list[str]:
    """Import `modules` in a fresh interpreter and return the vendor modules it loaded."""
    script = (
        "import importlib, json, sys\n"
        f"for m in {list(modules)!r}: importlib.import_module(m)\n"
        f"print(json.dumps(sorted({{n.split('.')[0] for n in sys.modules}} & set({list(VENDORS)!r}))))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def test_the_walk_sees_the_core_layers_and_no_adapter() -> None:
    top = {m.split(".")[1] for m in CORE if "." in m}
    assert top >= {
        "call",
        "evals",
        "forecast",
        "grounding",
        "learn",
        "market",
        "observability",
        "ports",
        "prompts",
        "provenance",
        "rag",
        "testing",
    }
    assert not [m for m in CORE if m.startswith(NEEDS_AN_EXTRA)]


def test_the_core_loads_no_vendor_module() -> None:
    assert _loaded_vendors(*CORE) == []


def test_the_model_table_and_the_provider_registry_are_core() -> None:
    """Spec routing test 11: a core-only install imports the table and `build` with no vendor."""
    assert {"llm_ports.call.models", "llm_ports.call.providers", "llm_ports.ports._health"} <= set(CORE)
    assert _loaded_vendors("llm_ports.call.models", "llm_ports.call.providers") == []


@pytest.mark.skipif(not _installed("httpx"), reason="the `http` extra is not installed")
def test_the_http_adapters_load_httpx_and_nothing_else() -> None:
    assert _loaded_vendors("llm_ports.adapters.http") == ["httpx"]


def test_the_gateway_reader_needs_no_extra() -> None:
    # `adapters.litellm_proxy` reads header mappings; it must load with no vendor at all.
    assert _loaded_vendors("llm_ports.adapters.litellm_proxy") == []


@pytest.mark.parametrize("module", sorted(ADAPTERS))
def test_an_adapter_without_its_extra_names_the_install_line(module: str) -> None:
    extra, vendor = ADAPTERS[module]
    if _installed(vendor):
        pytest.skip(f"the `{extra}` extra is installed")
    out = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False)
    assert out.returncode != 0
    assert f"pip install 'llm-ports[{extra}]'" in out.stderr


@pytest.mark.parametrize("module", sorted(MOVED))
def test_a_re_export_without_learn_kit_names_the_groundwork_tag(module: str) -> None:
    if _installed("learn_kit"):
        pytest.skip("learn-kit is installed")
    out = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False)
    assert out.returncode != 0
    assert _extras.LEARN_KIT_TAG in out.stderr
    assert f"learn-kit[{MOVED[module]}]" in out.stderr


def test_moved_rewrites_only_a_missing_learn_kit() -> None:
    with pytest.raises(ModuleNotFoundError, match=r"^learn_kit is not installed; .*learn-kit\[sql\]") as info:
        with _extras.moved("sql"):
            raise ModuleNotFoundError("No module named 'learn_kit.x'", name="learn_kit.x")
    assert info.value.name == "learn_kit.x"
    assert isinstance(info.value.__cause__, ModuleNotFoundError)
    with pytest.raises(ModuleNotFoundError, match=r"^No module named 'sklearn'$"):
        with _extras.moved("sklearn"):
            raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")
    with pytest.raises(ModuleNotFoundError, match=r"^unnamed$"):
        with _extras.moved("sklearn"):
            raise ModuleNotFoundError("unnamed")


def test_extra_rewrites_a_missing_module_and_keeps_its_name_and_cause() -> None:
    with pytest.raises(ModuleNotFoundError, match=r"^nope_x is not installed; .*llm-ports\[sql\]") as info:
        with _extras.extra("sql"):
            import nope_x  # type: ignore[import-not-found]  # noqa: F401
    assert info.value.name == "nope_x"
    assert isinstance(info.value.__cause__, ModuleNotFoundError)


def test_extra_lets_any_other_error_through_unchanged() -> None:
    with pytest.raises(ValueError, match=r"^boom$"):
        with _extras.extra("sql"):
            raise ValueError("boom")
