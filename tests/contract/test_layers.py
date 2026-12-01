"""The layering contracts in `pyproject.toml` (`[tool.importlinter]`) hold, run on every pytest leg.

Layers bottom-up: ports < grounding | prompts | observability < call < evals | rag | provenance <
adapters | testing. Adapters do not import each other, and only adapters and testing import a
vendor library.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from importlinter.cli import lint_imports

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@contextmanager
def _logging_kept() -> Iterator[None]:
    """Restore every logger's `disabled` flag and the root's level and handlers on exit.

    The linter configures logging with `disable_existing_loggers`, which silences every logger
    created before it, so a later test's `caplog` read empty depending on test order.
    """
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    loggers = [lg for lg in logging.root.manager.loggerDict.values() if isinstance(lg, logging.Logger)]
    disabled = {lg: lg.disabled for lg in loggers}
    try:
        yield
    finally:
        root.setLevel(level)
        root.handlers[:] = handlers
        for lg, was in disabled.items():
            lg.disabled = was


def test_the_import_contracts_hold() -> None:
    with _logging_kept():
        code = lint_imports(config_filename=str(PYPROJECT), no_cache=True, no_logo=True)
    assert code == 0, "see the import-linter report above"
