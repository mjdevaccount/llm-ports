"""The install line for a missing optional dependency, and the re-export of a moved module (internal).

Every module that imports a vendor library does so inside `with extra("<name>"):`. Without the
extra installed, the import fails with the line that fixes it rather than a bare module name.

A module whose code moved to a groundwork package (`learn-kit`) re-exports its new home inside
`with moved("<extra>"):` and then calls `deprecated(__name__, "<new home>")`: without the package
the import fails with where to get it, and with it every import warns once per process.
"""

from __future__ import annotations

import importlib
import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

#: `importlib`'s directory: an `import_module` call's frames sit there, never the importer's.
_IMPORTLIB = os.path.dirname(importlib.__file__)
#: The groundwork release a moved module re-exports; the dev group pins the same tag.
LEARN_KIT_TAG = "learn-kit-v0.4.0"


@contextmanager
def extra(name: str) -> Iterator[None]:
    """Re-raise a `ModuleNotFoundError` inside the block with the extra that installs the module.

    Args:
        name: The `llm-ports` extra that provides the block's imports, e.g. `"pydantic-ai"`.

    Raises:
        ModuleNotFoundError: The block's import failed. The message names the missing module and
            the install line; `name` and the cause are kept.
    """
    try:
        yield
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"{exc.name} is not installed; install it with `pip install 'llm-ports[{name}]'`", name=exc.name
        ) from exc


@contextmanager
def moved(name: str) -> Iterator[None]:
    """Re-raise a missing `learn_kit` inside the block with where learn-kit comes from.

    learn-kit is released as a groundwork tag, not to PyPI, so no `llm-ports` extra can require it.
    A module learn-kit itself needs (the fitting library) is left to learn-kit's own message, which
    names its extra.

    Args:
        name: The extra both packages give that module, e.g. `"sklearn"`.

    Raises:
        ModuleNotFoundError: `learn_kit` is not installed. The message names the groundwork tag and
            the extra; `name` and the cause are kept.
    """
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] != "learn_kit":
            raise
        raise ModuleNotFoundError(
            f"learn_kit is not installed; this module re-exports learn-kit, released at the groundwork tag "
            f"{LEARN_KIT_TAG} (https://github.com/mjdevaccount/groundwork, subdirectory packages/learn-kit): "
            f"install `learn-kit[{name}]` from there and import it directly",
            name=exc.name,
        ) from exc


def deprecated(module: str, home: str) -> None:
    """Warn the importer of `module` that it re-exports `home` and goes at llm-ports 2.0.

    Called at the top level of the re-exporting module, so the warning is attributed to the code
    that imported it: the import system's bootstrap frames are skipped by `warnings` itself, and
    `importlib`'s own files (`importlib.import_module`) by `skip_file_prefixes`.
    """
    warnings.warn(
        f"{module} is a re-export of {home} (learn-kit, tag {LEARN_KIT_TAG}); import it from there. "
        "llm-ports 2.0 removes this module.",
        DeprecationWarning,
        stacklevel=3,
        skip_file_prefixes=(_IMPORTLIB,),
    )


# Internal: the adapters import these by their path; they are no part of the public surface.
__all__: list[str] = []
