"""One read of a `learn` store, registry or ledger that broke its never-raise contract.

Invariants:
    - `guarded` never raises: an exception becomes the caller's own "could not be read" value.

Rationale: ADR-0060.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable


async def guarded[R](call: Callable[[], Awaitable[R]], failed: Callable[[str], R]) -> R:
    """Await `call()`; when it raises, return `failed(<one line naming the exception>)` instead."""
    try:
        return await call()
    except Exception as exc:  # a store that raised could not be read; it is not an answer
        return failed(f"raised {type(exc).__name__}: {exc}"[:500])


__all__: list[str] = []  # an internal helper: no surface
