"""Two questions a batch producer asks of every `Generated`: what it measured, and whose fault it was.

A producer that books token totals per item, or charges an item for a failed call, asks both of
every result. The answers depend only on the result's own fields, so they are written once here.

- `measured_tokens(res)` is `(input, output)` for a ledger column: both numbers only when
  `usage_v2.complete` (every request reported usage), otherwise `(None, None)`. A reply with no usage
  block is never booked as a free call.
- `strict_sum(a, b)` adds two such counts across calls and stays None once any part is unknown.
  `Usage.__add__` sums the requests of ONE call, where a request that reported nothing leaves the
  others' total standing; a batch total over calls must not quietly drop the unmeasured ones.
- `not_the_input(res)` is True when the outcome says nothing about the item that was sent: the
  switchboard refused (`gated`), the backend could not serve (`unavailable`, every kind under it),
  or the caller's own code raised (`failure.kind == "internal"`). A batch defers such an item
  uncharged instead of marking it failed.

Invariants:
    - Pure: no I/O, never raises on a `Generated`.
    - Unknown is never zero: `measured_tokens` returns None for an unmeasured side, and
      `strict_sum` keeps it None.

Rationale: ADR-0019.
"""

from __future__ import annotations

from typing import Any

from llm_ports.ports._types import Generated

#: Outcomes that are never the input's fault, whatever their failure kind.
NOT_THE_INPUT_OUTCOMES: frozenset[str] = frozenset({"gated", "unavailable"})


def measured_tokens(res: Generated[Any]) -> tuple[int | None, int | None]:
    """Return `(input, output)` when every request of the call reported usage, else `(None, None)`.

    A result with no `usage_v2` at all is unknown. Never 0 for unknown.
    """
    u = res.usage_v2
    if u is None or not u.complete:
        return None, None
    return u.input, u.output


def strict_sum(a: int | None, b: int | None) -> int | None:
    """Add two counts across calls; None (unknown) once either is None."""
    return None if a is None or b is None else a + b


def not_the_input(res: Generated[Any]) -> bool:
    """Return True when the outcome blames the backend, the switchboard or the caller's code, not the item."""
    if res.outcome in NOT_THE_INPUT_OUTCOMES:
        return True
    return res.failure is not None and res.failure.kind == "internal"


__all__ = ["NOT_THE_INPUT_OUTCOMES", "measured_tokens", "not_the_input", "strict_sum"]
