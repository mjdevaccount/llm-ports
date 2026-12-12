"""Assistants by id: which ones a process offers, which answers a request, and how each one is.

A consumer often offers more than one assistant on one screen: a hosted model, a local one, one
with its own tools. `Assistants` holds them under their ids with a declared default, finds the one
for a request, and reads every one's state for a health page.

Invariants:
    - Ids are unique and the default is one of them; both are checked when it is built.
    - `pick` never falls back: an unknown id is None, so a request for one assistant is never
      answered by another without the caller deciding it.
    - `health` never raises and is bounded: the assistants are asked at the same time, and one that
      raises or does not answer in time is reported unavailable with the reason; the others stand.

Rationale: ADR-0090.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Assistant(Protocol):
    """What `Assistants` needs of one: an id, and a description of its current state."""

    @property
    def id(self) -> str:
        """The id a request names it by."""
        ...

    async def describe(self) -> Mapping[str, Any]:
        """Return its state for a reader: `available` (bool) and whatever else the consumer shows."""
        ...


class Assistants[A: Assistant](Mapping[str, A]):
    """The assistants a process offers, by id, in the order given.

    Args:
        items: The assistants.
        default: The id a request that names none gets.

    Raises:
        ValueError: Two share an id, or `default` is not among them.
    """

    __slots__ = ("_default", "_items")

    def __init__(self, items: Iterable[A], *, default: str) -> None:
        self._items: dict[str, A] = {}
        for item in items:
            if item.id in self._items:
                raise ValueError(f"two assistants have the id {item.id!r}")
            self._items[item.id] = item
        if default not in self._items:
            raise ValueError(f"the default assistant {default!r} is not one of {sorted(self._items)}")
        self._default = default

    def __getitem__(self, key: str) -> A:
        """Return the assistant with that id."""
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate the ids, in order."""
        return iter(self._items)

    def __len__(self) -> int:
        """Return how many there are."""
        return len(self._items)

    @property
    def default(self) -> A:
        """The assistant a request that names none gets."""
        return self._items[self._default]

    def pick(self, key: str | None) -> A | None:
        """Return the assistant `key` names, the default for None or an empty id, None for an unknown one."""
        return self._items.get(key or self._default)

    def able(self, can: Callable[[A], bool], *, prefer: A | None = None) -> A | None:
        """Return the first assistant that `can`, trying `prefer` first; None when none does."""
        candidates = ([] if prefer is None else [prefer]) + list(self._items.values())
        return next((a for a in candidates if can(a)), None)

    async def health(self, *, timeout_s: float = 10.0) -> tuple[Mapping[str, Any], ...]:
        """Ask every assistant to describe itself, at the same time. Never raises.

        Args:
            timeout_s: The most one description may take.

        Returns:
            One description per assistant, in order. One that raised or ran out of time is
            `{"id", "available": False, "reason"}`, the reason naming the exception's type only.
        """
        return tuple(await asyncio.gather(*(self._described(a, timeout_s) for a in self._items.values())))

    @staticmethod
    async def _described(item: Assistant, timeout_s: float) -> Mapping[str, Any]:
        try:
            async with asyncio.timeout(timeout_s):
                return await item.describe()
        except TimeoutError:
            reason = f"describe ran past {timeout_s:g} s"
        except Exception as exc:
            reason = f"describe raised {type(exc).__name__}"
        return {"id": item.id, "available": False, "reason": reason}


__all__ = ["Assistant", "Assistants"]
