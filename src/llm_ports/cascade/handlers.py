"""Coded handlers: answers that need no model, each registered with the confidence it claims.

- `Coded`: one handler (a function of the request) with its `declared` confidence and its state
  (`active` answers; `shadow` is recorded beside the lifecycle and never answers).
- `Handlers`: the ordered registry. Names are unique; a state change returns a new registry.
- `TableRule`: a rule held as data (`{key: {"value", "confidence", "n"}}`), the shape `distill`
  writes and a model registry stores, read over a feature key the consumer computes.
- `StoredAnswers`: answer from labels already in an `ExampleStore` (an exact cache keyed by the
  same feature key). An unreadable store is `CouldNotLook`, never "no answer" and never an answer.
- `load_rule`: build a `TableRule` handler from the version a registry alias points at. An
  unreadable registry gives a handler that cannot look on every request.

A handler's effective confidence is the LOWER of its declared confidence and the answer's own;
a non-finite answer confidence is unknown, and unknown never clears a bar.

Invariants:
    - `look` never raises: a handler that raises, or returns something that is not a `Looked`,
      is `CouldNotLook` naming the exception type or the returned type.
    - Constructing a `Coded` or a `Handlers` with a malformed declaration raises `ValueError`:
      that is a programming error, caught at import, not a request's outcome.

Rationale: ADR-0060.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

from llm_ports.cascade._guard import guarded
from llm_ports.cascade._types import Answer, CouldNotLook, HandlerState, Looked
from llm_ports.learn import ExampleStore, ModelRegistry, Source, VersionRead

#: What a coded handler is: a function of the request, synchronous or async.
type HandlerFn[Req, T] = Callable[[Req], Looked[T] | Awaitable[Looked[T]]]
#: A label value as an `Example` holds it.
type Label = str | float
_REASON_MAX = 200


@dataclass(frozen=True)
class Coded[Req, T]:
    """One coded handler and the confidence it claims.

    Attributes:
        name: Unique within its registry.
        answer: The handler: an `Answer`, `CouldNotLook`, or None when it does not apply.
        declared: The probability its answers are right, as measured (a promotion's held-out
            lower bound, a calibration). In `(0, 1]`.
        state: `active` or `shadow`.

    Raises:
        ValueError: An empty name, a `declared` outside `(0, 1]`, or an unknown state.
    """

    name: str
    answer: HandlerFn[Req, T]
    declared: float
    state: HandlerState = "active"

    def __post_init__(self) -> None:
        """Refuse a declaration that could not be read."""
        if not self.name:
            raise ValueError("a coded handler needs a name")
        if not (isinstance(self.declared, int | float) and 0.0 < self.declared <= 1.0):
            raise ValueError(f"{self.name}: declared confidence must be in (0, 1], not {self.declared!r}")
        if self.state not in ("active", "shadow"):
            raise ValueError(f"{self.name}: state must be active or shadow, not {self.state!r}")

    def confidence(self, answer: Answer[T]) -> float | None:
        """Return the confidence the lifecycle reads for `answer`: the lower of answer and declared.

        Returns:
            A probability, or None when the answer's own confidence is not a finite number.
        """
        own = answer.confidence
        if own is None:
            return float(self.declared)
        if isinstance(own, bool) or not isinstance(own, int | float) or not math.isfinite(own):
            return None
        return min(float(own), float(self.declared))


async def look[Req, T](handler: Coded[Req, T], request: Req) -> Looked[T]:
    """Ask one handler about one request. Never raises.

    Returns:
        The handler's `Answer` or None, or `CouldNotLook` when it raised or returned anything else.
    """
    try:
        got: Any = handler.answer(request)
        if inspect.isawaitable(got):
            got = await got
    except Exception as exc:  # a handler's crash is a failed look, never the request's outcome
        return CouldNotLook(f"{type(exc).__name__}: {exc}"[:_REASON_MAX])
    if got is None or isinstance(got, Answer | CouldNotLook):
        return cast(Looked[T], got)
    return CouldNotLook(f"returned {type(got).__name__}, not an Answer")


class Handlers[Req, T]:
    """An ordered registry of coded handlers; the active ones are asked in order.

    Raises:
        ValueError: Two handlers share a name.
    """

    def __init__(self, handlers: Iterable[Coded[Req, T]] = ()) -> None:
        """Register `handlers`, in the order they are asked."""
        self.all: tuple[Coded[Req, T], ...] = tuple(handlers)
        names = [h.name for h in self.all]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate handler names: {dupes}")

    @property
    def active(self) -> tuple[Coded[Req, T], ...]:
        """The handlers that may answer, in order."""
        return tuple(h for h in self.all if h.state == "active")

    @property
    def shadow(self) -> tuple[Coded[Req, T], ...]:
        """The handlers recorded beside the lifecycle, never answering."""
        return tuple(h for h in self.all if h.state == "shadow")

    def add(self, handler: Coded[Req, T]) -> Handlers[Req, T]:
        """Return a registry with `handler` appended."""
        return Handlers((*self.all, handler))

    def with_state(self, name: str, state: HandlerState) -> Handlers[Req, T]:
        """Return a registry with handler `name` moved to `state`.

        Raises:
            KeyError: No handler is called `name`.
        """
        if name not in {h.name for h in self.all}:
            raise KeyError(name)
        return Handlers(replace(h, state=state) if h.name == name else h for h in self.all)


def _label(value: object) -> bool:
    """True when `value` is a label an `Example` can hold (a string or a number, not a bool)."""
    return isinstance(value, str | int | float) and not isinstance(value, bool)


@dataclass(frozen=True)
class TableRule[Req]:
    """A rule held as data: a feature key of the request mapped to one answer.

    Attributes:
        key: The request's feature key; None when the request has none (the rule does not apply).
        rules: `{key: {"value": label, "confidence": p, "n": cases}}`; `confidence` and `n` may be
            absent (then the handler's declared confidence alone is read).
    """

    key: Callable[[Req], str | None]
    rules: Mapping[str, Mapping[str, Any]]

    def __call__(self, request: Req) -> Looked[Label]:
        """Return the rule's answer for `request`, None when no rule covers its key."""
        k = self.key(request)
        if k is None or k not in self.rules:
            return None
        entry = self.rules[k]
        value = entry.get("value") if isinstance(entry, Mapping) else None
        if not _label(value):
            return CouldNotLook(f"rule {k!r} holds no label")
        conf = entry.get("confidence")
        number = float(conf) if isinstance(conf, int | float) and not isinstance(conf, bool) else None
        return Answer(cast(Label, value), number, f"rule {k}")


@dataclass(frozen=True)
class StoredAnswers[Req]:
    """Answer from labels a store already holds for the request's feature key (an exact cache).

    Attributes:
        store: Where the labels are.
        topic: The topic they are under.
        key: The request's feature key; matched against each example's `ref["key"]` only. An
            example with no key never matches: its subject is a request id, never a key.
        sources: Which label sources count; a model's own past answer is not one by default.
    """

    store: ExampleStore
    topic: str
    key: Callable[[Req], str | None]
    sources: tuple[Source, ...] = ("outcome", "human")

    async def __call__(self, request: Req) -> Looked[Label]:
        """Return the key's label when every trusted label agrees; None when there is none.

        Returns:
            `CouldNotLook` when the store could not be read. None when the key has no trusted
            label, or its labels disagree (a conflict is not a confident answer).
        """
        k = self.key(request)
        if k is None:
            return None
        got = await self.store.examples([self.topic])
        if not got.ok:
            return CouldNotLook(f"store: {got.reason}")
        hits = [e for e in got.examples if e.ref.get("key") == k and e.source in self.sources]
        if not hits or len({e.value for e in hits}) > 1:
            return None
        sources = sorted({e.source for e in hits})
        return Answer(hits[0].value, None, f"{len(hits)} stored {'/'.join(sources)} label(s) agree")


def _cannot(reason: str) -> Callable[[object], Looked[Label]]:
    def answer(_request: object) -> Looked[Label]:
        return CouldNotLook(reason)

    return answer


def _declines(_request: object) -> Looked[Label]:
    return None


async def load_rule[Req](
    registry: ModelRegistry,
    name: str,
    *,
    alias: str,
    key: Callable[[Req], str | None],
    declared: float,
    state: HandlerState = "active",
) -> Coded[Req, Label]:
    """Return a `TableRule` handler for the version `alias` of `name` points at.

    Args:
        registry: The model registry.
        name: The registered rule's name.
        alias: `active` for the promoted rule, `shadow` for the candidate.
        key: The request's feature key.
        declared: The handler's declared confidence.
        state: The handler's state.

    Returns:
        A handler named `name@<version>`, or `name@<alias>` when there is no version: one that
        declines every request when the alias points nowhere, and one that cannot look on every
        request when the registry could not be read or the version holds no `rules` mapping.
        Never raises for a registry failure.
    """
    got = await guarded(lambda: registry.by_alias(name, alias), lambda why: VersionRead(None, "unavailable", why))
    if not got.ok:
        return Coded(f"{name}@{alias}", _cannot(f"registry: {got.reason}"), declared, state)
    if got.version is None:
        return Coded(f"{name}@{alias}", _declines, declared, state)
    rules = got.version.model.get("rules")
    label = f"{name}@{got.version.version}"
    if not isinstance(rules, Mapping):
        return Coded(label, _cannot(f"{label} holds no rules mapping"), declared, state)
    return Coded(label, TableRule(key, cast(Mapping[str, Mapping[str, Any]], rules)), declared, state)


__all__ = ["Coded", "HandlerFn", "Handlers", "Label", "StoredAnswers", "TableRule", "load_rule", "look"]
