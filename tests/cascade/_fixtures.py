"""Synthetic requests, rungs and handlers shared by the cascade tests."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from llm_ports.cascade import Answer, Coded, Handlers, Lifecycle, Rung
from llm_ports.ports import Generated


@dataclass(frozen=True)
class Ticket:
    """A support ticket to be sorted into a queue."""

    id: str
    text: str
    kind: str = "general"


def ticket_id(t: Ticket) -> str:
    return t.id


def ticket_kind(t: Ticket) -> str | None:
    return t.kind or None


@dataclass
class Model:
    """A scripted model rung: returns `reply` with `score`, and counts its calls."""

    reply: Generated[str]
    score: float | None = 0.99
    calls: int = 0
    seen: list[str] = field(default_factory=list[str])

    async def __call__(self, t: Ticket) -> Generated[str]:
        self.calls += 1
        self.seen.append(t.id)
        return self.reply

    def confidence(self, _t: Ticket, _res: Generated[str]) -> float | None:
        return self.score


def ok(value: str) -> Generated[str]:
    return Generated(value=value, outcome="ok")


def rung(name: str, model: Model, accept_at: float = 0.9, **kw: object) -> Rung[Ticket, str]:
    call: Callable[[Ticket], Awaitable[Generated[str]]] = model
    return Rung(name, call, model.confidence, accept_at, **kw)  # type: ignore[arg-type]  # kw are Rung's optional fields


def password_rule(t: Ticket) -> Answer[str] | None:
    """Route a password reset to the access queue; nothing else."""
    return Answer("access", None, "password reset") if "password" in t.text else None


def lifecycle(
    *handlers: Coded[Ticket, str], rungs: tuple[Rung[Ticket, str], ...] = (), **kw: object
) -> Lifecycle[Ticket, str]:
    return Lifecycle("tickets", ticket_id, handlers=Handlers(handlers), rungs=rungs, key=ticket_kind, **kw)  # type: ignore[arg-type]  # kw are Lifecycle's optional fields
