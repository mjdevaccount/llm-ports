"""A roster: plain coroutine functions declared once, served as `ports.Tool`s, every call reported.

A tool-using assistant usually has its tools as ordinary coroutine functions returning data. A
`ToolSpec` names one with its description and its arguments' schema; a `Roster` turns a list of them
into `Tool`s any runtime serves (the `Chat` port, `adapters.mcp`, `adapters.claude_agent_sdk`),
encodes each answer as JSON, and reports every call once as a `RosterCall`.

`call.tools.run_tool` reports a call as the runtime saw it (the output, its cut). A `RosterCall`
reports it as the function saw it, including a call cancelled before any output existed.

Invariants:
    - Every call is reported exactly once, before its answer or its error leaves the roster: one
      that raised, one that was cancelled (a timeout, a closed stream) and one that named no tool
      included. A report hook that raises is logged and ignored.
    - A served tool never raises for a failed function: the model reads `{"error": ...}` in an
      `is_error` output. Only cancellation propagates.
    - Names are unique in a roster. The functions are looked up at call time, so replacing an entry
      of `Roster.fns` reaches every runtime.
    - The answer is not cut here: the budget is the runtime's (`tool_output_chars`).

Rationale: ADR-0089.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from llm_ports.observability import guarded_events, hook_failed
from llm_ports.ports import Tool, ToolOutput

#: A tool's function: a coroutine function taking the arguments by name, returning JSON-able data.
ToolFn = Callable[..., Awaitable[Any]]
_ERROR_CHARS = 120
_LOGGER = "llm_ports.roster"


class UnknownTool(LookupError):
    """A call named a tool the roster does not have. Its own type: a tool raising `KeyError` is not unknown."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One declared tool.

    Attributes:
        fn: The coroutine function to call; its `__name__` is the tool's name unless `name` is set.
        description: When and why to call it, for the model.
        properties: The arguments' JSON Schema properties, by argument name.
        required: The arguments a call must give.
        timeout_s: The most one call may take; None takes the roster's.
        name: The tool's name; empty takes the function's.

    Raises:
        ValueError: `name` is empty and the function has none.
    """

    fn: ToolFn
    description: str
    properties: Mapping[str, Mapping[str, Any]]
    required: Sequence[str] = ()
    timeout_s: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", getattr(self.fn, "__name__", ""))
        if not self.name:
            raise ValueError("a tool needs a name: the function has no __name__ and none was given")

    @property
    def parameters(self) -> dict[str, Any]:
        """The arguments' JSON Schema, of type `object`."""
        return {"type": "object", "properties": dict(self.properties), "required": list(self.required)}

    @property
    def function_schema(self) -> dict[str, Any]:
        """The tool in the chat-completions `tools` shape, for a consumer that lists or posts it itself."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


@dataclass(frozen=True, slots=True)
class RosterCall:
    """One call of a roster's tool, as the function saw it.

    Attributes:
        roster: The roster's name.
        tool: The tool's name, as the call gave it.
        ok: True when the function returned.
        duration_s: How long the function ran; 0 when it never ran.
        error: What went wrong, in one short line; on an ok call, what `note` said of the answer.
        via: The runtime or transport the tools were projected for; None when not named.
    """

    roster: str
    tool: str
    ok: bool
    duration_s: float
    error: str | None
    via: str | None


#: The per-call report: a ledger line, a metric. Called once per call; never awaited.
RosterHook = Callable[[RosterCall], None]


def error_of(answer: Any) -> str | None:
    """Return the `error` a mapping answer carries, in one short line, else None. The default `note`. Pure."""
    err = answer.get("error") if isinstance(answer, Mapping) else None
    return str(err)[:_ERROR_CHARS] if err else None


class Roster:
    """A declared list of tools, dispatched and reported as one.

    Attributes:
        name: The roster's name, on every `RosterCall`.
        specs: The declared tools, in order.
        fns: The live name to function map; a test may replace an entry.
    """

    name: str
    specs: tuple[ToolSpec, ...]
    fns: dict[str, ToolFn]

    def __init__(
        self,
        name: str,
        specs: Iterable[ToolSpec],
        *,
        timeout_s: float = 30.0,
        on_call: RosterHook | None = None,
        note: Callable[[Any], str | None] = error_of,
    ) -> None:
        """Declare a roster.

        Args:
            name: The roster's name.
            specs: The tools, in the order they are served.
            timeout_s: A call's bound where the tool sets none.
            on_call: Receives every call once; None reports nowhere.
            note: Reads a returned answer for something worth reporting on an ok call (an error the
                function answered instead of raising, a partial answer); None for nothing.

        Raises:
            ValueError: Two tools share a name.
        """
        self.name = name
        self.specs = tuple(specs)
        self.fns = {s.name: s.fn for s in self.specs}
        if len(self.fns) != len(self.specs):
            names = [s.name for s in self.specs]
            raise ValueError(f"roster {name!r} declares twice: {sorted({n for n in names if names.count(n) > 1})}")
        self._timeout_s = timeout_s
        self._on_call = on_call
        self._note = note

    def _report(self, tool: str, duration_s: float, error: str | None, via: str | None, *, ok: bool) -> None:
        if self._on_call is None:
            return
        try:
            self._on_call(RosterCall(self.name, tool, ok, duration_s, error, via))
        except Exception as exc:
            hook_failed(guarded_events(None, _LOGGER), "on_call", exc)

    def _noted(self, answer: Any) -> str | None:
        try:
            return self._note(answer)
        except Exception as exc:
            hook_failed(guarded_events(None, _LOGGER), "note", exc)
            return None

    async def call(self, name: str, args: Mapping[str, Any] | None = None, *, via: str | None = None) -> Any:
        """Call one tool and return its answer as the function gave it, reported first.

        Args:
            name: The tool's name.
            args: The call's arguments, by name; None is no arguments.
            via: The transport's name, for the report.

        Raises:
            UnknownTool: The roster has no tool of that name.
            Exception: Whatever the function raised.
        """
        fn = self.fns.get(name)
        if fn is None:
            self._report(name, 0.0, "unknown tool", via, ok=False)
            raise UnknownTool(name)
        started = time.perf_counter()
        try:
            out = await fn(**(args or {}))
        except BaseException as exc:  # cancellation too: a timed-out call is still reported
            self._report(
                name, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"[:_ERROR_CHARS], via, ok=False
            )
            raise
        self._report(name, time.perf_counter() - started, self._noted(out), via, ok=True)
        return out

    async def answer(
        self, name: str, args: Mapping[str, Any] | None = None, *, via: str | None = None
    ) -> tuple[str, bool]:
        """Call one tool and return `(JSON text, is_error)`, uncut.

        Never raises; only cancellation propagates. A failure, an unknown tool included, is
        `{"error": ...}`.
        """
        try:
            return json.dumps(await self.call(name, args, via=via), default=str), False
        except UnknownTool:
            return json.dumps({"error": f"unknown tool: {name}"}), True
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True

    def tools(self, *, via: str | None = None, withheld: Collection[str] = ()) -> tuple[Tool, ...]:
        """Return the roster as `Tool`s, in order, minus `withheld`. Every output is untrusted data.

        Args:
            via: The transport's name, for the report of every call made through these tools.
            withheld: Names not to serve.
        """
        return tuple(
            Tool(
                name=s.name,
                description=s.description,
                parameters=s.parameters,
                handler=self._handler(s.name, via),
                timeout_s=self._timeout_s if s.timeout_s is None else s.timeout_s,
            )
            for s in self.specs
            if s.name not in withheld
        )

    def _handler(self, name: str, via: str | None) -> Callable[[Mapping[str, Any]], Awaitable[ToolOutput]]:
        async def run(args: Mapping[str, Any]) -> ToolOutput:
            content, is_error = await self.answer(name, args, via=via)
            return ToolOutput(content, is_error=is_error)

        return run


__all__ = ["Roster", "RosterCall", "RosterHook", "ToolFn", "ToolSpec", "UnknownTool", "error_of"]
