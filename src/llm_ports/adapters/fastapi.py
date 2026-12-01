"""The server half of `adapters.http.HttpGrounder`: one `Grounder` served over HTTP (extra `[serve]`).

An entailment model can weigh hundreds of megabytes and take many seconds to load, so it often runs
in its own process, beside the one that calls it. `grounder_app` builds that process's FastAPI app:
the model loads in a thread at startup, and two routes answer.

    GET  /health   -> {status: ok|loading|failed, checker, model, loaded, error}; 503 unless ok, so
                      a container healthcheck can tell "starting" from "answering".
    POST /verdict  -> {supported, reason, score, checker} for one claim, the body
                      `adapters.http.grounder.payload` sends; 503 while loading, 422 on a bad body.

Serve it with any ASGI server (`uvicorn module:app`).

What fails silently here is a model that never finishes loading: `/health` stays `loading`, and
every client call gets a 503, which the client raises as `GrounderUnavailable`. The load's ending is
reported once through `on_event` (`grounder_loaded`, or `grounder_load_failed` with the error), and
a failed load is a `/health` verdict, never a dead process. Whether the caller records the 503 and
something watches that record is the consumer's to wire.

Invariants:
    - One inference at a time: calls into the grounder are serialized under one lock, because a
      model is not assumed re-entrant. Each runs in a worker thread, so the event loop keeps
      answering `/health`.
    - `/verdict` never guesses: with no grounder loaded it is a 503, never a verdict.
    - A grounder given at build time is served at once, and `loader` is not called.

Example:
    app = grounder_app(loader=LettuceDetectGrounder, model=MODEL, on_event=my_hook)
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from pydantic import BaseModel, Field

from llm_ports._extras import extra
from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import Chunk, Claim, Grounder

with extra("serve"):
    from fastapi import FastAPI, HTTPException

__all__ = ["ERROR_CHARS", "SpanIn", "VerdictIn", "VerdictOut", "grounder_app"]

#: The longest load error `/health` and `grounder_load_failed` carry.
ERROR_CHARS = 300


class SpanIn(BaseModel):
    """One cited span of a `/verdict` request."""

    id: str
    text: str
    title: str = ""


class VerdictIn(BaseModel):
    """A `/verdict` request: the claim and the spans it cites."""

    claim: str = Field(min_length=1)
    spans: list[SpanIn]


class VerdictOut(BaseModel):
    """A `/verdict` reply: the grounder's `GroundingVerdict`."""

    supported: bool
    reason: str
    score: float | None
    checker: str


def grounder_app(
    grounder: Grounder | None = None,
    *,
    loader: Callable[[], Grounder] | None = None,
    model: str | None = None,
    on_event: EventHook | None = None,
    title: str = "grounder",
) -> FastAPI:
    """Return a FastAPI app serving one `Grounder` on `/health` and `/verdict`.

    Args:
        grounder: A loaded grounder, served at once (a test, a cheap rule-based checker).
        loader: Builds the grounder; runs in a thread at startup when `grounder` is None.
        model: The model name `/health` reports; None when there is none to name.
        on_event: Receives `grounder_loaded` (`checker`) or `grounder_load_failed` (`error`);
            without one, the stdlib logger `llm_ports.adapters.fastapi`.
        title: The app's OpenAPI title.

    Returns:
        The app.

    Raises:
        ValueError: Neither `grounder` nor `loader` is given.
    """
    if grounder is None and loader is None:
        raise ValueError("grounder_app needs a grounder or a loader")
    emit = guarded_events(on_event, "llm_ports.adapters.fastapi")
    lock = threading.Lock()
    state: dict[str, Any] = {"grounder": grounder, "error": None}

    async def _load(build: Callable[[], Grounder]) -> None:
        try:
            state["grounder"] = await asyncio.to_thread(build)
            emit(logging.INFO, "grounder_loaded", {"checker": getattr(state["grounder"], "checker", None)})
        except Exception as exc:  # a failed load is a /health verdict, never a dead process
            state["error"] = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
            emit(logging.ERROR, "grounder_load_failed", {"error": state["error"]})

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_load(loader)) if state["grounder"] is None and loader is not None else None
        try:
            yield
        finally:
            if task is not None and not task.done():
                task.cancel()

    app = FastAPI(title=title, lifespan=lifespan)

    def _status() -> str:
        return "failed" if state["error"] else ("ok" if state["grounder"] is not None else "loading")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        g = state["grounder"]
        body = {
            "status": _status(),
            "checker": getattr(g, "checker", None),
            "model": model,
            "loaded": g is not None,
            "error": state["error"],
        }
        if body["status"] != "ok":
            raise HTTPException(503, body)
        return body

    @app.post("/verdict", response_model=VerdictOut)
    async def verdict(req: VerdictIn) -> VerdictOut:
        g: Grounder | None = state["grounder"]
        if g is None:
            raise HTTPException(503, {"status": _status(), "error": state["error"]})
        claim = Claim(req.claim, tuple(s.id for s in req.spans))
        spans = [Chunk(id=s.id, text=s.text, title=s.title) for s in req.spans]

        def _run() -> VerdictOut:
            with lock:  # one model, one inference at a time
                v = g.verdict(claim, spans)
            return VerdictOut(supported=v.supported, reason=v.reason, score=v.score, checker=v.checker)

        return await asyncio.to_thread(_run)

    return app
