---
status: accepted
date: 2026-12-11
---

# A generation reads its session, its prompt and its caller from context

Decided in the release after 2.16.0. Builds on ADR-0075 (a tracer takes the consumer's span
attributes) and the category tag in `observability` (`llm_feature`).

## Context and problem statement

`observe` and `record` take `session_id` and `prompt_name`. The code that knows them is far from
the code that opens the observation: a batch job knows it is one run, a use case knows which
managed prompt it rendered, and the observation is opened several layers down in a transport
adapter. A consumer either threads both values through every signature or keeps its own context
variables. The second is what every consumer does, and it is the same forty lines each time.

A third value has the same shape. A call that reaches the tracer with no category is booked as
unclaimed, which is correct and not actionable: it does not say which call site to go and tag.
The answer is on the stack, behind the frames that are on every call's stack.

## Decision drivers

- The category tag already lives in `observability` as a context variable. Session and prompt are
  the same kind of fact and belong beside it.
- `observe` and `record` keep their explicit arguments. A consumer that records after the fact
  may choose not to link a prompt, and an ambient default would take that choice away.
- Naming a caller runs while a call is in flight. It must not be able to fail that call.

## Decision

1. **`llm_session(name)`** opens a block, yields an id (`name` and eight random hex characters)
   and **`current_session()`** returns it inside the block.
2. **`llm_prompt(name, version=None)`** opens a block and **`current_prompt()`** returns
   `(name, version)` inside it.
3. Both leave the way `llm_feature` does: a token from another `Context` clears the variable.
4. **`caller_hint(skip=(), limit=25)`** returns `dir/file.py:function` for the nearest frame that
   is outside this package and outside every path fragment in `skip`, or `UNKNOWN_CALLER`. It
   never raises.

## Consequences

- Nothing reads the variables implicitly. The consumer writes
  `observe(..., session_id=current_session())`, so what an observation carries is visible where
  it is opened.
- `skip` is the consumer's: its tracing facade and its transport adapters. The library skips only
  itself.
- The hint is a file and a function, not a module path. It is for a person to read in a trace.

## Alternatives considered

- **`observe` falls back to the context when an argument is None.** Rejected: None then means two
  things, and a caller could no longer open an observation that links no prompt inside a block.
- **A session object passed down.** Rejected: that is the threading the variables remove.
- **`inspect.stack()`.** Rejected: it reads source lines for every frame, on every unclaimed call.
