---
status: accepted
date: 2026-12-10
---

# An exception reaches a sink as its reason line

A trace sink and a failure's `reason` receive `ports.outcomes.failure_reason(exc)`, never
`str(exc)`. The reason line drops a URL's userinfo and query string.

## Context and problem statement

`failure_reason` is the line a failure persists: the exception class, the status code when the
exception carries one, and the first line of the message cut before any `body:` payload. It exists
because an SDK's exception text can carry the request body.

Two kinds of site did not use it:

- `PortObservation.fail` and `.cancel` ended the trace generation with
  `f"{type(exc).__name__}: {exc}"`, cut to 500 characters. That is the status message a trace
  backend stores and shows.
- Three "a bug in this adapter" handlers (`adapters.pydantic_ai` chat, `adapters.claude_agent_sdk`
  chat, `call._preflight`) built `failure("internal", reason=...)` the same way. That reason is
  persisted with the outcome.

So the body cut held on the classified path and not on the unclassified one, which is the path an
unexpected exception takes.

The reason line itself kept a URL whole. An HTTP client names the URL in its error text, and a
provider that takes its key as a query parameter, or a DSN with a password, puts a secret there.

## Decision drivers

- One rule for what an exception may say outside the process.
- The trace line still has to name the fault: class, message head, and the cause under a wrapper.
- A cut that keeps what is useful for diagnosis (host and path) and drops what is not.

## Considered options

1. Leave the trace line raw and document that a sink is trusted.
2. Scrub by secret shape (key prefixes, long hex runs).
3. Route these sites through `failure_reason`, and cut a URL's userinfo and query there.

## Decision outcome

Option 3.

- `PortObservation.fail` sends `failure_reason(exc, with_cause=True)`; `.cancel` sends
  `failure_reason(exc)`.
- The three internal-failure handlers send `failure_reason(exc)`.
- `failure_reason` rewrites every URL in the line: `scheme://user:pw@host/path?query` becomes
  `scheme://host/path?...`. A URL with no query and no userinfo is unchanged.

Option 1 makes the safety of a line depend on which path raised it. Option 2 defines the good
shape of a secret and misses the next one; cutting the two places of a URL where a secret rides
rejects the bad shape whatever the secret looks like.

### Consequences

- Good: a request body, a keyed URL or a DSN password in an exception message does not reach a
  trace backend or a persisted reason.
- Good: the trace line of a wrapped failure names its cause, which the raw line never did.
- Bad: the trace status line is at most `REASON_MAX` (200) characters and one line, where it was
  500 characters of the full message. A consumer that parsed the tail of that message reads less.
- Bad: a query string that held no secret is cut too (`?...`).
- Neutral: `STATUS_MAX` still bounds the status line of a classified failure
  (`observability._payload`).
- Not covered: log lines. Around thirty `emit`/logger sites format an exception with `{exc}` for
  the process's own log. They are the operator's log, not a third-party sink, and are left as
  they are.

## More information

`tests/ports/test_outcomes.py` pins the URL cut both ways (userinfo, query, a DSN, two URLs in one
line, a line with no URL, a plain URL). `tests/observability/test_observation.py` pins that a body
and a keyed URL do not reach the sink, that the cause is named, and that `cancel` sends the same
line.
