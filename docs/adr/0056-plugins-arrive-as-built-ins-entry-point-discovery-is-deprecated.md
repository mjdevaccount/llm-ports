---
status: accepted
date: 2026-12-03
---

# Plugins arrive as built-ins; finding them through an installed entry-point group is deprecated

Decided in 1.63.0. Amends ADR-0018 (decision 5) and ADR-0022 (decision 7). Decision 3 carried out
by ADR-0057 in 2.0.0.

## Context and problem statement

`adapters.pluggy` reads two entry-point groups, `llm_ports.market` (action packs) and
`llm_ports.providers` (provider kinds), and loads what it finds after the caller's built-ins.
Discovery through an installed group made the library one of several plugin engines in a
consumer's process: the host composing these packs already runs its own plugin loader, with its
own manifest check, allow-list and status report, and a second loader reading a second set of
groups is a second door into the process that the host's report does not see.

Measured across the consumers known to us: no distribution declares either group. Every pack
loaded through `load_packs` arrives as a built-in, and the only cross-distribution pack the
consumer loads reaches it through the host's own pack loader, which hands it in as a built-in.
The discovery code has never found anything to load.

## Decision drivers

- One door per process: code from another distribution enters through the host's pack loader,
  which can refuse it before import and report it, not through a group this library reads.
- A consumer that relies on the group today must hear about the change before it happens, from
  the call that reads it, not from a silent empty load after a major. Python shows a
  `DeprecationWarning` from library code only where warnings are enabled (a test run, `-W`,
  `PYTHONWARNINGS`), so the notice lands in the consumer's test suite, not in production logs.
- A consumer that already reads no group must see no warning.

## Considered options

- **Remove the groups now.** Breaks any consumer that does declare one, without notice; a
  removal is a major.
- **Keep the groups.** Leaves two loaders and two doors, one of which has never been used.
- **Deprecate in a minor, remove in the next major** (chosen).

## Decision

1. `load_packs` and `load_providers` warn `DeprecationWarning` when `entry_points` is None (the
   installed group is read) and the group holds at least one entry point. The warning names the
   group and the entry points, is attributed to the loader's caller, and the load proceeds
   unchanged.
2. `entry_points=()` reads nothing and never warns: a caller that takes built-ins only says so.
3. The next major removes the groups: both loaders take built-ins only, and the hook check
   becomes a check on the object handed in.

## Consequences

- A pack from another distribution is handed in as `builtins` by the host's own loader. The
  library's contract for a pack (an `ActionRegistry` returned from `market_actions`, joined all or
  nothing) is unchanged.
- A pack handed in as a built-in is recorded with the origin `builtin` in `plugins_loaded` and
  `Loaded.origin`, not as `<distribution>==<version>`: which distribution and version it came from
  is the host pack loader's report to make.
- The warning is raised before `pin` and `block` apply: a caller that pins built-ins only (`""`)
  while an entry point is installed is still warned, and `entry_points=()` is its fix.
- A consumer whose test suite turns deprecations into errors fails at its own loader call until
  it passes `entry_points=()` or stops declaring the group, which is the intended notice.
