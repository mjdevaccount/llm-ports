---
status: accepted
date: 2026-12-03
---

# Plugins are built-ins only; the loaders move to the core and pluggy leaves

Decided in 2.0.0. Carries out ADR-0056 decision 3. Amends ADR-0018 (decision 5) and ADR-0022
(decision 7).

## Context and problem statement

ADR-0056 deprecated reading the `llm_ports.market` and `llm_ports.providers` entry-point groups
in 1.63.0 and named the next major as the removal. With the groups gone, what is left of
`adapters.pluggy` is a hook-spec manager wrapped around a list the caller already holds: pluggy's
plugin manager validated a hook's signature, checked for unimplemented hooks and mapped a plugin
to its distribution, and only the first of those still has anything to check. The process that
composes these packs already runs one plugin engine of its own; a second engine inside a library
is a second set of rules for the same job.

## Decision drivers

- One plugin engine per process, owned by the host. A library takes the plugins it is handed.
- The contract a plugin meets (a `market_actions()` that returns an `ActionRegistry`, a
  `register_providers(register)` that registers factories) must not change for a plugin written
  against 1.x.
- A loader that takes a list needs no optional dependency, so it belongs in the core next to the
  registry it fills.

## Considered options

- **Keep `adapters.pluggy` with built-ins only.** Keeps a dependency whose remaining work is one
  signature check, behind an extra every consumer of the work market must install.
- **Move the loaders to the core, checked by `inspect`** (chosen).

## Decision

1. `llm_ports.call.plugins` holds the shared rules: `PluginLoadError`, `PluginStage`, the
   identity marker `hookimpl`, `builtin` and `load_providers(*, builtins, on_event)`.
   `llm_ports.market` holds `load_packs(registry, *, builtins, block, on_event, strict)`,
   `PackLoad`, `PackLoadError`, `failed`, `packs_loaded` and re-exports `hookimpl`.
2. A plugin is any object or module with the hook function. The hook check is: callable, and
   looking it up does not raise (else stage `pending`); a plain function (a coroutine or generator
   function, or an object whose `__call__` is one, is stage `register`); and its parameters are
   exactly the arguments the loader passes, each passable by keyword, with no extra defaulted
   parameter and no `*args` or `**kwargs` (else `register`). That is stricter than pluggy, which
   let a hook take a subset of the spec's arguments: the hooks here have one argument or none, so
   a subset is a hook that cannot do its job. A provider hook that returns anything but None registered nothing and is
   refused at `register`. `hookimpl` works as `@hookimpl` and `@hookimpl()`; it accepts and
   ignores pluggy's ordering options (`tryfirst`, `trylast`, `optionalhook`) and raises
   `TypeError` at import for `specname`, `hookwrapper` and `wrapper` when set (pluggy's defaults
   pass), whose meaning the loaders do not have.
3. Load order is the order of `builtins`. Two built-ins with one name, or one plugin object under
   two names, are a `duplicate`, found before any plugin loads, so a strict load that refuses one
   leaves the registry untouched. Two packs that return the same `ActionRegistry` are a
   `duplicate` too: the second would re-add identical specs, which `include` takes as no clash.
4. The pin (`pin=`, `LLM_PORTS_PLUGINS`, `LLM_PORTS_PROVIDERS`) and the `import` stage go: the
   caller's list is the selection, and the caller imported each plugin before handing it in.
   `block` stays on `load_packs`.
5. `PackLoad` loses `dist`; `origin` is always `builtin`. `market_pack_*` events lose `dist`.
6. `ENTRY_POINT_GROUP` is renamed `GROUP` in `llm_ports.market` and `llm_ports.call.providers`:
   it names a loader in errors and events, not an installed group.
7. The `market` extra and the pluggy dependency are removed.

## Consequences

- A plugin module written for 1.x loads unchanged once its `hookimpl` import names
  `llm_ports.market` or `llm_ports.call.plugins`; the marker is an identity function and the
  loader finds the hook by name.
- A host that wants plugins from other distributions finds and imports them with its own engine
  and hands them in as `(name, plugin)`; which distribution a plugin came from is that engine's
  report to make.
- A plugin that also holds a misspelled marked hook beside a correct one is no longer caught:
  pluggy's `check_pending` refused a marked function no spec named, and the identity marker
  records nothing to check. The correct hook still loads; the misspelled one is dead code.
- The conformance tests (`tests/contract/test_plugin_conformance.py`) run the same rules against
  both loaders.
