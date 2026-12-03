"""The plugin loader's shared rules, and provider kinds loaded from the caller's built-ins.

A plugin is any module or object with the loader's hook function. A provider plugin's hook is
`register_providers(register)`, which calls `register(factory)` once per kind it contributes:

    from llm_ports.call.plugins import hookimpl

    @hookimpl
    def register_providers(register):
        register(MY_FACTORY)

    providers = load_providers(builtins=[("mine", my_plugin), builtin("openai_compatible", factory)])

Nothing is discovered. The host that composes the process imports every plugin and hands it in
as a `(name, plugin)` built-in; loading code from another distribution is the host's plugin
engine's job, not this library's. The pack loader (`llm_ports.market.load_packs`) shares these rules.

Invariants:
    - Load order is the order of `builtins`. No order derives from a set or from what is installed.
    - Loading is strict. Every failure raises `PluginLoadError` naming the group, the plugin and
      the stage: `register` (a hook that is not a plain function with the hook's arguments, or a
      contribution of the wrong type), `hook` (the hook raised), `duplicate` (two plugins with one
      name, or one kind registered twice; both owners are named), `pending` (no hook function).
    - The registry is returned frozen, so a registration after the composition root raises.
    - Every load emits `plugins_loaded` (group, names, origins) once it finishes.
    - The library reads no environment variable.

Rationale: ADR-0022 (providers), ADR-0057 (built-ins only).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

from llm_ports.call.providers import GROUP, DuplicateProvider, Loaded, ProviderFactory, ProviderRegistry
from llm_ports.observability import EventHook, guarded_events

#: Where a plugin failed, as `PluginLoadError` names it.
PluginStage = Literal["import", "register", "hook", "duplicate", "pending"]
#: The origin a built-in plugin records.
BUILTIN = "builtin"


class PluginLoadError(ImportError):
    """A plugin that did not load; raised at the composition root, so the process does not start.

    Attributes:
        group: The loader's group (`llm_ports.market`, `llm_ports.providers`).
        plugin: The plugin's name.
        stage: Where it failed.
    """

    def __init__(self, message: str, *, group: str, plugin: str, stage: PluginStage) -> None:
        super().__init__(f"{group}: plugin {plugin!r} failed at {stage}: {message}")
        self.group: str = group
        self.plugin: str = plugin
        self.stage: PluginStage = stage


def hookimpl[F: Callable[..., Any]](fn: F) -> F:
    """Mark a plugin's hook function. Returns it unchanged.

    The marker documents intent; the loader finds the hook by its name.
    """
    return fn


def _reason(exc: BaseException) -> str:
    """`Type: message`, cut to 300 characters: how a failure is recorded."""
    return f"{type(exc).__name__}: {exc}"[:300]


class _Refused(Exception):
    """A hook the loader refuses, before the loader names the group and the plugin."""

    def __init__(self, stage: PluginStage, message: str) -> None:
        super().__init__(message)
        self.stage: PluginStage = stage


def _hook_of(plugin: object, hook: str, *arguments: str) -> Callable[..., object]:
    """The plugin's `hook` function, checked to be a plain function that takes exactly `arguments`.

    Args:
        plugin: The plugin (a module or any object).
        hook: The hook function's name.
        arguments: The keyword arguments the loader will call it with.

    Returns:
        The hook function.

    Raises:
        _Refused: Stage `pending` (no callable `hook`) or `register` (a coroutine or generator
            function, or a signature that does not bind `arguments`).
    """
    fn = getattr(plugin, hook, None)
    if not callable(fn):
        raise _Refused("pending", f"implements no {hook} hook")
    if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
        raise _Refused("register", f"{hook} must be a plain function")
    try:
        inspect.signature(fn).bind(**dict.fromkeys(arguments))
    except (TypeError, ValueError) as exc:
        raise _Refused("register", f"{hook} does not take ({', '.join(arguments)}): {exc}") from exc
    checked: Callable[..., object] = fn
    return checked


def _emit_loaded(emit: EventHook, loaded: Loaded) -> None:
    """Emit `plugins_loaded` for `loaded`."""
    emit(
        logging.INFO,
        "plugins_loaded",
        {"group": loaded.group, "names": list(loaded.plugins), "origin": dict(loaded.origin)},
    )


def builtin(name: str, *factories: ProviderFactory) -> tuple[str, object]:
    """Return a built-in provider plugin that registers `factories`, for `load_providers(builtins=...)`.

    Args:
        name: The plugin's name.
        factories: The kinds it contributes.
    """

    class _Builtin:
        def register_providers(self, register: Callable[[ProviderFactory], None]) -> None:
            for factory in factories:
                register(factory)

    return name, _Builtin()


def load_providers(
    *, builtins: Sequence[tuple[str, object]] = (), on_event: EventHook | None = None
) -> ProviderRegistry:
    """Load the caller's provider plugins, in order, into a frozen registry.

    Args:
        builtins: `(name, plugin)` pairs, loaded in order (`builtin(...)` makes one).
        on_event: Receives `plugins_loaded`; without one, the stdlib logger `llm_ports.call`.

    Returns:
        The kinds, frozen, with `loaded` naming each plugin (origin `builtin`).

    Raises:
        PluginLoadError: The first plugin that failed, naming its stage; a kind registered by two
            plugins is `duplicate` and names both.
    """
    store = ProviderRegistry()
    names: list[str] = []
    for name, plugin in builtins:
        if name in names:
            raise PluginLoadError("two built-ins share the name", group=GROUP, plugin=name, stage="duplicate")
        try:
            hook = _hook_of(plugin, "register_providers", "register")
        except _Refused as refused:
            raise PluginLoadError(str(refused), group=GROUP, plugin=name, stage=refused.stage) from refused.__cause__

        def register(factory: ProviderFactory, _plugin: str = name) -> None:
            try:
                store.add(factory, plugin=_plugin)
            except DuplicateProvider as exc:
                raise PluginLoadError(str(exc), group=GROUP, plugin=_plugin, stage="duplicate") from exc
            except (TypeError, RuntimeError) as exc:
                raise PluginLoadError(str(exc), group=GROUP, plugin=_plugin, stage="register") from exc

        try:
            returned = hook(register=register)
        except PluginLoadError:
            raise
        except Exception as exc:
            raise PluginLoadError(_reason(exc), group=GROUP, plugin=name, stage="hook") from exc
        if returned is not None:  # an awaitable or an iterator nothing runs would register nothing
            raise PluginLoadError(
                f"register_providers returned {type(returned).__name__}, not None",
                group=GROUP,
                plugin=name,
                stage="register",
            )
        names.append(name)
    loaded = Loaded(GROUP, tuple(names), dict.fromkeys(names, BUILTIN))
    store.freeze(loaded)
    _emit_loaded(guarded_events(on_event, "llm_ports.call"), loaded)
    return store


__all__ = [
    "BUILTIN",
    "PluginLoadError",
    "PluginStage",
    "builtin",
    "hookimpl",
    "load_providers",
]
