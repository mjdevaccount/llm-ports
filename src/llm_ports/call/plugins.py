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
from typing import Any, Literal, overload

from llm_ports.call.providers import GROUP, DuplicateProvider, Loaded, ProviderFactory, ProviderRegistry
from llm_ports.observability import EventHook, guarded_events

#: Where a plugin failed, as `PluginLoadError` names it.
PluginStage = Literal["register", "hook", "duplicate", "pending"]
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


#: `hookimpl` options a 1.x (pluggy) plugin may still pass: accepted and ignored, since load order
#: is the order the caller hands plugins in.
_IGNORED_OPTIONS = frozenset({"tryfirst", "trylast", "optionalhook"})
#: `hookimpl` options whose meaning the built-in loaders do not have: refused when the plugin is
#: imported, so a plugin that relied on one fails loudly instead of loading wrong.
_REFUSED_OPTIONS = {
    "specname": "the loader finds a hook by its function's name; name the function after the hook",
    "hookwrapper": "there is no hook chain to wrap; a plugin's hook is called once",
    "wrapper": "there is no hook chain to wrap; a plugin's hook is called once",
}


@overload
def hookimpl[F: Callable[..., Any]](fn: F, /) -> F: ...
@overload
def hookimpl[F: Callable[..., Any]](fn: None = None, /, **options: object) -> Callable[[F], F]: ...
def hookimpl(fn: Callable[..., Any] | None = None, /, **options: object) -> Any:
    """Mark a plugin's hook function. Returns it unchanged.

    The marker documents intent; the loader finds the hook by its name. Both `@hookimpl` and
    `@hookimpl()` work. `tryfirst`, `trylast` and `optionalhook`, which a 1.x plugin may pass,
    are accepted and ignored (load order is the caller's).

    Raises:
        TypeError: `specname`, `hookwrapper` or `wrapper` set (the loaders have no such thing;
            pluggy's defaults, None and False, are accepted), or an option the marker does not know.
    """
    for option, value in options.items():
        if option in _REFUSED_OPTIONS and value not in (None, False):  # pluggy's defaults rely on nothing
            raise TypeError(f"hookimpl({option}=...) is not supported: {_REFUSED_OPTIONS[option]}")
        if option not in _IGNORED_OPTIONS and option not in _REFUSED_OPTIONS:
            raise TypeError(f"hookimpl() got an unexpected option {option!r}")
    if fn is None:
        return lambda marked: marked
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
        _Refused: Stage `pending` (no callable `hook`, or looking it up raised) or `register` (a
            coroutine or generator function, or a signature whose parameters are not exactly
            `arguments`, passable by keyword: no other parameter, no `*args` or `**kwargs`).
    """
    try:
        fn = getattr(plugin, hook, None)
    except Exception as exc:  # a module's lazy `__getattr__` that raises for a name it does not hold
        raise _Refused("pending", f"implements no {hook} hook (looking it up raised {_reason(exc)})") from exc
    if not callable(fn):
        raise _Refused("pending", f"implements no {hook} hook")
    # The function itself (inspect sees through a `functools.partial`) and, for a callable object,
    # its `__call__`: before 3.14 a partial is not a routine, so checking only one misses it.
    targets = [fn] if inspect.isroutine(fn) or inspect.isclass(fn) else [fn, type(fn).__call__]
    if any(
        check(target)
        for target in targets
        for check in (inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction)
    ):
        raise _Refused("register", f"{hook} must be a plain function")
    taken = f"{hook} does not take exactly ({', '.join(arguments)})"
    try:
        signature = inspect.signature(fn)
        signature.bind(**dict.fromkeys(arguments))
    except (TypeError, ValueError) as exc:
        raise _Refused("register", f"{taken}: {exc}") from exc
    params = signature.parameters.values()
    if {p.name for p in params} != set(arguments) or any(
        p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY) for p in params
    ):
        raise _Refused("register", f"{taken}: it takes {signature}")
    checked: Callable[..., object] = fn
    return checked


def _duplicates(builtins: Sequence[tuple[str, object]]) -> dict[int, str]:
    """Index -> why, for each built-in that repeats an earlier one's name or object.

    Found before anything loads, so a strict load refuses with the registry untouched. The same
    object under two names would otherwise join twice (a pack's identical specs are no clash).
    `None` (a host's placeholder for a plugin it could not import) is no object to repeat: it
    fails on its own, as `pending`.
    """
    names: dict[str, int] = {}
    objects: dict[int, str] = {}
    found: dict[int, str] = {}
    for index, (name, plugin) in enumerate(builtins):
        if name in names:
            found[index] = f"two built-ins share the name {name!r}"
        elif plugin is not None and id(plugin) in objects:
            found[index] = f"the same plugin is handed in as {objects[id(plugin)]!r} and {name!r}"
        names.setdefault(name, index)
        if plugin is not None:
            objects.setdefault(id(plugin), name)
    return found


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
            plugins, a name given twice or one plugin given under two names is `duplicate` (found
            before anything loads).
    """
    for index, why in _duplicates(builtins).items():
        raise PluginLoadError(why, group=GROUP, plugin=builtins[index][0], stage="duplicate")
    store = ProviderRegistry()
    names: list[str] = []
    for name, plugin in builtins:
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
