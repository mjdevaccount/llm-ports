"""The plugin-loader contract, the same tests against both loaders (ADR-0057: built-ins only).

`llm_ports.market.load_packs` (action packs) and `llm_ports.call.plugins.load_providers`
(provider kinds) share one set of rules; each test runs once per loader.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pytest

from llm_ports.call import plugins
from llm_ports.call.plugins import PluginLoadError, builtin, load_providers
from llm_ports.call.providers import Loaded
from llm_ports.market import GROUP, ActionRegistry, ActionSpec, PackLoadError, hookimpl, load_packs, packs_loaded
from tests.call.provider_plugins import kinds
from tests.market._events import Events
from tests.market.packs import broken, good, other

Builtins = Sequence[tuple[str, object]]


class _CorePack:
    """A pack that ships with the caller."""

    @hookimpl
    def market_actions(self) -> ActionRegistry:
        pack = ActionRegistry("builtin")

        async def tick(_session: object, work_key: str) -> None: ...

        pack.action(feature="core", action="tick", max_silence_h=1)(tick)
        return pack


class _AsyncPack:
    @hookimpl
    async def market_actions(self) -> ActionRegistry:
        return ActionRegistry("async")


class _AsyncKinds:
    @hookimpl
    async def register_providers(self, register: object) -> None: ...


@dataclass(frozen=True)
class Loader:
    """One loader, as the conformance tests drive it."""

    id: str
    group: str
    error: type[PluginLoadError]
    good_a: object
    good_b: object
    keys_a: frozenset[str]
    keys_b: frozenset[str]
    core: Callable[[], tuple[str, object]]
    core_keys: frozenset[str]
    hook_raises: object
    not_conforming: object
    duplicates_a: object
    misspelled: object
    no_hook: object
    extra_argument: object
    a_coroutine: object
    load: Callable[[Builtins], tuple[Loaded, frozenset[str]]]
    register_late: Callable[[], None]


def _load_packs(builtins: Builtins) -> tuple[Loaded, frozenset[str]]:
    reg = ActionRegistry("main")
    loads = load_packs(reg, builtins=builtins, on_event=Events())
    assert reg.frozen, "the loader freezes the registry it loaded into"
    return packs_loaded(loads), frozenset(s.name for s in reg.registered())


def _packs_register_late() -> None:
    reg = ActionRegistry("main")
    load_packs(reg, on_event=Events())  # the LOADER must freeze: nothing here does

    async def late(_session: object, work_key: str) -> None: ...

    reg.add(ActionSpec(feature="late", action="one", handler_path="late", fn=late, cadence="1h"))


def _load_providers(builtins: Builtins) -> tuple[Loaded, frozenset[str]]:
    store = load_providers(builtins=builtins, on_event=Events())
    assert store.frozen, "the loader freezes the registry it loaded into"
    return store.loaded, frozenset(store)


def _providers_register_late() -> None:
    load_providers(builtins=[("keeps", kinds.keeps)], on_event=Events())
    assert kinds.keeps.register is not None
    kinds.keeps.register(kinds.Kind("late"))


PACKS = Loader(
    id="market",
    group=GROUP,
    error=PackLoadError,
    good_a=good,
    good_b=other,
    keys_a=frozenset({"report.weekly", "report.digest"}),
    keys_b=frozenset({"audit.nightly"}),
    core=lambda: ("core", _CorePack()),
    core_keys=frozenset({"core.tick"}),
    hook_raises=broken.raises,
    not_conforming=broken.not_a_registry,
    duplicates_a=broken.conflicts,
    misspelled=broken.misspelled,
    no_hook=broken.no_hook,
    extra_argument=broken.extra_argument,
    a_coroutine=_AsyncPack(),
    load=_load_packs,
    register_late=_packs_register_late,
)
PROVIDERS = Loader(
    id="providers",
    group="llm_ports.providers",
    error=PluginLoadError,
    good_a=kinds.alpha,
    good_b=kinds.beta,
    keys_a=frozenset({"alpha"}),
    keys_b=frozenset({"beta"}),
    core=lambda: builtin("core", kinds.Kind("core")),
    core_keys=frozenset({"core"}),
    hook_raises=kinds.raises,
    not_conforming=kinds.not_a_factory,
    duplicates_a=kinds.alpha_again,
    misspelled=kinds.misspelled,
    no_hook=kinds.no_hook,
    extra_argument=kinds.extra_argument,
    a_coroutine=_AsyncKinds(),
    load=_load_providers,
    register_late=_providers_register_late,
)
LOADERS = pytest.mark.parametrize("g", [PACKS, PROVIDERS], ids=lambda g: g.id)


def _fails(g: Loader, builtins: Builtins) -> PluginLoadError:
    with pytest.raises(g.error) as caught:
        g.load(builtins)
    err = caught.value
    assert err.group == g.group
    assert isinstance(err, PluginLoadError) and isinstance(err, ImportError)
    return err


@LOADERS
def test_load_order_is_the_order_the_caller_gives(g: Loader) -> None:
    forward, keys = g.load([("a", g.good_a), ("b", g.good_b), g.core()])
    backward, _ = g.load([g.core(), ("b", g.good_b), ("a", g.good_a)])
    assert forward.plugins == ("a", "b", "core") and backward.plugins == ("core", "b", "a")
    assert keys == g.keys_a | g.keys_b | g.core_keys
    assert forward.origin == dict.fromkeys(("a", "b", "core"), plugins.BUILTIN)


@LOADERS
def test_nothing_given_loads_nothing_and_still_freezes(g: Loader) -> None:
    loaded, keys = g.load(())
    assert loaded == Loaded(g.group, (), {}) and keys == frozenset()


@LOADERS
def test_a_hook_with_an_argument_the_loader_does_not_pass_is_refused_at_register(g: Loader) -> None:
    err = _fails(g, [("extra", g.extra_argument)])
    assert (err.plugin, err.stage) == ("extra", "register")
    assert isinstance(err.__cause__, TypeError), "the signature's own refusal is the cause"


@LOADERS
def test_a_coroutine_hook_is_refused_at_register(g: Loader) -> None:
    err = _fails(g, [("async", g.a_coroutine)])
    assert (err.plugin, err.stage) == ("async", "register")
    assert "plain function" in str(err)


@LOADERS
def test_a_raising_hook_is_stage_hook_and_the_good_ones_load_without_it(g: Loader) -> None:
    err = _fails(g, [("a", g.good_a), ("raises", g.hook_raises)])
    assert (err.plugin, err.stage) == ("raises", "hook")
    assert "RuntimeError" in str(err) and isinstance(err.__cause__, RuntimeError)
    loaded, keys = g.load([("a", g.good_a)])
    assert loaded.plugins == ("a",) and keys == g.keys_a


@LOADERS
def test_a_non_conforming_contribution_is_stage_register(g: Loader) -> None:
    err = _fails(g, [("odd", g.not_conforming)])
    assert (err.plugin, err.stage) == ("odd", "register")


@LOADERS
def test_a_duplicate_key_raises_and_names_both_plugins(g: Loader) -> None:
    err = _fails(g, [("first", g.good_a), ("second", g.duplicates_a)])
    assert (err.plugin, err.stage) == ("second", "duplicate")
    assert "'first'" in str(err) and "'second'" in str(err)


@LOADERS
def test_two_plugins_with_one_name_raise_duplicate(g: Loader) -> None:
    err = _fails(g, [("a", g.good_a), ("a", g.good_b)])
    assert (err.plugin, err.stage) == ("a", "duplicate")
    assert "share the name" in str(err)


@LOADERS
def test_a_misspelled_or_missing_hook_is_stage_pending(g: Loader) -> None:
    for name, plugin in (("typo", g.misspelled), ("none", g.no_hook)):
        err = _fails(g, [(name, plugin)])
        assert (err.plugin, err.stage) == (name, "pending")
        assert "implements no" in str(err)


@LOADERS
def test_a_registration_after_the_load_raises(g: Loader) -> None:
    with pytest.raises((RuntimeError, PluginLoadError), match="frozen"):
        g.register_late()


def test_hookimpl_is_one_identity_marker_for_both_loaders() -> None:
    def hook() -> None: ...

    assert hookimpl is plugins.hookimpl
    assert hookimpl(hook) is hook
