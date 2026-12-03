"""`call.plugins.load_providers`: the caller's provider plugins, in order, into a frozen registry."""

from __future__ import annotations

import functools
import logging
import types
import warnings
from typing import Any

import pytest

from llm_ports.call.plugins import BUILTIN, PluginLoadError, builtin, hookimpl, load_providers
from llm_ports.call.providers import GROUP, Loaded
from tests.call.provider_plugins import kinds
from tests.market._events import Events


def test_providers_load_frozen_with_their_origins_and_an_event(caplog: Any) -> None:
    events = Events()
    store = load_providers(
        builtins=[builtin("core", kinds.Kind("core")), ("b", kinds.beta), ("a", kinds.alpha)], on_event=events
    )
    assert list(store) == ["core", "beta", "alpha"] and store.frozen
    assert store.loaded == Loaded(GROUP, ("core", "b", "a"), dict.fromkeys(("core", "b", "a"), BUILTIN))
    assert store.plugin_of("alpha") == "a" and store.plugin_of("core") == "core"
    assert events.seen == [
        (
            logging.INFO,
            "plugins_loaded",
            {"group": GROUP, "names": ["core", "b", "a"], "origin": dict(store.loaded.origin)},
        )
    ]
    with caplog.at_level(logging.INFO, logger="llm_ports.call"):
        assert len(load_providers()) == 0
    assert "plugins_loaded" in caplog.text


def test_builtin_registers_every_factory_it_is_given() -> None:
    store = load_providers(builtins=[builtin("core", kinds.Kind("x"), kinds.Kind("y"))], on_event=Events())
    assert list(store) == ["x", "y"] and store.loaded.plugins == ("core",)


def test_the_error_names_group_plugin_and_stage() -> None:
    with pytest.raises(PluginLoadError) as caught:
        load_providers(builtins=[("odd", kinds.not_a_factory)], on_event=Events())
    err = caught.value
    assert (err.group, err.plugin, err.stage) == (GROUP, "odd", "register")
    assert str(err).startswith(f"{GROUP}: plugin 'odd' failed at register: ")


def test_a_hook_that_returns_something_registered_nothing_and_is_refused() -> None:
    class Generator:
        def register_providers(self, register: Any) -> Any:  # a hook nothing would iterate
            return iter([register])

    class Generating:
        def register_providers(self, register: Any) -> Any:
            yield register(kinds.Kind("never"))

    with pytest.raises(PluginLoadError, match="returned list_iterator, not None") as caught:
        load_providers(builtins=[("gen", Generator())], on_event=Events())
    assert caught.value.stage == "register"
    with pytest.raises(PluginLoadError, match="plain function") as caught:
        load_providers(builtins=[("gen", Generating())], on_event=Events())
    assert caught.value.stage == "register"


def test_a_module_level_function_is_a_plugin_too() -> None:
    class Module:  # stands in for a module: the hook is a plain attribute, not a method
        @staticmethod
        def register_providers(register: Any) -> None:
            register(kinds.Kind("mod"))

    assert list(load_providers(builtins=[("mod", Module)], on_event=Events())) == ["mod"]


def test_hookimpl_marks_in_both_forms_and_ignores_the_ordering_options() -> None:
    def hook(register: Any) -> None: ...

    assert hookimpl(hook) is hook
    assert hookimpl()(hook) is hook
    assert hookimpl(tryfirst=True)(hook) is hook
    assert hookimpl(trylast=True, optionalhook=True)(hook) is hook


@pytest.mark.parametrize("option", ["specname", "hookwrapper", "wrapper"])
def test_hookimpl_refuses_an_option_the_loaders_have_no_meaning_for(option: str) -> None:
    with pytest.raises(TypeError, match=rf"hookimpl\({option}=\.\.\.\) is not supported"):
        hookimpl(**{option: True})


def test_hookimpl_accepts_pluggys_defaults_written_out() -> None:
    def hook(register: Any) -> None: ...

    assert hookimpl(specname=None, hookwrapper=False, wrapper=False)(hook) is hook


def test_hookimpl_refuses_an_unknown_option() -> None:
    with pytest.raises(TypeError, match="unexpected option 'firstest'"):
        hookimpl(firstest=True)


def test_one_plugin_under_two_names_is_a_duplicate_found_before_any_load() -> None:
    plugin = kinds.Alpha()
    with pytest.raises(PluginLoadError, match="handed in as 'a' and 'again'") as caught:
        load_providers(builtins=[("a", plugin), ("again", plugin)], on_event=Events())
    assert (caught.value.plugin, caught.value.stage) == ("again", "duplicate")
    with pytest.raises(PluginLoadError, match="share the name 'a'") as caught:
        load_providers(builtins=[("a", kinds.Alpha()), ("a", kinds.Beta())], on_event=Events())
    assert caught.value.stage == "duplicate"


class _Star:
    def register_providers(self, *args: Any, **kwargs: Any) -> None: ...


class _Defaulted:
    def register_providers(self, register: Any, extra: Any = None) -> None: ...


class _PositionalOnly:
    def register_providers(self, register: Any, /) -> None: ...


class _Keywords:
    def register_providers(self, **kwargs: Any) -> None: ...


@pytest.mark.parametrize("plugin", [_Star(), _Defaulted(), _PositionalOnly(), _Keywords()])
def test_a_hook_must_take_exactly_the_loaders_arguments(plugin: object) -> None:
    with pytest.raises(PluginLoadError, match=r"does not take exactly \(register\)") as caught:
        load_providers(builtins=[("odd", plugin)], on_event=Events())
    assert caught.value.stage == "register"


def test_a_lookup_that_raises_is_pending() -> None:
    class Lazy:  # a module whose lazy `__getattr__` raises for a name it does not hold
        def __getattr__(self, name: str) -> Any:
            raise KeyError(name)

    with pytest.raises(PluginLoadError, match="looking it up raised KeyError") as caught:
        load_providers(builtins=[("lazy", Lazy())], on_event=Events())
    assert caught.value.stage == "pending"


def test_a_callable_object_with_an_async_call_is_refused_unawaited() -> None:
    class AsyncCall:
        async def __call__(self, register: Any) -> None: ...

    class Plugin:
        register_providers = AsyncCall()

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a "coroutine was never awaited" warning fails the test
        with pytest.raises(PluginLoadError, match="plain function") as caught:
            load_providers(builtins=[("async", Plugin())], on_event=Events())
    assert caught.value.stage == "register"


async def _async_hook(register: Any) -> None: ...


def _generator_hook(register: Any) -> Any:
    yield register


@pytest.mark.parametrize("hook", [_async_hook, _generator_hook])
def test_a_partial_of_an_async_or_generator_hook_is_refused_before_it_is_called(hook: Any) -> None:
    # Before Python 3.14 a partial is not a routine; the check must still see what it wraps.
    plugin = types.SimpleNamespace(register_providers=functools.partial(hook))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(PluginLoadError, match="plain function") as caught:
            load_providers(builtins=[("partial", plugin)], on_event=Events())
    assert caught.value.stage == "register"


def test_two_none_placeholders_each_fail_as_pending_not_as_one_plugin() -> None:
    with pytest.raises(PluginLoadError, match="implements no register_providers hook") as caught:
        load_providers(builtins=[("a", None), ("b", None)], on_event=Events())
    assert (caught.value.plugin, caught.value.stage) == ("a", "pending")
