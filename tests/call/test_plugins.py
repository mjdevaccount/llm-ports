"""`call.plugins.load_providers`: the caller's provider plugins, in order, into a frozen registry."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from llm_ports.call.plugins import BUILTIN, PluginLoadError, builtin, load_providers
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
