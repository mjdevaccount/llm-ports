"""`load_packs`: strict loading raises naming the stage; `strict=False` records each pack's end."""

from __future__ import annotations

import logging
import types
from typing import Any

import pytest

from llm_ports.call.plugins import PluginLoadError
from llm_ports.call.providers import Loaded
from llm_ports.market import GROUP, ActionRegistry, PackLoad, PackLoadError, failed, load_packs, packs_loaded
from tests.market._events import Events
from tests.market.packs import broken, good, other


def test_a_good_pack_joins_and_records_its_actions_and_events() -> None:
    reg, events = ActionRegistry("main"), Events()
    loads = load_packs(reg, builtins=[("reports", good)], on_event=events)
    assert loads == (PackLoad("reports", "ok", actions=("report.weekly", "report.digest")),)
    assert loads[0].origin == "builtin"
    assert [s.name for s in reg.registered()] == ["report.weekly", "report.digest"]
    assert reg[("report", "weekly")].handler_path == "tests.market.packs.good.weekly"
    assert reg.origin("report", "weekly") == "reports"
    assert events.seen == [
        (logging.INFO, "market_pack_loaded", {"pack": "reports", "actions": ["report.weekly", "report.digest"]}),
        (logging.INFO, "plugins_loaded", {"group": GROUP, "names": ["reports"], "origin": {"reports": "builtin"}}),
    ]
    assert failed(loads) == ()
    assert packs_loaded(loads) == Loaded(GROUP, ("reports",), {"reports": "builtin"})


def test_strict_raises_the_first_failure_naming_group_plugin_and_stage() -> None:
    reg, events = ActionRegistry("main"), Events()
    with pytest.raises(PackLoadError) as caught:
        load_packs(reg, builtins=[("reports", good), ("raises", broken.raises)], on_event=events)
    err = caught.value
    assert (err.group, err.plugin, err.stage) == (GROUP, "raises", "hook")
    assert isinstance(err, PluginLoadError) and isinstance(err.__cause__, RuntimeError)
    assert str(err).startswith(f"{GROUP}: plugin 'raises' failed at hook: RuntimeError")
    assert events.seen[-1][1] == "market_pack_failed", "the failure is emitted before it raises"
    assert not reg.frozen, "a load that did not finish does not freeze"


def test_not_strict_names_every_stage_and_the_rest_still_load() -> None:
    reg, events = ActionRegistry("main"), Events()
    builtins = [
        ("no_hook", broken.no_hook),
        ("extra_argument", broken.extra_argument),
        ("raises", broken.raises),
        ("not_a_registry", broken.not_a_registry),
        ("reports", good),
        ("conflicts", broken.conflicts),
        ("reports", types.SimpleNamespace()),
        ("misspelled", broken.misspelled),
        ("audit", other),
        ("good_again", good),
    ]
    loads = load_packs(reg, builtins=builtins, on_event=events, strict=False)
    assert [(load.name, load.outcome, load.stage) for load in loads] == [
        ("no_hook", "failed", "validate"),
        ("extra_argument", "failed", "validate"),
        ("raises", "failed", "pack"),
        ("not_a_registry", "failed", "pack"),
        ("reports", "ok", None),
        ("conflicts", "failed", "join"),
        ("reports", "failed", "join"),
        ("misspelled", "failed", "validate"),
        ("audit", "ok", None),
        ("good_again", "failed", "join"),
    ], "every pack is recorded, in the order given"
    reasons = [load.reason or "" for load in loads]
    assert reasons[0] == "implements no market_actions hook"
    assert "registry" in reasons[1]
    assert reasons[2] == "RuntimeError: pack build failed"
    assert reasons[3] == "market_actions returned dict, not an ActionRegistry"
    assert "report.weekly" in reasons[5] and "'reports'" in reasons[5] and "'conflicts'" in reasons[5]
    assert reasons[6] == "two built-ins share the name 'reports'"
    assert reasons[9] == "the same plugin is handed in as 'reports' and 'good_again'"
    assert len(reg) == 3, "the two good packs joined; the conflicting one added nothing"
    assert len(failed(loads)) == 8
    warned = [
        fields for level, event, fields in events.seen if event == "market_pack_failed" and level == logging.WARNING
    ]
    assert [w["stage"] for w in warned] == [load.stage for load in failed(loads)], "the event's stage is the PackLoad's"
    assert {w["plugin_stage"] for w in warned} == {"register", "pending", "hook", "duplicate"}
    assert not reg.frozen, "a diagnostic load leaves the registry open"
    assert events.seen[-1][2]["names"] == ["reports", "audit"]


@pytest.mark.parametrize(
    ("builtins", "why"),
    [
        ([("reports", good), ("again", good)], "the same plugin is handed in as 'reports' and 'again'"),
        ([("reports", good), ("reports", other)], "two built-ins share the name 'reports'"),
    ],
)
def test_strict_refuses_a_repeated_pack_before_any_pack_joins(builtins: Any, why: str) -> None:
    reg = ActionRegistry("main")
    with pytest.raises(PackLoadError, match=why) as caught:
        load_packs(reg, builtins=builtins, on_event=Events())
    assert caught.value.stage == "duplicate"
    assert len(reg) == 0 and not reg.frozen, "the registry is untouched"


def test_a_blocked_pack_is_no_repeat_of_the_same_object_under_another_name() -> None:
    reg = ActionRegistry("main")
    loads = load_packs(reg, block=["reports"], builtins=[("reports", good), ("again", good)], on_event=Events())
    assert [load.outcome for load in loads] == ["blocked", "ok"]


def test_two_packs_returning_one_registry_are_a_duplicate() -> None:
    shared = good.market_actions()
    alias = types.SimpleNamespace(market_actions=lambda: shared)  # a module re-exporting another's hook
    reg = ActionRegistry("main")
    loads = load_packs(reg, builtins=[("reports", good), ("alias", alias)], on_event=Events(), strict=False)
    assert [(load.outcome, load.stage) for load in loads] == [("ok", None), ("failed", "join")]
    assert loads[1].reason == "returns the registry pack 'reports' already joined"
    assert packs_loaded(loads).plugins == ("reports",)
    with pytest.raises(PackLoadError, match="already joined") as caught:
        load_packs(ActionRegistry("main"), builtins=[("reports", good), ("alias", alias)], on_event=Events())
    assert caught.value.stage == "duplicate"


def test_packs_that_build_a_fresh_registry_each_are_not_mistaken_for_one() -> None:
    def fresh(feature: str) -> object:
        def market_actions() -> ActionRegistry:
            pack = ActionRegistry(feature)

            @pack.action(feature=feature, action="run", cadence="1d", lane=3)
            async def run(session: Any, work_key: Any) -> None: ...

            return pack  # nothing else holds it: its id could be reused by the next pack's

        return types.SimpleNamespace(market_actions=market_actions)

    loads = load_packs(ActionRegistry("main"), builtins=[(f"p{i}", fresh(f"f{i}")) for i in range(20)])
    assert {load.outcome for load in loads} == {"ok"}


def test_a_pack_refused_by_the_registry_is_stage_register() -> None:
    reg = ActionRegistry("main", clocks=("office",))  # the good pack's actions use the wall clock
    loads = load_packs(reg, builtins=[("reports", good)], on_event=Events(), strict=False)
    assert (loads[0].outcome, loads[0].stage) == ("failed", "join")
    with pytest.raises(PackLoadError) as caught:
        load_packs(reg, builtins=[("reports", good)], on_event=Events())
    assert caught.value.stage == "register"


def test_a_blocked_pack_is_skipped_unloaded() -> None:
    reg, events = ActionRegistry("main"), Events()
    loads = load_packs(reg, block=["reports"], builtins=[("reports", good)], on_event=events)
    assert loads == (PackLoad("reports", "blocked"),)
    assert len(reg) == 0 and failed(loads) == ()
    assert events.seen[0] == (logging.INFO, "market_pack_blocked", {"pack": "reports"})
    assert events.seen[1][2]["names"] == []


def test_loading_twice_into_one_registry_raises_before_touching_a_pack(caplog: Any) -> None:
    reg = ActionRegistry("main")
    with caplog.at_level(logging.INFO, logger="llm_ports.market"):
        load_packs(reg, builtins=[("reports", good)])
    assert "market_pack_loaded" in caplog.text and "plugins_loaded" in caplog.text
    assert reg.frozen and len(reg) == 2
    touched: list[str] = []

    class Counting:
        def market_actions(self) -> ActionRegistry:
            touched.append("built")
            return ActionRegistry("late")

    events = Events()
    with pytest.raises(RuntimeError, match="load packs into it once"):
        load_packs(reg, builtins=[("late", Counting())], on_event=events)
    assert touched == [] and events.seen == [], "nothing built, nothing emitted"
