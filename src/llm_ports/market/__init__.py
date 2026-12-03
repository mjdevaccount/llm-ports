"""The work market's declaration side: background actions, their registry, and the controls a scheduler reads.

A capacity-driven scheduler runs background LLM work when its model server is free: the most
valuable due item first, fair across features. This package holds the parts every producer and
that scheduler share; the scheduler, its backlog and its store are the consumer's.

- `ActionSpec`, `ActionRegistry`: a feature declares an action with `@registry.action(...)`; a
  spec nothing could judge stale is refused at import.
- `KillSwitch`: the operator's paused `feature.action` set, from a setting the consumer reads.
- `GateCache`, `LastKnown`: cached control reads; `GateCache.admit` is a `call.Hooks.admit`,
  and refuses as `gate_unread` until the consumer's boot has read the gates once.
- `SpendBook`, `judge_spend`: a per-category USD cap judged against the usage ledger
  (`ports.UsageLedger`) to a named `SpendVerdict`; unknown spend refuses, never reads as zero.
- `capacity` (a submodule): one `Capacity` reading of the model server, the pure `classify`
  ladder to a per-role `Admission`, and the `CapacityOracle` Protocol a consumer implements.
- `ActionMirror`, `sync_all`: the consumer's store copy of the registry, which an operator tunes.
- `PrunableMirror`, `prune_mirror`: retire the mirror rows of actions the code no longer declares.
- `load_packs`, `PackLoad`, `hookimpl`: the host hands each pack (a module with a
  `market_actions()` hook) to `load_packs` as a built-in, and the load adds it to the scheduler's
  registry. Nothing is discovered (ADR-0057).

Events (through each component's `on_event` hook, else the stdlib logger `llm_ports.market`):
`market_action_refused`, `market_actions_disabled`, `market_kill_unknown`, `market_read_failed`,
`market_sync_failed`, `market_gate_unread`, `market_spend_unreadable`, `market_spend_dark`,
`market_spend_unknown_refused`, `market_action_pruned`, `market_prune_held`,
`market_prune_failed`; the pack loader adds `market_pack_loaded`, `market_pack_failed` and
`market_pack_blocked`.

Invariants:
    - No store, no table name and no setting name is built in: each is passed in by the consumer.

Rationale: ADR-0018.
"""

from llm_ports.call.plugins import PluginLoadError, PluginStage, hookimpl
from llm_ports.market._gate import CATEGORY_CAPPED, CATEGORY_DISABLED, GATE_UNREAD, Gate, GateCache, LastKnown
from llm_ports.market._mirror import CODE_OWNED, OPERATOR_TUNED, ActionMirror, SyncReport, sync_all
from llm_ports.market._packs import (
    GROUP,
    PackLoad,
    PackLoadError,
    PackOutcome,
    PackStage,
    failed,
    load_packs,
    packs_loaded,
)
from llm_ports.market._prune import MirrorRow, PrunableMirror, PruneReport, prune_mirror
from llm_ports.market._registry import ActionRegistry, DuplicateAction, Key
from llm_ports.market._spec import SILENCE_CLOCKS, ActionSpec, Handler, StaleFn, parse_interval, refusal
from llm_ports.market._spend import (
    NO_CALLS,
    TRAFFIC_EVIDENCE,
    UNKNOWN,
    Spend,
    SpendBook,
    SpendOutcome,
    SpendVerdict,
    judge_spend,
)
from llm_ports.market._switch import KillSwitch, parse_names

__all__ = [
    "CATEGORY_CAPPED",
    "CATEGORY_DISABLED",
    "CODE_OWNED",
    "GATE_UNREAD",
    "GROUP",
    "NO_CALLS",
    "OPERATOR_TUNED",
    "SILENCE_CLOCKS",
    "TRAFFIC_EVIDENCE",
    "UNKNOWN",
    "ActionMirror",
    "ActionRegistry",
    "ActionSpec",
    "DuplicateAction",
    "Gate",
    "GateCache",
    "Handler",
    "Key",
    "KillSwitch",
    "LastKnown",
    "MirrorRow",
    "PackLoad",
    "PackLoadError",
    "PackOutcome",
    "PackStage",
    "PluginLoadError",
    "PluginStage",
    "PrunableMirror",
    "PruneReport",
    "Spend",
    "SpendBook",
    "SpendOutcome",
    "SpendVerdict",
    "StaleFn",
    "SyncReport",
    "failed",
    "hookimpl",
    "judge_spend",
    "load_packs",
    "packs_loaded",
    "parse_interval",
    "parse_names",
    "prune_mirror",
    "refusal",
    "sync_all",
]
