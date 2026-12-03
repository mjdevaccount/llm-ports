"""Capacity: is the model server there, decided once, and may one role run against it.

A local-first deployment (a self-hosted model server, a gateway in front of it, a cloud lane for
the roles that may use one) answers "can this call land" in one place: a `Capacity` reading, a
pure `classify` ladder that turns it into an `Admission` for one role, and a `CapacityOracle`
Protocol whose implementations (the consumer's, they do the I/O) produce the reading.

The ladder (`classify`; the first rung that matches wins, `Admission.code` is the machine label):

    work_enabled is False   -> status ok,      code work_disabled   (intended silence; outranks a dark reading)
    telemetry is dark       -> status unknown, code telemetry_dark  (never busy, never a false green)
    state is down           -> status down,    code local_down      (a cloud-capable role: cloud_lane, admitted)
    gateway is False        -> status warn,    code gateway_down    (skipped for a local_only role)
    gateway is None         -> status unknown, code probe_dark      (skipped for a local_only role)
    work_enabled is None    -> status unknown, code probe_dark      (a probe broke, not the server)
    state is busy           -> status ok,      code local_busy      (a cloud-capable role: cloud_lane, admitted)
    otherwise               -> status ok,      code ok

`status` is the view (what a dashboard shows about the server) and `ok` is the admission for the
role asked about; they differ on purpose. An operator who switched the work off has lost nothing
(status ok, ok False), and a cloud-capable role may run against a down server (status down, ok
True). `local_only` dominates `cloud_capable`: a role whose output must come from the local model
(an embedding space, say) has no cloud lane.

Relation to the `Probe` port (`ports.Health`): the same tri-state. A probe's `unknown` (the probe
failed) is this module's dark telemetry, never `down`; `capacity_from` folds a `Health` into a
reading on exactly that rule, so a consumer's breaker that opens on `local_down` never opens
because a probe broke.

Capacity is the physics; a per-category switchboard (`market.GateCache`) is the policy and
composes after it. Neither reads the other.

Invariants:
    - Everything here is pure except what a `CapacityOracle` implementation does, and its `read`
      never raises: a read that fails is a dark reading carrying its reason.
    - A dark reading's `state` is the fail-safe `down`; only `telemetry == "ok"` makes `state`
      meaningful.
    - `classify` never returns a reason for code `ok` and always returns one for every other code.
    - The operator-facing reason strings are the consumer's (`reasons=`); `REASONS` is a neutral
      default.

Two ready parts sit beside the Protocol (ADR-0053): `GatewayOracle`, the reading for a
deployment with no local server (the gateway IS the plane: up when it answers, dark when its probe
broke, never busy), and `InFlight`, an in-process count of calls holding the local server, which a
consumer folds into `busy`.

Rationale: ADR-0045, ADR-0053.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Literal, Protocol

from llm_ports.ports import Health

#: The model server's state, meaningful only while telemetry is `ok`.
State = Literal["up", "busy", "down"]
#: Whether the reading could be taken: `dark` means the probe did not answer.
Telemetry = Literal["ok", "dark"]
#: The view of the server a dashboard shows.
Status = Literal["ok", "warn", "down", "unknown"]
#: The machine label of one admission; the module docstring orders them.
Code = Literal[
    "ok", "work_disabled", "telemetry_dark", "local_down", "gateway_down", "probe_dark", "local_busy", "cloud_lane"
]

#: Every code `classify` can return, in ladder order.
CODES: tuple[Code, ...] = (
    "ok",
    "work_disabled",
    "telemetry_dark",
    "local_down",
    "gateway_down",
    "probe_dark",
    "local_busy",
    "cloud_lane",
)

#: The default operator-facing reason per code; a consumer passes its own wording as `reasons=`.
REASONS: Mapping[str, str | None] = {
    "ok": None,
    "work_disabled": "model work switched off",
    "telemetry_dark": "probe did not answer",
    "local_down": "local model server unreachable",
    "gateway_down": "gateway unreachable",
    "probe_dark": "probe did not answer",
    "local_busy": "local model server busy",
    "cloud_lane": "local model server unavailable; cloud lane",
}


@dataclass(frozen=True, slots=True)
class Capacity:
    """One reading of the model plane.

    Attributes:
        state: `up`, `busy` (already serving), or `down`. A dark reading carries `down`.
        telemetry: `ok`, or `dark` when the server probe did not answer.
        gateway: Whether the gateway answered; None when its probe did not answer.
        work_enabled: Whether the operator's work switch is on; None when it could not be read.
        reason: One line saying why the reading is what it is.
        observed_at: When the reading was taken (aware).
    """

    state: State
    telemetry: Telemetry
    gateway: bool | None
    work_enabled: bool | None
    reason: str
    observed_at: dt.datetime


@dataclass(frozen=True, slots=True)
class Admission:
    """`classify`'s verdict for one role.

    Attributes:
        ok: Whether the role may run now.
        status: The view of the server (`ok`, `warn`, `down`, `unknown`).
        code: The machine label (a gauge label, an event field).
        reason: The operator-facing reason; None exactly when `code` is `ok`.
    """

    ok: bool
    status: Status
    code: Code
    reason: str | None


class CapacityOracle(Protocol):
    """The seam every capacity gate reads. Implementations do the I/O."""

    async def read(self) -> Capacity:
        """Take (or return a cached) reading. Never raises: a failed read is a dark `Capacity`.

        Returns:
            The current reading.
        """
        ...


class TransitionLog:
    """Answers "did (state, telemetry) just flip?", so an oracle logs one event per transition.

    Pure bookkeeping; the oracle owns the logger.

    Attributes:
        last: The (state, telemetry) of the previous reading; None before the first.
    """

    last: tuple[str, str] | None

    def __init__(self) -> None:
        """Start with no reading seen."""
        self.last = None

    def flipped(self, cap: Capacity) -> tuple[str, str] | None:
        """Record a reading and say whether it changed (state, telemetry).

        Args:
            cap: The new reading.

        Returns:
            The previous (state, telemetry) when it differs (`("none", "none")` on the first
            reading); None when nothing changed. Never raises.
        """
        now = (cap.state, cap.telemetry)
        if now == self.last:
            return None
        prev, self.last = self.last, now
        return prev or ("none", "none")


def observe(
    local: bool | None,
    gateway: bool | None,
    work_enabled: bool | None,
    *,
    busy: bool = False,
    reason: str | None = None,
    now: dt.datetime | None = None,
) -> Capacity:
    """Fold three probe answers into one reading.

    Args:
        local: Whether the model server answered: None = its probe did not answer (dark),
            False = it answered and the server is not there, True = reachable.
        gateway: The gateway probe's answer, None when it did not answer.
        work_enabled: The work switch, None when it could not be read.
        busy: With `local` True, whether the server is already serving.
        reason: The reading's reason; a default names the state.
        now: The reading's time; the current UTC time when omitted.

    Returns:
        The reading. Never raises.
    """
    at = now or dt.datetime.now(dt.UTC)
    if local is None:
        return Capacity("down", "dark", gateway, work_enabled, reason or "server probe did not answer", at)
    if local is False:
        return Capacity("down", "ok", gateway, work_enabled, reason or "server unreachable", at)
    state: State = "busy" if busy else "up"
    return Capacity(state, "ok", gateway, work_enabled, reason or state, at)


def _answered(health: Health | None) -> bool | None:
    if health is None or health.state == "unknown":
        return None
    return health.state == "up"


def capacity_from(
    local: Health,
    *,
    gateway: Health | None,
    work_enabled: bool | None,
    busy: bool = False,
    now: dt.datetime | None = None,
) -> Capacity:
    """Fold `Probe` answers into one reading: `unknown` is dark telemetry, never `down`.

    Args:
        local: The model server's probe answer.
        gateway: The gateway's probe answer; None when there is no gateway probe (read as dark).
        work_enabled: The work switch, None when it could not be read.
        busy: With `local` up, whether the server is already serving.
        now: The reading's time; the current UTC time when omitted.

    Returns:
        The reading, its reason taken from `local.reason` when the server is not up. Never raises.
    """
    return observe(_answered(local), _answered(gateway), work_enabled, busy=busy, reason=local.reason, now=now)


#: code -> (ok, status). `cloud_lane` has no fixed status: the view still describes the server.
_VERDICT: Mapping[str, tuple[bool, Status | None]] = {
    "ok": (True, "ok"),
    "work_disabled": (False, "ok"),
    "telemetry_dark": (False, "unknown"),
    "local_down": (False, "down"),
    "gateway_down": (False, "warn"),
    "probe_dark": (False, "unknown"),
    "local_busy": (False, "ok"),
    "cloud_lane": (True, None),
}


def _code(cap: Capacity, cloud: bool, local_only: bool) -> tuple[Code, str | None]:
    if cap.work_enabled is False:
        return "work_disabled", None
    if cap.telemetry == "dark":
        return "telemetry_dark", cap.reason
    if cap.state == "down":
        return ("cloud_lane" if cloud else "local_down"), None
    if not local_only and cap.gateway is False:
        return "gateway_down", None
    if not local_only and cap.gateway is None:
        return "probe_dark", "gateway probe did not answer"
    if cap.work_enabled is None:
        return "probe_dark", "work switch did not read"
    if cap.state == "busy":
        return ("cloud_lane" if cloud else "local_busy"), None
    return "ok", None


def classify(
    cap: Capacity,
    *,
    cloud_capable: bool = False,
    local_only: bool = False,
    reasons: Mapping[str, str | None] = REASONS,
) -> Admission:
    """Turn a reading into one role's admission (the ladder in the module docstring).

    Args:
        cap: The reading.
        cloud_capable: Whether the role may run on a cloud lane when the server is down or busy.
        local_only: Whether the role must run on the local server; skips the gateway rungs and
            dominates `cloud_capable`.
        reasons: The operator-facing reason per code; a code it lacks falls back to `REASONS`.

    Returns:
        The admission. Never raises.
    """
    code, detail = _code(cap, cloud_capable and not local_only, local_only)
    ok, status = _VERDICT[code]
    reason = None if code == "ok" else detail or reasons.get(code) or REASONS[code]
    return Admission(ok, status or ("down" if cap.state == "down" else "ok"), code, reason)


#: Called once per (state, telemetry) flip with the previous pair and the new reading.
FlipHook = Callable[[tuple[str, str], Capacity], None]


class GatewayOracle:
    """A `CapacityOracle` for a deployment whose whole model plane is a gateway (no local server).

    "Is the server there?" collapses to "is the gateway there?": `state` is `up` when the gateway
    probe says `up`, `down` when it says `down`, and the reading is dark when the probe answered
    `unknown` or raised. There is no `busy` (a cloud plane has no single server to be busy).
    `gateway` mirrors the answer, so `classify`'s gateway rung never contradicts its server rung.

    The work switch is read on its own: a switch that raises is `work_enabled=None`, never a dark
    server. `on_flip` is required, so a consumer cannot wire the oracle without naming where a
    flip lands; it is called once per (state, telemetry) change, never per read, and an exception
    it raises is swallowed (a broken logger must not turn a reading into an error).

    Attributes:
        transitions: The flip bookkeeping (`TransitionLog`).
    """

    def __init__(
        self,
        gateway: Callable[[], Awaitable[Health]],
        work_enabled: Callable[[], Awaitable[bool]],
        *,
        on_flip: FlipHook,
    ) -> None:
        """Bind the probes.

        Args:
            gateway: Asks the gateway once (a `Probe.probe`, say); `unknown` = the probe broke.
            work_enabled: Reads the operator's work switch.
            on_flip: Called with (previous (state, telemetry), new reading) on each flip.
        """
        self._gateway = gateway
        self._work_enabled = work_enabled
        self._on_flip = on_flip
        self.transitions: TransitionLog = TransitionLog()

    async def read(self) -> Capacity:
        """Take one reading. Never raises.

        Returns:
            `up`/`down` with telemetry `ok` when the gateway answered; a dark reading naming why
            when it did not.
        """
        try:
            work: bool | None = bool(await self._work_enabled())
        except Exception:
            work = None
        try:
            health = await self._gateway()
        except Exception as exc:
            cap = observe(None, None, work, reason=f"gateway probe broke: {type(exc).__name__}")
        else:
            if health.state == "unknown":
                cap = observe(None, None, work, reason=f"gateway probe broke: {health.reason or 'no reason'}")
            else:
                up = health.state == "up"
                why = "gateway up" if up else f"gateway unreachable: {health.reason or 'no reason'}"
                cap = observe(up, up, work, reason=why)
        prev = self.transitions.flipped(cap)
        if prev is not None:
            with suppress(Exception):  # the hook is telemetry; a reading must still return
                self._on_flip(prev, cap)
        return cap


class InFlight:
    """How many calls are holding the local model server right now, counted in-process.

    No single queue sees every call to a local server, so each client takes a `lease` around the
    call and a scheduler that wants the server only when it is idle reads `count` (fold `count > 0`
    into `observe(busy=...)`). One instance per process per server. Safe under asyncio without a
    lock: the increments and decrements have no await between them. Not thread-safe.

    Attributes:
        count: Leases held now (never negative).
    """

    def __init__(self) -> None:
        """Start at zero."""
        self._n = 0

    @property
    def count(self) -> int:
        """Leases held now."""
        return self._n

    @asynccontextmanager
    async def lease(self) -> AsyncIterator[None]:
        """Hold one lease for the body; released however the body ends (cancellation included).

        Yields:
            None.
        """
        self._n += 1
        try:
            yield
        finally:
            self._n -= 1


__all__ = [
    "CODES",
    "REASONS",
    "Admission",
    "Capacity",
    "CapacityOracle",
    "Code",
    "FlipHook",
    "GatewayOracle",
    "InFlight",
    "State",
    "Status",
    "Telemetry",
    "TransitionLog",
    "capacity_from",
    "classify",
    "observe",
]
