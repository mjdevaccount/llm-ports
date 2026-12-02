"""`market.capacity`: one classify, every cell of the matrix, no I/O.

Matrix: state up|busy|down x telemetry ok|dark x cloud_capable x local_only = 24 cells, each pinned
to (ok, status, code) by hand below: a table, not a re-derivation. Then the rungs the matrix holds
fixed (gateway, work switch), the view ladder through `observe`, and `capacity_from` over `Health`.
"""

from __future__ import annotations

import datetime as dt
import itertools

import pytest

from llm_ports.market import capacity as capacity_mod
from llm_ports.market.capacity import (
    CODES,
    REASONS,
    Admission,
    Capacity,
    CapacityOracle,
    State,
    Telemetry,
    TransitionLog,
    capacity_from,
    classify,
    observe,
)
from llm_ports.ports import Health

T0 = dt.datetime(2030, 1, 2, 14, 0, tzinfo=dt.UTC)


def cap(state: State, telemetry: Telemetry = "ok", gateway: bool | None = True, work: bool | None = True) -> Capacity:
    return Capacity(state, telemetry, gateway, work, "test", T0)


def _expected(state: str, telemetry: str, cloud_capable: bool, local_only: bool) -> tuple[bool, str, str]:
    """The hand-written truth table. `cloud` = a cloud-capable role that is NOT local-only."""
    cloud = cloud_capable and not local_only
    if telemetry == "dark":
        return (False, "unknown", "telemetry_dark")
    if state == "down":
        return (True, "down", "cloud_lane") if cloud else (False, "down", "local_down")
    if state == "busy":
        return (True, "ok", "cloud_lane") if cloud else (False, "ok", "local_busy")
    return (True, "ok", "ok")


STATES: tuple[State, ...] = ("up", "busy", "down")
TELEMETRIES: tuple[Telemetry, ...] = ("ok", "dark")
MATRIX = list(itertools.product(STATES, TELEMETRIES, (False, True), (False, True)))


def test_the_matrix_has_every_cell() -> None:
    assert len(MATRIX) == 24


@pytest.mark.parametrize(
    ("state", "telemetry", "cloud_capable", "local_only"),
    MATRIX,
    ids=[f"{s}-{t}-cc{int(c)}-lo{int(b)}" for s, t, c, b in MATRIX],
)
def test_classify_matrix(state: State, telemetry: Telemetry, cloud_capable: bool, local_only: bool) -> None:
    adm = classify(cap(state, telemetry), cloud_capable=cloud_capable, local_only=local_only)
    assert isinstance(adm, Admission)
    assert (adm.ok, adm.status, adm.code) == _expected(state, telemetry, cloud_capable, local_only)
    if adm.code == "ok":
        assert adm.reason is None, "a clean ok carries no reason"
    else:
        assert adm.reason, "every other admission names its reason"


def test_every_code_has_a_default_reason_and_is_listed() -> None:
    codes = {classify(cap(s, t), cloud_capable=c, local_only=b).code for s, t, c, b in MATRIX}
    codes |= {"work_disabled", "gateway_down", "probe_dark"}
    assert codes == set(CODES) == set(REASONS)


# ---- the rungs the matrix holds fixed ----------------------------------------------------------


def test_operator_off_outranks_a_dark_reading_and_a_cloud_lane() -> None:
    for state, tel in itertools.product(STATES, TELEMETRIES):
        adm = classify(cap(state, tel, work=False), cloud_capable=True)
        assert (adm.ok, adm.status, adm.code) == (False, "ok", "work_disabled")


def test_a_dead_gateway_is_warn_for_gateway_routed_roles_only() -> None:
    adm = classify(cap("up", gateway=False))
    assert (adm.ok, adm.status, adm.code) == (False, "warn", "gateway_down")
    direct = classify(cap("up", gateway=False), local_only=True)
    assert (direct.ok, direct.code) == (True, "ok")


@pytest.mark.parametrize("gateway", [False, None])
@pytest.mark.parametrize("state", ["up", "busy"])
def test_local_only_admission_never_depends_on_the_gateway(state: State, gateway: bool | None) -> None:
    adm = classify(cap(state, gateway=gateway), local_only=True)
    assert adm.code == ("ok" if state == "up" else "local_busy")
    assert adm.ok is (state == "up")


def test_a_gateway_probe_that_broke_is_unknown_never_a_false_green() -> None:
    adm = classify(cap("up", gateway=None))
    assert (adm.ok, adm.status, adm.code) == (False, "unknown", "probe_dark")
    assert classify(cap("up", gateway=None), local_only=True).ok is True


def test_an_unread_work_switch_is_unknown() -> None:
    adm = classify(cap("up", work=None))
    assert (adm.ok, adm.status, adm.code) == (False, "unknown", "probe_dark")
    assert classify(cap("up", work=None), local_only=True).code == "probe_dark"


def test_a_down_server_outranks_the_gateway_rungs() -> None:
    assert classify(cap("down", gateway=None)).code == "local_down"
    assert classify(cap("down", gateway=False)).code == "local_down"


def test_a_dark_reading_carries_its_own_reason() -> None:
    adm = classify(Capacity("down", "dark", True, True, "status endpoint did not answer", T0))
    assert adm.reason == "status endpoint did not answer"


def test_the_consumer_names_the_reasons_and_a_missing_one_falls_back() -> None:
    mine = {"local_down": "the server in the closet is off"}
    assert classify(cap("down"), reasons=mine).reason == "the server in the closet is off"
    assert classify(cap("busy"), reasons=mine).reason == REASONS["local_busy"]
    assert classify(cap("up"), reasons={"ok": "should never show"}).reason is None


# ---- observe: three probe answers fold into one reading ---------------------------------------


def test_observe_maps_none_to_dark_and_false_to_down() -> None:
    dark = observe(None, True, True, now=T0)
    assert (dark.state, dark.telemetry) == ("down", "dark") and dark.observed_at == T0
    down = observe(False, True, True, now=T0)
    assert (down.state, down.telemetry) == ("down", "ok")
    assert (observe(True, True, True).state, observe(True, True, True, busy=True).state) == ("up", "busy")


def test_observe_stamps_now_when_not_given() -> None:
    before = dt.datetime.now(dt.UTC)
    assert observe(True, True, True).observed_at >= before


def _view(local: bool | None, gateway: bool | None, work: bool | None) -> tuple[str, str | None]:
    adm = classify(observe(local, gateway, work))
    return adm.status, adm.reason


def test_view_operator_off_is_ok_and_outranks_a_dark_server() -> None:
    assert _view(False, False, False) == ("ok", REASONS["work_disabled"])
    assert _view(None, None, False) == ("ok", REASONS["work_disabled"])


def test_view_an_unreachable_server_is_down_whatever_the_gateway_says() -> None:
    for gw in (True, False, None):
        assert _view(False, gw, True) == ("down", REASONS["local_down"])


def test_view_a_reachable_server_behind_a_dead_gateway_is_warn() -> None:
    assert _view(True, False, True) == ("warn", REASONS["gateway_down"])


def test_view_all_green_is_ok_with_no_reason() -> None:
    assert _view(True, True, True) == ("ok", None)


@pytest.mark.parametrize(("local", "gateway", "work"), [(None, True, True), (True, None, True), (True, True, None)])
def test_view_a_probe_that_did_not_answer_is_unknown(
    local: bool | None, gateway: bool | None, work: bool | None
) -> None:
    status, reason = _view(local, gateway, work)
    assert status == "unknown" and reason


# ---- capacity_from: the Probe port's tri-state, same rule ---------------------------------------


def test_capacity_from_reads_unknown_as_dark_never_down() -> None:
    r = capacity_from(Health("unknown", reason="probe timed out"), gateway=Health("up"), work_enabled=True, now=T0)
    assert (r.state, r.telemetry, r.reason) == ("down", "dark", "probe timed out")
    assert classify(r).code == "telemetry_dark"


def test_capacity_from_maps_down_and_up_and_a_missing_gateway() -> None:
    down = capacity_from(Health("down", reason="connection refused"), gateway=Health("up"), work_enabled=True)
    assert (down.state, down.telemetry, down.reason) == ("down", "ok", "connection refused")
    up = capacity_from(Health("up"), gateway=Health("down"), work_enabled=True, busy=True)
    assert (up.state, up.gateway) == ("busy", False)
    no_gw = capacity_from(Health("up"), gateway=None, work_enabled=True)
    assert no_gw.gateway is None and classify(no_gw, local_only=True).code == "ok"
    assert capacity_from(Health("up"), gateway=Health("unknown"), work_enabled=True).gateway is None


# ---- TransitionLog: one event per flip, none per tick -------------------------------------------


def test_transition_log_fires_on_first_reading_and_on_flips_only() -> None:
    t = TransitionLog()
    assert t.flipped(cap("up")) == ("none", "none")
    assert t.flipped(cap("up")) is None
    assert t.flipped(cap("busy")) == ("up", "ok")
    assert t.flipped(cap("busy", "dark")) == ("busy", "ok")
    assert t.flipped(cap("busy", "dark")) is None
    assert t.last == ("busy", "dark")


def test_an_oracle_is_anything_with_an_async_read() -> None:
    class Fixed:
        async def read(self) -> Capacity:
            return cap("up")

    oracle: CapacityOracle = Fixed()
    assert oracle is not None
    assert capacity_mod.__all__
