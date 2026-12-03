"""`market.capacity` ready parts (ADR-0053): `GatewayOracle` reads a gateway-only plane, `InFlight`
counts leases on the local server. Probes are plain async callables; no I/O."""

from __future__ import annotations

import asyncio

import pytest

from llm_ports.market.capacity import Capacity, CapacityOracle, GatewayOracle, InFlight, classify
from llm_ports.ports import Health


class _Probes:
    def __init__(self) -> None:
        self.health: Health | Exception = Health("up")
        self.work: bool | Exception = True
        self.flips: list[tuple[tuple[str, str], Capacity]] = []

    async def gateway(self) -> Health:
        if isinstance(self.health, Exception):
            raise self.health
        return self.health

    async def work_enabled(self) -> bool:
        if isinstance(self.work, Exception):
            raise self.work
        return self.work

    def oracle(self) -> GatewayOracle:
        return GatewayOracle(self.gateway, self.work_enabled, on_flip=lambda prev, cap: self.flips.append((prev, cap)))


@pytest.fixture
def probes() -> _Probes:
    return _Probes()


def test_the_gateway_oracle_is_a_capacity_oracle(probes: _Probes) -> None:
    oracle: CapacityOracle = probes.oracle()
    assert oracle is not None


async def test_a_live_gateway_is_up_and_mirrors_into_the_gateway_field(probes: _Probes) -> None:
    cap = await probes.oracle().read()
    assert (cap.state, cap.telemetry, cap.gateway, cap.work_enabled) == ("up", "ok", True, True)
    assert classify(cap).code == "ok"


async def test_an_unreachable_gateway_is_down_with_telemetry_ok_and_names_why(probes: _Probes) -> None:
    probes.health = Health("down", reason="connect refused")
    cap = await probes.oracle().read()
    assert (cap.state, cap.telemetry, cap.gateway) == ("down", "ok", False)
    assert "connect refused" in cap.reason
    assert classify(cap).code == "local_down"


async def test_an_unknown_answer_is_dark_never_down(probes: _Probes) -> None:
    probes.health = Health("unknown", reason="probe_error: KeyError")
    cap = await probes.oracle().read()
    assert (cap.state, cap.telemetry, cap.gateway) == ("down", "dark", None)
    assert "KeyError" in cap.reason
    assert classify(cap).code == "telemetry_dark"


async def test_a_raising_probe_is_dark_and_never_reaches_the_caller(probes: _Probes) -> None:
    probes.health = RuntimeError("boom")
    cap = await probes.oracle().read()
    assert cap.telemetry == "dark" and "RuntimeError" in cap.reason
    assert "boom" not in cap.reason  # the type, never the message: an error can quote a credential
    assert cap.work_enabled is True  # the switch is read on its own


async def test_a_raising_work_switch_is_none_not_a_dark_server(probes: _Probes) -> None:
    probes.work = RuntimeError("db gone")
    cap = await probes.oracle().read()
    assert (cap.state, cap.telemetry, cap.work_enabled) == ("up", "ok", None)
    assert classify(cap).code == "probe_dark"


async def test_the_switch_off_outranks_a_dark_gateway(probes: _Probes) -> None:
    probes.work, probes.health = False, Health("unknown")
    assert classify(await probes.oracle().read()).code == "work_disabled"


async def test_flip_hook_fires_once_per_change_never_per_read(probes: _Probes) -> None:
    oracle = probes.oracle()
    await oracle.read()
    await oracle.read()
    probes.health = Health("down", reason="x")
    await oracle.read()
    await oracle.read()
    probes.health = Health("unknown")
    await oracle.read()
    assert [(prev, (c.state, c.telemetry)) for prev, c in probes.flips] == [
        (("none", "none"), ("up", "ok")),
        (("up", "ok"), ("down", "ok")),
        (("down", "ok"), ("down", "dark")),
    ]


async def test_a_raising_flip_hook_never_breaks_the_reading(probes: _Probes) -> None:
    def boom(prev: tuple[str, str], cap: Capacity) -> None:
        raise RuntimeError("logger down")

    cap = await GatewayOracle(probes.gateway, probes.work_enabled, on_flip=boom).read()
    assert cap.state == "up"


def test_the_flip_hook_is_required(probes: _Probes) -> None:
    with pytest.raises(TypeError):
        GatewayOracle(probes.gateway, probes.work_enabled)  # type: ignore[call-arg]


async def test_in_flight_counts_leases_and_releases_on_error_and_cancel() -> None:
    gauge = InFlight()
    assert gauge.count == 0
    async with gauge.lease():
        assert gauge.count == 1
        async with gauge.lease():
            assert gauge.count == 2
        assert gauge.count == 1
    assert gauge.count == 0

    with pytest.raises(ValueError):
        async with gauge.lease():
            raise ValueError
    assert gauge.count == 0

    started = asyncio.Event()

    async def hold() -> None:
        async with gauge.lease():
            started.set()
            await asyncio.sleep(3600)

    task = asyncio.create_task(hold())
    await started.wait()
    assert gauge.count == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gauge.count == 0


async def test_two_gauges_are_independent() -> None:
    a, b = InFlight(), InFlight()
    async with a.lease():
        assert (a.count, b.count) == (1, 0)
