"""A consumer callback that raises never escapes the observation it reports on (ADR-0036).

`guarded_events`, `observe` over a tracer that cannot open, `PortObservation.score`, and the tee's
own event hook. The call path's hooks are tested in `tests/call/test_generate.py`, the adapters'
in their own suites.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pytest

from llm_ports.observability import HOOK_FAILED, TeeTracer, guarded_events, hook_failed, observe
from llm_ports.ports import Generation
from llm_ports.testing import RecordingTracer

LOGGER = "llm_ports.test.guarded"


def _boom(*_a: Any, **_k: Any) -> Any:
    raise RuntimeError("consumer bug")


class _OpenFails:
    def start_generation(self, **_k: Any) -> Generation:
        raise RuntimeError("sink down")


@pytest.fixture
def logged(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    """caplog on `LOGGER`, enabled even when another test's logging config disabled it."""
    monkeypatch.setattr(logging.getLogger(LOGGER), "disabled", False)
    caplog.set_level(logging.INFO, logger=LOGGER)
    return caplog


def test_a_raising_event_hook_is_reported_and_the_event_kept(logged: pytest.LogCaptureFixture) -> None:
    guarded_events(_boom, LOGGER)(logging.WARNING, "llm_call_failed", {"role": "r"})
    assert HOOK_FAILED in logged.text and "llm_call_failed" in logged.text and "consumer bug" in logged.text


def test_no_hook_is_the_stdlib_logger(logged: pytest.LogCaptureFixture) -> None:
    guarded_events(None, LOGGER)(logging.INFO, "hello", {"a": 1})
    assert "hello" in logged.text and HOOK_FAILED not in logged.text


def test_a_working_hook_receives_the_event_unchanged() -> None:
    got: list[tuple[int, str, Mapping[str, Any]]] = []
    guarded_events(lambda lvl, ev, f: got.append((lvl, ev, f)), LOGGER)(logging.INFO, "e", {"k": 1})
    assert got == [(logging.INFO, "e", {"k": 1})]


def test_hook_failed_names_the_hook_and_the_error() -> None:
    got: list[tuple[int, str, Mapping[str, Any]]] = []
    hook_failed(lambda lvl, ev, f: got.append((lvl, ev, f)), "on_ok", RuntimeError("x" * 500))
    ((lvl, ev, fields),) = got
    assert (lvl, ev, fields["hook"]) == (logging.WARNING, HOOK_FAILED, "on_ok")
    assert fields["error"].startswith("RuntimeError: x") and len(fields["error"]) == 200


@pytest.fixture
def sink_log(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> pytest.LogCaptureFixture:
    """caplog on `llm_ports.observability`, where a sink that raised is reported."""
    monkeypatch.setattr(logging.getLogger("llm_ports.observability"), "disabled", False)
    caplog.set_level(logging.WARNING, logger="llm_ports.observability")
    return caplog


async def test_observe_runs_the_block_when_the_tracer_cannot_open(sink_log: pytest.LogCaptureFixture) -> None:
    ran = False
    async with observe(_OpenFails(), name="n", model="m", provider="p", input="i") as obs:  # type: ignore[arg-type]
        ran = True
        obs.update(output="o")
        obs.score(name="s", value=1.0)
    assert ran and HOOK_FAILED in sink_log.text and "start_generation" in sink_log.text and "sink down" in sink_log.text


async def test_score_survives_a_non_numeric_value_and_says_so(sink_log: pytest.LogCaptureFixture) -> None:
    tracer = RecordingTracer()
    async with observe(tracer, name="n", model="m", provider="p", input="i") as obs:
        obs.score(name="s", value="not a number")  # type: ignore[arg-type]
    assert tracer.generations[0].ended is not None
    assert HOOK_FAILED in sink_log.text and "'hook': 'score'" in sink_log.text


def test_a_raising_tee_hook_never_stops_a_later_sink() -> None:
    good = RecordingTracer()
    tee = TeeTracer(_OpenFails(), good, on_event=_boom)  # type: ignore[arg-type]
    gen = tee.start_generation(
        name="n", model="m", provider="p", input="i", metadata={}, session_id=None, prompt_name=None
    )
    gen.end(output="o")
    assert good.generations[0].ended is not None
