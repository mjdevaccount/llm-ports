"""`adapters.langfuse.client`: the version guard in both directions, the private provider and the
own-span filter (the double-count guard), the guarded mask, and `ServerVersion`'s cache and
last-known fallback."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import httpx
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from pydantic import SecretStr

from llm_ports.adapters.langfuse import client as lc

Events = list[tuple[int, str, Mapping[str, Any]]]


class _Recorder:
    seen: dict[str, Any]

    def __init__(self, **kw: Any) -> None:
        type(self).seen = kw


def _build(monkeypatch: pytest.MonkeyPatch, ver: tuple[int, int] | None, events: Events, **kw: Any) -> Any:
    monkeypatch.setattr(lc, "Langfuse", _Recorder)
    return lc.client(
        "pk",
        SecretStr("sk-secret"),
        "http://lf.test",
        version=lambda _url: ver,
        on_event=lambda lvl, ev, f: events.append((lvl, ev, f)),
        **kw,
    )


@pytest.mark.parametrize(
    ("ver", "built", "said"),
    [
        ((2, 95), False, [lc.SERVER_TOO_OLD]),
        ((4, 58), False, [lc.SERVER_TOO_OLD]),
        ((4, 59), True, []),
        ((5, 0), True, []),
        (None, True, [lc.VERSION_UNREAD]),
    ],
)
def test_the_server_version_decides_whether_a_client_is_built(
    monkeypatch: pytest.MonkeyPatch, ver: tuple[int, int] | None, built: bool, said: list[str]
) -> None:
    events: Events = []
    c = _build(monkeypatch, ver, events)
    assert (c is not None) is built
    assert [e[1] for e in events] == said


def test_the_client_owns_a_private_provider_and_exports_only_its_own_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    _build(monkeypatch, (4, 63), [])
    seen = _Recorder.seen
    assert isinstance(seen["tracer_provider"], TracerProvider)
    assert seen["tracer_provider"] is not otel_trace.get_tracer_provider()
    assert seen["should_export_span"] is lc.is_langfuse_span
    assert seen["secret_key"] == "sk-secret" and seen["mask"] is None


def test_two_builds_get_two_private_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    _build(monkeypatch, (4, 63), [])
    first = _Recorder.seen["tracer_provider"]
    _build(monkeypatch, (4, 63), [])
    assert _Recorder.seen["tracer_provider"] is not first


@pytest.mark.parametrize("key", ["tracer_provider", "should_export_span"])
def test_the_guards_cannot_be_overridden(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    with pytest.raises(TypeError, match=key):
        _build(monkeypatch, (4, 63), [], **{key: object()})


def test_other_options_pass_through(monkeypatch: pytest.MonkeyPatch) -> None:
    _build(monkeypatch, (4, 63), [], flush_at=7)
    assert _Recorder.seen["flush_at"] == 7


def test_the_mask_is_carried_and_a_raising_mask_passes_the_data_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    events: Events = []

    def cut(*, data: Any, **_: Any) -> Any:
        if data == "boom":
            raise ValueError("bad shape")
        return "[cut]"

    _build(monkeypatch, (4, 63), events, mask=cut)
    mask = _Recorder.seen["mask"]
    assert mask(data="password: x") == "[cut]"
    assert mask(data="boom") == "boom"
    assert [(e[0], e[1], dict(e[2])) for e in events] == [(logging.ERROR, lc.MASK_FAILED, {"error": "ValueError"})]


@pytest.mark.parametrize(
    ("raw", "want"),
    [("v4.63.1", (4, 63)), ("4.59", (4, 59)), ("3", None), ("x.y", None), (None, None)],
)
def test_parse_version(raw: object, want: tuple[int, int] | None) -> None:
    assert lc.parse_version(raw) == want


def test_server_version_reads_the_health_route_and_unreadable_is_none() -> None:
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={"status": "OK", "version": "v4.63.0"}))
    assert lc.server_version("http://lf.test/", transport=ok) == (4, 63)
    bad = httpx.MockTransport(lambda r: httpx.Response(503))
    assert lc.server_version("http://lf.test", transport=bad) is None
    assert lc.server_version("http://127.0.0.1:9", timeout_s=0.5) is None


class _Health:
    def __init__(self) -> None:
        self.answer: httpx.Response | Exception = httpx.Response(200, json={"version": "4.63.0"})
        self.calls = 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls += 1
        assert req.url.path == lc.HEALTH_PATH
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def test_server_version_caches_a_good_read_and_falls_back_to_the_last_known_major() -> None:
    h, t = _Health(), [0.0]
    events: Events = []
    sv = lc.ServerVersion(
        "http://lf.test",
        transport=httpx.MockTransport(h),
        clock=lambda: t[0],
        on_event=lambda lvl, ev, f: events.append((lvl, ev, f)),
    )
    assert await sv.major() == 4 and h.calls == 1
    t[0] = 599.0
    assert await sv.major() == 4 and h.calls == 1  # held 600s
    t[0] = 601.0
    h.answer = httpx.ConnectError("down")
    assert await sv.major() == 4 and h.calls == 2  # failed: last known, never unknown
    assert events[-1][1] == lc.VERSION_PROBE_FAILED and events[-1][2]["last_known"] == 4
    t[0] = 650.0
    assert await sv.major() == 4 and h.calls == 2  # fallback held 60s
    t[0] = 662.0
    h.answer = httpx.Response(200, json={"version": "5.1"})
    assert await sv.major() == 5 and h.calls == 3  # re-probed after the fallback window


@pytest.mark.parametrize("answer", [httpx.Response(500), httpx.Response(200, json={"version": "nope"})])
async def test_server_version_with_no_good_read_is_none_and_never_cached(answer: httpx.Response) -> None:
    h = _Health()
    h.answer = answer
    sv = lc.ServerVersion("http://lf.test", transport=httpx.MockTransport(h), on_event=lambda *_: None)
    assert await sv.major() is None
    assert await sv.major() is None and h.calls == 2  # never caches unknown
    sv.clear()
