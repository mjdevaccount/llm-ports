"""adapters.fastapi: the grounder server. The client half (`adapters.http.HttpGrounder`) is driven against
it, so the wire both halves speak is proven end to end, and the load's three states are each read
from `/health`."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from llm_ports.adapters.fastapi import ERROR_CHARS, grounder_app
from llm_ports.adapters.http import HttpGrounder
from llm_ports.adapters.http.grounder import GrounderUnavailable
from llm_ports.ports import Chunk, Claim, GroundingVerdict
from tests.market._events import Events


class Echo:
    """Supported when the claim's text appears in a span; records what it was asked."""

    checker = "echo-checker"

    def __init__(self) -> None:
        self.seen: list[tuple[Claim, list[Chunk]]] = []

    def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
        self.seen.append((claim, list(spans)))
        hit = any(claim.text in s.text for s in spans)
        return GroundingVerdict(
            supported=hit, reason="found" if hit else "absent", score=0.9 if hit else 0.1, checker=self.checker
        )


def test_the_client_half_reads_the_server_half() -> None:
    g = Echo()
    with TestClient(grounder_app(g, model="m-1")) as tc:
        client = HttpGrounder("http://testserver", client=tc)
        spans = [Chunk(id="a", title="T", text="the sky is blue"), Chunk(id="b", text="grass")]
        v = client.verdict(Claim("sky is blue", ("a", "b")), spans)
    assert v == GroundingVerdict(supported=True, reason="found", score=0.9, checker="echo-checker")
    assert client.checker == "echo-checker"
    claim, seen = g.seen[0]
    assert claim.text == "sky is blue" and claim.evidence_ids == ("a", "b")
    assert [(s.id, s.title, s.text) for s in seen] == [("a", "T", "the sky is blue"), ("b", "", "grass")]


def test_health_is_ok_with_a_grounder_given_and_names_the_model() -> None:
    with TestClient(grounder_app(Echo(), model="m-1")) as tc:
        r = tc.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "checker": "echo-checker", "model": "m-1", "loaded": True, "error": None}


def test_a_slow_load_is_loading_and_verdict_is_503_never_a_guess() -> None:
    release = threading.Event()
    events = Events()

    def load() -> Echo:
        release.wait(5)
        return Echo()

    with TestClient(grounder_app(loader=load, on_event=events)) as tc:
        r = tc.get("/health")
        assert r.status_code == 503 and r.json()["detail"]["status"] == "loading"
        v = tc.post("/verdict", json={"claim": "x", "spans": []})
        assert v.status_code == 503 and v.json()["detail"] == {"status": "loading", "error": None}
        with pytest.raises(GrounderUnavailable):
            HttpGrounder("http://testserver", client=tc).verdict(Claim("x"), [])
        release.set()
        for _ in range(200):
            if tc.get("/health").status_code == 200:
                break
            threading.Event().wait(0.01)
        assert tc.get("/health").json()["loaded"] is True
    assert events.seen == [(logging.INFO, "grounder_loaded", {"checker": "echo-checker"})]


def test_a_failed_load_is_a_health_verdict_and_an_event_never_a_dead_process() -> None:
    events = Events()

    def load() -> Echo:
        raise RuntimeError("weights missing " + "x" * 500)

    with TestClient(grounder_app(loader=load, on_event=events)) as tc:
        for _ in range(200):
            if tc.get("/health").json()["detail"]["status"] == "failed":
                break
            threading.Event().wait(0.01)
        body = tc.get("/health").json()["detail"]
        assert body["status"] == "failed" and body["loaded"] is False
        assert body["error"].startswith("RuntimeError: weights missing") and len(body["error"]) == ERROR_CHARS
        assert tc.post("/verdict", json={"claim": "x", "spans": []}).status_code == 503
    assert events.seen == [(logging.ERROR, "grounder_load_failed", {"error": body["error"]})]


def test_a_given_grounder_is_served_and_the_loader_never_runs() -> None:
    def load() -> Echo:
        raise AssertionError("loader called")

    with TestClient(grounder_app(Echo(), loader=load)) as tc:
        assert tc.get("/health").status_code == 200


def test_a_bad_body_is_422() -> None:
    with TestClient(grounder_app(Echo())) as tc:
        assert tc.post("/verdict", json={"claim": "", "spans": []}).status_code == 422
        assert tc.post("/verdict", json={"spans": []}).status_code == 422


def test_no_grounder_and_no_loader_is_refused_at_build() -> None:
    with pytest.raises(ValueError, match="grounder or a loader"):
        grounder_app()


class Overlap:
    """Counts how many `verdict` calls are inside at once and keeps the most it saw."""

    checker = "overlap"

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.inside = 0
        self.most = 0
        self.calls = 0

    def verdict(self, claim: Claim, spans: Sequence[Chunk]) -> GroundingVerdict:
        with self._guard:
            self.inside += 1
            self.calls += 1
            self.most = max(self.most, self.inside)
        time.sleep(0.05)  # long enough that unserialized calls overlap
        with self._guard:
            self.inside -= 1
        return GroundingVerdict(supported=True, checker=self.checker)


def test_the_server_runs_one_inference_at_a_time() -> None:
    """Six concurrent requests reach the grounder one at a time: the model is not re-entrant."""
    g = Overlap()
    with TestClient(grounder_app(g, model="m-1")) as tc:
        client = HttpGrounder("http://testserver", client=tc)
        spans = [Chunk(id="a", text="x")]
        with ThreadPoolExecutor(max_workers=6) as pool:
            got = list(pool.map(lambda _: client.verdict(Claim("x", ("a",)), spans), range(6)))
    assert [v.supported for v in got] == [True] * 6
    assert g.calls == 6
    assert g.most == 1
