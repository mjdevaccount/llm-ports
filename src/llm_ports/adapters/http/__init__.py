"""Adapters over HTTP (httpx): a reranker, a grounder client, a health probe, a token counter, and transports.

The transports: `IndexOrderedTransport` (index order restored to a batch reply), `FailoverTransport`
(an unreachable primary fails over to a fallback, counted) and `RecordingTransport` (one consumer
record per wire request, held until a streamed reply closes).
"""

from llm_ports._extras import extra

with extra("http"):
    from llm_ports.adapters._index_order import INDEXED_LISTS, IndexOrderedTransport
from llm_ports.adapters.http import failover, grounder, probe, recording, reranker, token_count
from llm_ports.adapters.http.failover import FailoverState, FailoverTransport
from llm_ports.adapters.http.grounder import GrounderUnavailable, HttpGrounder
from llm_ports.adapters.http.probe import PROBE_DEADLINE_S, HttpProbe
from llm_ports.adapters.http.recording import CallOutcome, RecordingTransport
from llm_ports.adapters.http.reranker import HttpReranker
from llm_ports.adapters.http.token_count import HttpTokenCounter

__all__ = [
    "INDEXED_LISTS",
    "PROBE_DEADLINE_S",
    "CallOutcome",
    "FailoverState",
    "FailoverTransport",
    "GrounderUnavailable",
    "HttpGrounder",
    "HttpProbe",
    "HttpReranker",
    "HttpTokenCounter",
    "IndexOrderedTransport",
    "RecordingTransport",
    "failover",
    "grounder",
    "probe",
    "recording",
    "reranker",
    "token_count",
]
