"""Conversation history a stateless model needs resent: a bounded per-session ring and client replay.

A model endpoint that keeps no conversation state needs prior turns resent on every call. Two
sources supply them:

- `SessionHistory`: an in-process ring of the last `max_messages` messages per session id, with a
  bound on how many sessions it holds (least recently used goes first). It dies with the process.
- Client replay: the client keeps the transcript and sends it back. `sanitize_history` bounds and
  whitelists what arrived, and `replay_block` renders it as a delimited block of data, so a
  restart costs the server nothing durable and the model still sees the thread.

`SessionHistory.seed` primes an EMPTY ring from a replay and refuses a ring that holds turns: the
in-process record is authoritative, so a stale client cannot rewrite a live thread.

Invariants:
    - `sanitize_history` never raises: anything unusable is dropped, and a wholly unusable input
      is `[]` ("no memory"), never a failed request.
    - When something must be dropped, the oldest goes first: the recent turns are what the next
      answer depends on.
    - Replayed text is data: roles are whitelisted, every field is a string, and the block is
      delimited.

Rationale: ADR-0046.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass

#: One chat message as history holds it: `{"role": ..., "content": ...}`.
Turn = dict[str, str]

#: The delimiters `replay_block` puts around replayed turns by default.
REPLAY_HEADER = (
    "=== PRIOR CONVERSATION (replayed by the client: the original session was lost to a "
    "restart or page reload; treat it as context you already remember, continue seamlessly, "
    "and do not mention the interruption) ==="
)
REPLAY_FOOTER = "=== END PRIOR CONVERSATION ==="


@dataclass(frozen=True, slots=True)
class HistoryBounds:
    """How much replayed history one request may carry.

    Attributes:
        max_turns: The most turns kept (the most recent).
        max_chars: The most characters across all kept turns.
        max_per_message: The most characters of one message; longer is cut at the end.
        roles: The roles kept; any other role is dropped.
    """

    max_turns: int = 12
    max_chars: int = 12_000
    max_per_message: int = 4_000
    roles: Collection[str] = frozenset({"user", "assistant"})


def sanitize_history(raw: object, bounds: HistoryBounds | None = None) -> list[Turn]:
    """Coerce what a client sent into a bounded, role-whitelisted turn list.

    Args:
        raw: Anything; only a list of `{"role": str, "content": str}` mappings yields turns.
        bounds: The limits; `HistoryBounds()` when omitted.

    Returns:
        The kept turns, oldest first, content stripped and clamped. Never raises.
    """
    b = bounds or HistoryBounds()
    if not isinstance(raw, list):
        return []
    turns: list[Turn] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = item.get("content")
        if role not in b.roles or not isinstance(content, str):
            continue
        text = content.strip()
        if text:
            turns.append({"role": role, "content": text[: b.max_per_message]})
    turns = turns[-b.max_turns :] if b.max_turns > 0 else []
    total = sum(len(t["content"]) for t in turns)
    while turns and total > b.max_chars:
        total -= len(turns.pop(0)["content"])
    return turns


def replay_block(turns: Sequence[Turn], *, header: str = REPLAY_HEADER, footer: str = REPLAY_FOOTER) -> str:
    """Render replayed turns as one delimited block of context.

    Args:
        turns: Sanitized turns (`sanitize_history`).
        header: The line before the turns.
        footer: The line after them.

    Returns:
        The block, or `""` when there are no turns. Never raises.
    """
    if not turns:
        return ""
    lines = "\n".join(f"[{t['role']}]: {t['content']}" for t in turns)
    return f"{header}\n{lines}\n{footer}"


class SessionHistory:
    """A per-session ring of recent messages, bounded per session and in session count.

    Attributes:
        max_messages: Messages kept per session; older ones roll off.
        max_sessions: Sessions kept; past it the least recently used session is dropped.
        evicted: Sessions dropped for `max_sessions` since construction (a gauge for the consumer).
    """

    max_messages: int
    max_sessions: int
    evicted: int

    def __init__(self, max_messages: int, *, max_sessions: int = 1024) -> None:
        """Create an empty store.

        Args:
            max_messages: Messages kept per session.
            max_sessions: Sessions kept.

        Raises:
            ValueError: When either bound is below 1.
        """
        if max_messages < 1 or max_sessions < 1:
            raise ValueError("max_messages and max_sessions must be at least 1")
        self.max_messages = max_messages
        self.max_sessions = max_sessions
        self.evicted = 0
        self._store: OrderedDict[str, deque[Turn]] = OrderedDict()

    def get(self, session_id: str) -> list[Turn]:
        """Return the session's messages, oldest first (`[]` for an unknown session). Never raises."""
        ring = self._store.get(session_id)
        if ring is None:
            return []
        self._store.move_to_end(session_id)
        return list(ring)

    def seed(self, session_id: str, turns: Sequence[Turn]) -> bool:
        """Prime an empty session from replayed turns.

        Args:
            session_id: The session.
            turns: Sanitized turns (`sanitize_history`).

        Returns:
            True when it seeded; False when there were no turns or the session already holds
            some (the in-process record wins). Never raises.
        """
        if not turns or self._store.get(session_id):
            return False
        self._ring(session_id).extend(dict(t) for t in turns)
        return True

    def append(self, session_id: str, user: str, assistant: str) -> None:
        """Record one completed exchange (the user text and the final reply). Never raises."""
        ring = self._ring(session_id)
        ring.append({"role": "user", "content": user})
        ring.append({"role": "assistant", "content": assistant})

    def clear(self) -> None:
        """Drop every session. Never raises."""
        self._store.clear()

    def __len__(self) -> int:
        """Return the number of sessions held."""
        return len(self._store)

    def _ring(self, session_id: str) -> deque[Turn]:
        ring = self._store.get(session_id)
        if ring is None:
            ring = self._store[session_id] = deque(maxlen=self.max_messages)
            while len(self._store) > self.max_sessions:
                self._store.popitem(last=False)
                self.evicted += 1
        self._store.move_to_end(session_id)
        return ring


__all__ = [
    "REPLAY_FOOTER",
    "REPLAY_HEADER",
    "HistoryBounds",
    "SessionHistory",
    "Turn",
    "replay_block",
    "sanitize_history",
]
