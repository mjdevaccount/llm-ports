"""Rubric echo: is this line the prompt talking rather than a finding? (extra `[fuzzy]`, rapidfuzz).

A small model asked for findings sometimes returns its own instructions (the field guide, the
rubric) as one of them, verbatim or nearly so. `echoes_rubric` catches that line so it can be
dropped before it ships, and `echo_score` gives the score behind the verdict so a caller can log
near-misses and watch the threshold against its own traffic.

The score is rapidfuzz's `partial_ratio` of the line against the rubric, both lower-cased: the best
alignment of the shorter string inside the longer one, 0..100. A verbatim span of the rubric scores
100 wherever it sits.

Threshold: in the measurement this was lifted from, verbatim echoes of any rubric span scored 100,
while real findings scored 44-77, including findings written in the rubric's own vocabulary.
`ECHO_THRESHOLD` = 90 sits between the two. Re-measure on your own model before you move it.

Invariants:
    - A line shorter than `min_chars` after stripping is never an echo; its score is None (too short
      to judge, not "no match").
    - A blank rubric echoes nothing; its score is None.
    - Case does not change the score.
    - `echoes_rubric(t, r)` is exactly `echo_score(t, r) >= threshold` when the score is known.

Example:
    if echoes_rubric(claim.why, FIELD_GUIDE):
        dropped.append(claim)  # the prompt talking, not a finding
"""

from __future__ import annotations

from llm_ports._extras import extra

with extra("fuzzy"):
    from rapidfuzz import fuzz

__all__ = ["ECHO_THRESHOLD", "MIN_CHARS", "echo_score", "echoes_rubric"]

#: The score at and above which a line is the rubric talking.
ECHO_THRESHOLD = 90.0
#: Below this many characters (stripped) a line is too short to be judged an echo.
MIN_CHARS = 20


def echo_score(text: str | None, rubric: str, *, min_chars: int = MIN_CHARS) -> float | None:
    """How closely `text` repeats some span of `rubric`, 0..100; None when it cannot be judged."""
    t = (text or "").strip()
    if len(t) < min_chars or not rubric.strip():
        return None
    return float(fuzz.partial_ratio(t.lower(), rubric.lower()))


def echoes_rubric(
    text: str | None,
    rubric: str,
    *,
    threshold: float = ECHO_THRESHOLD,
    min_chars: int = MIN_CHARS,
) -> bool:
    """True when `text` repeats the rubric closely enough to be the prompt, not a finding."""
    score = echo_score(text, rubric, min_chars=min_chars)
    return score is not None and score >= threshold
