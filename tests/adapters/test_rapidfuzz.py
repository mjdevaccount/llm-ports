"""rapidfuzz adapter: rubric echo. Both directions matter: a verbatim rubric span must be caught, and a
real finding written in the rubric's own vocabulary must pass, or the guard drops honest work."""

from __future__ import annotations

import pytest

from llm_ports.adapters.rapidfuzz import ECHO_THRESHOLD, MIN_CHARS, echo_score, echoes_rubric

RUBRIC = (
    "Field guide. Name the one change that matters most and why it matters. "
    "Prefer a measured shift over a guess. Cite the line of the source you read it from. "
    "If nothing changed, say so plainly rather than inventing a finding."
)


def test_a_verbatim_span_of_the_rubric_is_an_echo_wherever_it_sits() -> None:
    assert echoes_rubric("Prefer a measured shift over a guess.", RUBRIC)
    assert echo_score("Cite the line of the source you read it from", RUBRIC) == 100.0


def test_case_does_not_hide_an_echo() -> None:
    assert echoes_rubric("PREFER A MEASURED SHIFT OVER A GUESS.", RUBRIC)


def test_a_finding_in_the_rubrics_vocabulary_is_not_an_echo() -> None:
    finding = "The warehouse backlog doubled since Tuesday, a measured shift in the source's third table."
    score = echo_score(finding, RUBRIC)
    assert score is not None and score < ECHO_THRESHOLD
    assert not echoes_rubric(finding, RUBRIC)


@pytest.mark.parametrize("text", [None, "", "   ", "Prefer a guess."])
def test_a_line_too_short_to_judge_has_no_score_and_is_never_an_echo(text: str | None) -> None:
    assert text is None or len(text.strip()) < MIN_CHARS
    assert echo_score(text, RUBRIC) is None
    assert not echoes_rubric(text, RUBRIC)


def test_a_blank_rubric_echoes_nothing() -> None:
    assert echo_score("Prefer a measured shift over a guess.", "  ") is None
    assert not echoes_rubric("Prefer a measured shift over a guess.", "")


def test_threshold_and_min_chars_are_the_callers() -> None:
    near = "Prefer a measured change over a guess."
    score = echo_score(near, RUBRIC)
    assert score is not None
    assert echoes_rubric(near, RUBRIC, threshold=score) and not echoes_rubric(near, RUBRIC, threshold=score + 0.1)
    assert echoes_rubric("over a guess.", RUBRIC, min_chars=5)
