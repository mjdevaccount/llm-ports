"""numbers: the one digit-run and spelled-number read every grader and validator shares."""

from __future__ import annotations

from typing import Any

import pytest

from llm_ports.grounding import numbers


def test_digits_drops_thousands_separators_and_keeps_decimals() -> None:
    assert numbers.digits("up 4.1B, 7,773.95 and 500") == {"4.1", "7773.95", "500"}
    assert numbers.digits("") == set() and numbers.digits(None) == set()  # type: ignore[arg-type]


def test_a_digit_run_is_compared_by_value_so_trailing_zeros_never_fail_an_honest_figure() -> None:
    assert numbers.canon("2.20") == "2.2" and numbers.canon("7.0") == "7"
    assert numbers.canon("1,234.50") == "1234.5" and numbers.canon("100") == "100"
    assert numbers.digits("peak 2.20, held 7.0") == {"2.2", "7"}
    assert numbers.uncited("peak 2.20", [("", "peak_px 2.2")]) == []


def test_spelled_catches_number_words_and_their_fragments() -> None:
    assert numbers.spelled("Nine one point seven million") == {"nine", "seven", "million"}
    assert numbers.spelled("an ighteen-year high, from ills to ills") == {"ighteen", "ills"}
    assert numbers.spelled("eighty eight") == {"eighty", "eight"}
    assert numbers.spelled("the night is light") == set()


def test_redact_fills_every_number_with_the_callers_hole() -> None:
    assert numbers.redact("Net at 580.5, up 3%", hole="[n]") == "Net at [n], up [n]%"


@pytest.mark.parametrize(
    ("text", "copied"),
    [
        ("revenue of [n] this year", "[n]"),
        ("up [n]% on the week", "[n]"),
        ("priced at $n a unit", "$n"),
        ("guidance for Qn was cut", "Qn"),
        ("a nB charge", "nB"),
        ("down n% since", "n%"),
        ("an nM loss", "nM"),
    ],
)
def test_hole_echo_names_the_copied_hole_and_the_bare_letter_where_a_figure_stood(text: str, copied: str) -> None:
    assert numbers.hole_echo(text, hole="[n]") == copied


@pytest.mark.parametrize(
    "text",
    ["nothing copied here", "a banner in Boston", "nominal and n-gram and naM", "", None, "Q1 was 4.1B"],
)
def test_hole_echo_passes_words_that_merely_contain_the_letter(text: str | None) -> None:
    assert numbers.hole_echo(text, hole="[n]") is None  # type: ignore[arg-type]


def test_hole_echo_round_trips_redact() -> None:
    redacted = numbers.redact("Net at 580.5, up 3%", hole="[n]")
    assert numbers.hole_echo(redacted, hole="[n]") == "[n]"
    assert numbers.hole_echo("Net was steady", hole="[n]") is None


def test_hole_echo_on_an_unbracketed_hole_reads_only_the_hole() -> None:
    assert numbers.hole_echo("value <num> here", hole="<num>") == "<num>"
    assert numbers.hole_echo("$n and nB", hole="<num>") is None


def test_loose_names_every_unlicensed_figure_in_order_with_repeats() -> None:
    allowed = numbers.digits("the level is 580.50, nine voters")
    words = "the level is 580.50\nnine voters"
    assert numbers.loose("held 580.5 then 581 and 581, nine then ten", allowed, words) == ["581", "581", "ten"]
    assert numbers.loose("an ighteen-year high", allowed, words) == ["ighteen"]
    assert numbers.loose("peak 2.20", {"2.2"}) == []  # by value, never by spelling
    assert numbers.loose("", allowed, words) == [] and numbers.loose(None, set()) == []  # type: ignore[arg-type]


def test_a_percent_sign_in_the_inputs_licenses_the_word_and_a_newline_join_never_glues_words() -> None:
    assert numbers.loose("up three percent", {"3"}, "up 3%") == ["three"]
    assert numbers.loose("up three percent", {"3"}, "up 3 points") == ["three", "percent"]
    assert numbers.loose("ten", set(), "Bit\nen route") == ["ten"]
    assert numbers.loose("ten", set(), "Biten route") == ["ten"]  # inside another word (ADR-0038)
    assert numbers.loose("1 million", {"1"}, "from 0million") == []  # glued to a digit, still shown


def test_uncited_is_loose_in_the_cited_spans_shape() -> None:
    spans = [("Report 580", "Net closed at 580.5, up 3%")]
    assert numbers.uncited("at 580.5 and 580, up 3 percent", spans) == []
    assert numbers.uncited("at 581, up three percent", spans) == ["581", "three"]
    assert numbers.uncited("up 3 percent", [("", "up 3 points")]) == ["percent"]
    assert numbers.uncited("at 580", []) == ["580"]
    assert numbers.uncited("no figures here", []) == []


def test_shorten_cuts_on_a_word_and_marks_the_cut() -> None:
    head = "CHINA SAYS IT WILL HONOUR BUSAN ARRANGEMENT ON TARIFFS"
    out = numbers.shorten(head, 40)
    assert out == "CHINA SAYS IT WILL HONOUR BUSAN…" and len(out) <= 40
    assert numbers.shorten("  two   spaces\ncollapse ", 40) == "two spaces collapse"  # fits: whole, no mark
    assert numbers.shorten(None, 10) == ""  # type: ignore[arg-type]


def test_shorten_never_leaves_part_of_a_number() -> None:
    assert numbers.shorten("Fed hikes 25bp tonight", 14) == "Fed hikes…"
    assert numbers.shorten("7,773.95target", 8) == "…"  # the one long word is a number: step back whole
    assert numbers.shorten("abcdef12345", 9) == "abcdef…"
    assert numbers.shorten("abcdefghij", 6) == "abcde…"  # no number in the way: a plain hard cut
    for width in range(2, 30):
        out = numbers.shorten("Net 580.50 to 7,773.95 then 25bp", width)
        assert numbers.loose(out, numbers.digits("Net 580.50 to 7,773.95 then 25bp")) == [], out


def test_shorten_refuses_a_width_with_no_room_before_the_placeholder() -> None:
    with pytest.raises(ValueError, match="no room"):
        numbers.shorten("anything", 1)


class TestRerenders:
    """One input value shown again, coarser: licensed. Anything else: not. Both directions."""

    @pytest.mark.parametrize(
        ("run", "after", "value"),
        [
            ("0.59", " R", "0.5918"),  # rounded to the decimals written
            ("14.88", " points", "14.878"),
            ("60.67", "", "60.666"),
            ("0.24", "% away", "0.2409"),  # a rounded value that already was a percentage
            ("13.5", "%", "13.49"),
            ("13", " percent", "13.49"),
            ("75", "% of sessions", "0.7486"),  # a fraction shown as a percentage
            ("74.9", "pct", "0.7486"),
            ("19.8", "B in flow", "19813893517"),  # a scale letter directly after the run
            ("19.8", " billion", "19813893517"),
            ("20", "B", "19813893517"),
            ("3", "k", "3000"),  # exact at the scale
            ("1.2", "M", "1234567"),
            ("2.5", "", "2.45"),  # half up
            ("2.4", "", "2.45"),  # half even
        ],
    )
    def test_a_coarser_rendering_of_one_value_is_licensed(self, run: str, after: str, value: str) -> None:
        assert numbers.rerenders(run, after, {value}), f"{run}{after!r} shows {value}"
        assert numbers.loose(f"it was {run}{after}", {value}, rerender=True) == []
        assert numbers.loose(f"it was {run}{after}", {value}) != [], "the belt reading stays exact"

    @pytest.mark.parametrize(
        ("run", "after", "value"),
        [
            ("15", "-minute retest", "14.878"),  # a bare integer is never a rounding
            ("48", " minutes", "48.1"),
            ("28.00", "", "28.89"),  # the decimals written are the precision claimed
            ("0.7", "", "0.5918"),
            ("21.99", "", "21.9963"),  # truncation is not rounding: 21.9963 rounds to 22.00
            ("2.6", "%", "26"),  # a slipped decimal point is not a scale
            ("36", "%", "34.3"),  # nor is arithmetic over inputs
            ("19.8", " m", "19813893517"),  # a spaced letter is a unit
            ("19.8", "M", "19813893517"),  # the wrong scale
            ("0", "%", "0.004"),  # a marked integer rounds a magnitude of 1 or more only
            ("1.2.3", "", "1.2"),  # a digit run that is not a number
        ],
    )
    def test_an_invented_or_computed_figure_is_not(self, run: str, after: str, value: str) -> None:
        assert not numbers.rerenders(run, after, {value})

    def test_loose_names_the_invented_figure_and_keeps_the_rounded_ones(self) -> None:
        allowed = numbers.digits("ratio 0.5918, headroom 14.878, gauge 28.89, net_flow -19813893517")
        text = "Measured 0.59R with 14.88 of room and -19.8B of flow; wait for a 15-minute recheck below 28.00."
        assert numbers.loose(text, allowed, rerender=True) == ["15", "28"]

    def test_the_scale_word_is_licensed_only_when_the_rendering_needed_it(self) -> None:
        assert numbers.loose("about 19.8 billion", {"19813893517"}, rerender=True) == []
        assert numbers.loose("about 14.88 million", {"14.878"}, rerender=True) == ["million"], "an invented scale"
        assert numbers.loose("19.8 billion, then a billion more", {"19813893517"}, rerender=True) == ["billion"]

    @pytest.mark.parametrize(
        ("text", "inputs", "unlicensed"),
        [
            # timeframe and unit shorthand is not a scale: only a capital letter, or `k`, is
            ("wait for a 15m retest", "volume 15234567", ["15"]),
            ("on the 5m chart", "volume 5234567", ["5"]),
            ("a 5mm gap", "volume 5234567", ["5"]),
            ("down 2b", "net 2000000000", ["2"]),
            ("volume 15.2M, 3k lots, 2.1bn notional", "15234567 3000 2100000000", []),
            # times 100 shows a fraction; a whole input moved is an invented figure
            ("a 100% chance", "step 1. read the log", ["100"]),
            ("up 200%", "2 days left", ["200"]),
            ("up 200.0%", "2 days left", ["200"]),
            ("75% of sessions, 150% of the range", "p 0.7486 ratio 1.5", []),
            # a newline ends the figure: the marker is on the next line, so it marks nothing
            ("was 75" + chr(10) + "percent of", "p 0.7486", ["75", "percent"]),
            ("19.8" + chr(10) + "billion", "net 19813893517", ["19.8", "billion"]),
            ("was 75 percent of", "p 0.7486", []),
        ],
    )
    def test_a_marker_is_read_narrowly(self, text: str, inputs: str, unlicensed: list[str]) -> None:
        assert numbers.loose(text, numbers.digits(inputs), inputs, rerender=True) == unlicensed

    @pytest.mark.parametrize(
        ("text", "inputs", "unlicensed"),
        [
            # the run equals another input (a date's 20, a day count of 75) and re-renders the one meant
            ("net flow is -20 billion", "date 2026-11-20 net_flow -19813893517", []),
            ("about 75 percent", "days 75 p 0.7486", []),
            ("about 75 pct", "days 75 p 0.7486", []),
            # and with no input for the scale to re-render, the scale word is still invented
            ("about 20 billion", "date 2026-11-20", ["billion"]),
            ("about 20 thousand", "date 2026-11-20 lots 21000", ["thousand"]),
        ],
    )
    def test_an_equal_run_still_has_its_marker_licensed_by_the_value_it_renders(
        self, text: str, inputs: str, unlicensed: list[str]
    ) -> None:
        assert numbers.loose(text, numbers.digits(inputs), inputs, rerender=True) == unlicensed

    @pytest.mark.parametrize(
        ("text", "inputs", "unlicensed"),
        [
            # a name an input writes with one letter in parentheses, written with them dropped
            ("moves the 401k balance", "a 401(k) rollover", []),
            ("moves the 401K balance", "a 401(k) rollover", []),
            ("tagged 401k_rollover", "a 401(K) rollover", []),
            ("under section 10B", "under section 10(b) of the act", []),
            # the name licenses its own run and letter, nothing else
            ("moves the 401M balance", "a 401(k) rollover", ["401M"]),
            ("moves the 402k balance", "a 401(k) rollover", ["402"]),
            ("about 401 thousand", "a 401(k) rollover", ["thousand"]),
            # and the parenthesised letter is no bare number: no spelling of it is licensed
            ("five of them", "item 5(k) applies", ["five"]),
        ],
    )
    def test_a_lettered_name_is_licensed_without_its_parentheses(
        self, text: str, inputs: str, unlicensed: list[str]
    ) -> None:
        assert numbers.loose(text, numbers.digits(inputs), inputs, rerender=True) == unlicensed

    def test_a_long_prompt_and_a_long_reply_are_checked_in_bounded_time(self) -> None:
        """Each figure is one bisect over the sorted inputs, not a pass over all of them. Read as a
        count of the values looked at, so the bound does not depend on the machine."""
        inputs = {f"{i}.{i % 97:02d}" for i in range(5000)}
        values = numbers._values(inputs)
        seen: list[int] = []
        real = numbers._between

        def counted(vals: Any, lo: Any, hi: Any) -> Any:
            got = real(vals, lo, hi)
            seen.append(len(got))
            return got

        text = " ".join(f"{i}.{(i * 7) % 100:02d}%" for i in range(0, 4000, 10))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(numbers, "_between", counted)
            hits = numbers.loose(text, inputs, rerender=True)
        assert len(values) == 5000 and len(seen) <= 1200, (
            "at most three bisects a figure: as a percentage, moved, itself"
        )
        assert max(seen) <= 2 and sum(seen) < 800, f"{sum(seen)} values looked at for 400 figures over 5000 inputs"
        assert len(hits) > 300, "and the invented ones are still named"

    def test_inputs_clustered_inside_one_step_cost_one_look_a_figure(self) -> None:
        """5000 inputs in [0, 1) all sit within half a step of a small whole number. A bare integer
        is never a rounding, so it looks at none; a marked one stops at the first value that rounds."""
        inputs = {f"0.{i:04d}" for i in range(5000)}
        looked: list[int] = []
        real = numbers._rounds_to

        def counted(value: Any, shown: Any, step: Any) -> bool:
            looked.append(1)
            return real(value, shown, step)

        text = " ".join(["0 1 2 3"] * 100 + ["1%", "0.5", "2 percent"] * 100)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(numbers, "_rounds_to", counted)
            numbers.loose(text, inputs, rerender=True)
        assert len(looked) <= 2 * 300, f"{len(looked)} values rounded for 700 figures over 5000 clustered inputs"

    @pytest.mark.parametrize(
        ("text", "inputs", "unlicensed"),
        [
            # an equal run licenses the run, never a magnitude: the letter needs an input at that scale
            ("flow is about 20B", "date 2026-11-20 level 545.2", ["20B"]),
            ("flow is about 20bn", "date 2026-11-20 level 545.2", ["20bn"]),
            ("volume near 20K", "date 2026-11-20 level 545.2", ["20K"]),
            ("about $2B of notional", "2 days left", ["2B"]),
            ("a 0.6B gap", "ratio 0.5918", ["0.6B"]),  # a rounding is no licence for a scale either
            # ... and the word does too, even when another figure in the inputs carries it
            ("about 20 billion", "date 2026-11-20 cap 3.2 billion", ["billion"]),
            # the input shows this value at this scale, as a letter or as a word: licensed both ways
            ("net flow -1.2B", "net flow -1.2B", []),
            ("net flow of -1.2 billion", "net flow -1.2B", []),
            ("flow 1.2B", "flow 1.2 billion", []),
            ("flow near 0.59B", "flow 0.5918B", []),
            ("cap of 3.2 billion", "date 2026-11-20 cap 3.2 billion", []),
            # a percentage the value already was keeps its word, with decimals or without
            ("rate 18.4 percent", "rate 18.37", []),
            ("rate 18 percent", "rate 18", []),
        ],
    )
    def test_a_scale_after_a_licensed_run_needs_an_input_at_that_scale(
        self, text: str, inputs: str, unlicensed: list[str]
    ) -> None:
        assert numbers.loose(text, numbers.digits(inputs), inputs, rerender=True) == unlicensed

    def test_a_belt_over_printed_values_reads_no_scale(self) -> None:
        """`rerender` off is the belt: values as code printed them, and a letter after one is a unit."""
        assert numbers.loose("about 20B", {"20"}, "") == []

    def test_an_unreadable_allowed_run_is_skipped_never_raised(self) -> None:
        assert numbers.rerenders("0.59", "", {"1.2.3", "0.5918"}) is True
        assert numbers.rerenders("0.59", "", {"1.2.3"}) is False
        assert numbers.rerenders("1.5", "", {"9" * 40}) is False  # more digits than the context holds


class TestSpelledNumbersAreLicensedAsWholeWords:
    """ADR-0038: a spelled number is licensed by the same whole word in an input, never by a substring."""

    def test_a_word_inside_another_word_licenses_nothing(self) -> None:
        assert numbers.loose("it rose ten points", set(), "the content of the note") == ["ten"]
        assert numbers.loose("seven left", set(), "the seventies were quiet") == ["seven"]

    def test_the_whole_word_still_licenses(self) -> None:
        assert numbers.loose("it rose ten points", set(), "Ten points, then a pause") == []

    def test_a_tail_fragment_is_licensed_by_a_whole_word_ending_in_it(self) -> None:
        assert numbers.loose("2 illion", {"2"}, "two million") == []

    def test_percent_from_a_percent_sign_still_holds(self) -> None:
        assert numbers.loose("five percent", set(), "five of them, 5%") == []


def test_the_input_side_is_bounded_by_letters_of_any_script() -> None:
    """ADR-0038: a number word inside a word of any script licenses nothing; a plural licenses nothing."""
    assert numbers.loose("ten", set(), "\u00e9ten") == ["ten"]
    assert numbers.loose("ten", set(), "_ten_") == []
    assert numbers.loose("two hundred", set(), "hundreds") == ["two", "hundred"]
    assert "\\b" not in numbers._SHOWN_WORDS.pattern, "the input side must not inherit the reply side's bounds"


class TestSmallWholeNumbersEitherWay:
    """ADR-0058: in free prose, a bare whole number from two to twenty may be written as digits or as
    one word, whichever the input used; a figure with a sign, unit, percent or scale never crosses."""

    @staticmethod
    def prose(reply: str, inputs: str) -> list[str]:
        return numbers.loose(reply, numbers.digits(inputs), inputs, rerender=True)

    @pytest.mark.parametrize(
        ("reply", "inputs"),
        [
            ("Two seats were added.", "THE PANEL ADDS 2 MORE SEATS"),  # digits in, word out
            ("12 rooms", "twelve rooms"),  # word in, digits out
            ("ten and twenty", "items: 10, 20."),
            ("(three) of them", "x 3."),
            ("Nineteen", "row (19)"),
        ],
    )
    def test_a_bare_small_number_is_licensed_both_ways(self, reply: str, inputs: str) -> None:
        assert self.prose(reply, inputs) == []

    @pytest.mark.parametrize(
        ("reply", "inputs", "named"),
        [
            ("two", "up 2%", ["two"]),  # a percent is never read the other way
            ("two percent up", "up 2%", ["two"]),
            ("two", "2 percent", ["two"]),
            ("two", "-2", ["two"]),  # a sign
            ("two", "$2", ["two"]),  # a currency
            ("two", "Q2 report", ["two"]),  # a glued letter
            ("two", "2B", ["two"]),  # a scale
            ("two", "2 M", ["two"]),  # a spaced unit letter
            ("two", "a 2-day trip", ["two"]),  # a hyphened unit
            ("two", "at 14:02", ["two"]),  # a clock
            ("two", "2.5", ["two"]),  # a decimal
            ("two", "2.0", ["two"]),  # a decimal, even an equal one
            ("twenty", "20.5", ["twenty"]),
            ("two", "1/2", ["two"]),  # a fraction
            ("two", "02", ["two"]),  # a leading zero
            ("one", "1", []),  # "one" is no number word to the law at all
            ("thirty", "30", ["thirty"]),  # past the table
            ("two-sided", "2 rooms", ["two"]),  # the reply's word is not bare
            ("two hundred", "2 rooms", ["two", "hundred"]),
            ("2%", "two rooms", ["2"]),  # nor is the reply's run
            ("2", "two hundred", ["2"]),  # the input's word is not bare
            ("12", "twenty-twelve", ["12"]),
            ("22", "twenty-two", ["22"]),  # a compound is read word by word
        ],
    )
    def test_a_marked_or_glued_figure_never_crosses(self, reply: str, inputs: str, named: list[str]) -> None:
        assert self.prose(reply, inputs) == named

    def test_a_belt_stays_exact(self) -> None:
        """Without `rerender` (a belt over printed values) a figure is compared as written."""
        assert numbers.loose("two", {"2"}, "2 rooms") == ["two"]
        assert numbers.loose("12", set(), "twelve") == ["12"]

    def test_the_table_is_the_single_number_words_two_to_twenty(self) -> None:
        assert numbers.SMALL_WORDS["two"] == 2 and numbers.SMALL_WORDS["twenty"] == 20
        assert len(numbers.SMALL_WORDS) == 19
        assert all(numbers.NUMBER_WORDS.fullmatch(w) for w in numbers.SMALL_WORDS)


class TestAClockIsOneFigure:
    """ADR-0063: a reply's clock is licensed by an input's clock of the same time, and by nothing else."""

    @staticmethod
    def prose(reply: str, inputs: str) -> list[str]:
        return numbers.loose(reply, numbers.digits(inputs), inputs, rerender=True)

    @pytest.mark.parametrize(
        ("reply", "inputs"),
        [
            ("flagged at 15:10:23", '{"ts": "2026-11-29 15:10:23.717755+00:00"}'),
            ("flagged at 15:10", "seen 2026-11-29T15:10:23.717755"),
            ("flagged at 15:10:23.717755.", "seen 15:10:23.717755"),
            ("the open, 9:30", "open 09:30 ET"),
            ("the open, 09:30:00", "open 9:30:00"),
            ("at 15:10:23.000", "at 15:10:23"),
            ("(15:10:23)", "at 15:10:23.5"),
        ],
    )
    def test_a_clock_an_input_shows_is_licensed(self, reply: str, inputs: str) -> None:
        assert self.prose(reply, inputs) == []

    @pytest.mark.parametrize(
        ("reply", "inputs", "named"),
        [
            ("at 15:10:24", "at 15:10:23.717755", ["24"]),  # a clock reads down, never up
            ("at 15:11", "at 15:10:23", ["11"]),  # another minute
            ("at 15:10:23", "at 15:10", ["23"]),  # finer than the input printed
            ("at 15:10:23.71", "at 15:10:23.717755", ["23.71"]),  # a cut fraction is no clock
            ("23 contracts", "at 15:10:23.717755", ["23"]),  # a seconds field alone is a figure
            ("9 contracts", "open 09:30", ["9"]),  # and so is an hour: an integer keeps its zeros
            ("odds of 3:1", "at 03:10", ["3", "1"]),  # a ratio is no clock
            ("at 15:10.5", "at 15:10", ["10.5"]),  # a run that continues past the minute
            ("at 15:10:23,5", "at 15:10:23", ["235"]),  # or past the second
            ("3:45 PM", "at 15:45", ["3"]),  # a twelve-hour reading is no re-rendering
        ],
    )
    def test_any_other_clock_is_read_run_by_run(self, reply: str, inputs: str, named: list[str]) -> None:
        assert self.prose(reply, inputs) == named

    def test_a_clock_beside_the_same_loose_runs_still_passes(self) -> None:
        assert self.prose("at 15:10", "15 fills, 10 misses") == []

    def test_a_belt_reads_a_clock_run_by_run(self) -> None:
        """Without `rerender` (a belt over printed values) a clock is its runs, compared as written."""
        assert numbers.loose("at 15:10:23", numbers.digits("at 15:10:23.717755"), "at 15:10:23.717755") == ["23"]

    def test_the_grader_reads_a_copied_clock_as_the_input(self) -> None:
        from llm_ports.call.graders import numbers_from_inputs

        prompt = '{"fired_at": "2026-11-29 15:10:23.717755", "spot": 594.25}'
        assert numbers_from_inputs(prompt, {"note": "fired at 15:10:23 with spot 594.25"}, None).passed  # type: ignore[arg-type]
        assert not numbers_from_inputs(prompt, {"note": "fired at 15:10:24"}, None).passed  # type: ignore[arg-type]
