"""The number law: how every grader, belt and validator reads a number, and its English statement.

A figure in model output is licensed when an input rendered the same value, as digits or spelled
out. `loose` is the check; `law_text` is the same law stated for a model judge. Every reader goes
through this module, so a rule and a reader can disagree about judgement but never about the law.

A reader of free prose may also license a figure that shows ONE input value again, coarser
(`rerenders`): rounded to fewer decimals, in thousands, millions or billions, or as a percentage.
No arithmetic over two values is ever licensed. A clock time is one figure to that reader
(`15:10:23` for an input's `15:10:23.717755`, `9:30` for its `09:30`).

Invariants:
    - Pure: no I/O.
    - Digit runs compare by value (`canon`), never by string.

Rationale: ADR-0003, ADR-0027, ADR-0063.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from functools import cache

#: A digit run with optional thousands or decimal separators: `1,234.5`, `740`, `0.62`.
NUM = re.compile(r"\d+(?:[.,]\d+)*")

#: A spelled number, or the tail of a number word. A digit-free grammar does not stop a number: a
#: model spells it ("nine one point seven million"), or, with the digit token blocked, emits the
#: rest of the word it was reaching for ("ighteen-year high"). The tails are never standalone
#: English. Rationale: ADR-0004.
NUMBER_WORDS = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|trillion|percent|bps|"
    r"ight|ighteen|ighty|leven|welve|hirty|wenty|orty|ifty|ixty|eventy|inety|undred|housand|"
    r"illion|illions|ills)\b",
    re.IGNORECASE,
)

#: The number words an input shows: bounded by letters, not by `\b`, so a word glued to a digit
#: ("0million") is shown and one inside another word ("content", "Biten") is not.
_SHOWN_WORDS = re.compile(
    r"(?<![^\W\d_])(?:" + NUMBER_WORDS.pattern.removeprefix(r"\b(?:").removesuffix(r")\b") + r")(?![^\W\d_])",
    re.IGNORECASE,
)

#: A digit run as a model may read it: `25bp`, `14:00`, `3.1%` and `5,000` are each one match, so
#: masking a clock or a percentage leaves no half a number behind.
DIGITS = re.compile(r"\d(?:[\d%:]|[.,]\d)*")


#: What may sit between a digit run and its percent or scale word: nothing, one space (plain or
#: no-break) or one hyphen ("a 75-percent chance", "a 20-billion gap"). A newline ends the figure.
_JOIN = "[ \\u00a0-]?"
#: Where a marker word or letter ends: before anything but a letter or a digit, so the underscore
#: of markdown italics (`_19.8B_`) ends one as a full stop does.
_END = "(?![A-Za-z0-9])"
#: What may follow a digit run that shows a fraction as a percentage: `75%`, `75 percent`.
_PERCENT = re.compile(_JOIN + "(?:%|(?ai:percent|pct)" + _END + ")")
#: What may follow a digit run that shows a value at a scale: a letter directly after the run
#: (`19.8M`, `3k`, `2.1bn`) or a word after at most one joiner (`3.2 million`). The single
#: letters are CAPITALS, plus `k`: a lower-case `m`, `b` or `t` after a digit is a unit or a
#: timeframe ("15m retest", "5m chart"), and `mm` is millimetres. A spaced letter (`5 M`) is a
#: unit too. The words match ASCII letters only (a long s is no `s`). The table is closed: `$20m`, `20 bn`, `20MM`, `20 mln` and `20 billions` are read as
#: no scale at all.
_SCALE = re.compile("(?:(K|k|M|B|T|[Bb][Nn])|" + _JOIN + "((?ai:thousand|million|billion|trillion)))" + _END)
_SCALE_EXP = {"k": 3, "thousand": 3, "m": 6, "million": 6, "b": 9, "bn": 9, "billion": 9}
_SCALE_EXP |= {"t": 12, "trillion": 12}
#: How much text after a digit run `loose` hands to `rerenders`: room for " trillion".
_AFTER = 12


def redact(text: str, *, hole: str, pattern: re.Pattern[str] = NUM) -> str:
    """Replace every number in `text` with `hole`.

    Use it on context that may back a fact but never a figure: the figure is gone before the model
    reads it, so there is nothing to copy, and the fact survives.

    Args:
        text: The text to redact; None reads as empty.
        hole: The replacement glyph, e.g. `[n]`. The caller validates that the model did not copy it
            (`hole_echo`).
        pattern: What counts as a number; `NUM` by default.

    Returns:
        `text` with each match replaced.

    Rationale: ADR-0004.
    """
    return pattern.sub(hole, text or "")


#: A bracketed one-character hole (`[n]`): its letter is what a model writes when it drops the brackets.
_BRACKETED = re.compile(r"\[(\w)\]")


@cache
def _hole_pattern(hole: str) -> re.Pattern[str]:
    forms = [re.escape(hole)]
    m = _BRACKETED.fullmatch(hole)
    if m:
        x = re.escape(m.group(1))
        # the letter where a figure stood: after a currency sign or a quarter mark, before a scale or a percent
        forms += [rf"\${x}\b", rf"\bQ{x}\b", rf"(?<![A-Za-z]){x}[BMKT%](?![A-Za-z])"]
    return re.compile("|".join(forms))


def hole_echo(text: str, *, hole: str) -> str | None:
    """Return the first place `text` copies a `redact` hole, or None when it copies none.

    The other half of `redact`: a model that read redacted context can write the hole back as if it
    were a figure ("revenue of [n]"). For a bracketed one-character hole (`[n]`), the bare letter
    where a figure stood counts too: `$n`, `Qn`, `nB`, `nM`, `nK`, `nT`, `n%`. A word that merely
    contains the letter does not.

    Args:
        text: The model's text; None reads as empty.
        hole: The glyph `redact` was called with.

    Returns:
        The copied form as it appears in `text`, or None.

    Rationale: ADR-0004.
    """
    m = _hole_pattern(hole).search(text or "")
    return m.group(0) if m else None


def shorten(text: str, width: int, *, placeholder: str = "…") -> str:
    """Return `text` cut to at most `width` characters on a word, never inside a number.

    Whitespace collapses first. A text that fits is returned whole, with no placeholder. Otherwise
    the cut falls on the last word boundary that leaves room for `placeholder`. When the first word
    alone is too long, the cut is hard but steps back to the start of any digit run (`DIGITS`) it
    would split, so "25bp" can never read as "2…". Show the full text beside the short one (a
    tooltip, a detail row): the placeholder says text is missing, not what it was.

    Args:
        text: The text to shorten; None reads as empty.
        width: The longest result, placeholder included.
        placeholder: Appended to a cut text.

    Returns:
        `text` with collapsed whitespace, or a cut prefix ending in `placeholder`. Every digit run
        in the result is a whole digit run of `text`.

    Raises:
        ValueError: `width` leaves no room for one character before `placeholder`.

    Rationale: ADR-0003.
    """
    if width <= len(placeholder):
        raise ValueError(f"width {width} leaves no room before a {len(placeholder)}-char placeholder")
    flat = " ".join((text or "").split())
    if len(flat) <= width:
        return flat
    room = width - len(placeholder)
    cut = flat.rfind(" ", 0, room + 1)
    if cut <= 0:
        cut = room
        for m in DIGITS.finditer(flat):
            if m.start() < cut < m.end():
                cut = m.start()
                break
    return flat[:cut].rstrip() + placeholder


def canon(run: str) -> str:
    """Return one digit run as its value reads.

    Thousands separators and trailing decimal zeros are dropped: "2.20" and "2.2" are one number,
    "7.0" is "7", "1,234.50" is "1234.5". An integer keeps its zeros ("100"). A run with two
    points ("1.2.0", "2026.11.20") is a version or a date, not a number: it has no trailing
    decimal zeros to drop, and reads as written.

    Rationale: ADR-0003.
    """
    n = run.replace(",", "")
    return n.rstrip("0").rstrip(".") if n.count(".") == 1 else n


def digits(text: str) -> set[str]:
    """Return the digit runs in `text` by value (`canon`): the set a belt compares against."""
    return {canon(n) for n in NUM.findall(text or "")}


def spelled(text: str) -> set[str]:
    """Return the spelled numbers and number-word tails in `text`, lower-cased."""
    return {w.lower() for w in NUMBER_WORDS.findall(text or "")}


def _decimal(run: str) -> Decimal | None:
    try:
        return Decimal(run.replace(",", ""))
    except InvalidOperation:  # "1.2.3" is a digit run and not a number
        return None


def _rounds_to(value: Decimal, shown: Decimal, step: Decimal) -> bool:
    try:
        return shown in (value.quantize(step, ROUND_HALF_UP), value.quantize(step, ROUND_HALF_EVEN))
    except InvalidOperation:  # more digits than the decimal context holds
        return False


def rerenders(run: str, after: str, allowed: Iterable[str]) -> bool:
    """Return whether `run` shows one licensed value again, coarser.

    Pure. Three renderings of ONE value are recognised, and nothing computed from two:

    - rounding: the value rounded (half up or half even) to the decimals `run` is written with,
      when `run` has at least one decimal ("0.59" for 0.5918, "14.88" for 14.878);
    - a percentage: `run` followed by `%`, "percent" or "pct" shows a value that has a fractional
      part, times 100 ("75%" for 0.7486), or the value itself rounded ("13.5%" for 13.49). A
      whole value is never moved: a `1` in the inputs is not "100%";
    - a scale: `run` followed directly by `K`, `k`, `M`, `B`, `T` or `bn`, or by "thousand",
      "million", "billion" or "trillion", shows the value divided by it ("19.8M" for 19813893).
      A lower-case `m`, `b` or `t` is a unit or a timeframe, never a scale.

    An integer `run` with no percent sign or scale after it is never a rounding: every small
    integer is the rounding of some fraction, so licensing it would license an invented count.
    A marked integer rounds a value of magnitude 1 or more only.

    The whole law, clause by clause, is `law` in `tests/grounding/test_number_law.py`; this
    reader is held equal to it.

    Args:
        run: The digit run as written (`NUM`), separators and trailing zeros kept: the zeros say
            how many decimals it was rounded to.
        after: The text directly after the run; only its first characters are read.
        allowed: Licensed digit runs, canonical (see `digits`).

    Returns:
        True when some value in `allowed` renders as `run`. `loose` licenses an equal value
        itself, and asks only which scale or percent word the rendering needed ("billion" in
        "19.8 billion"): that word is licensed, and no other.

    Rationale: ADR-0027.
    """
    return _marker_used(run, after, _values(allowed)) is not None


def _values(allowed: Iterable[str]) -> list[Decimal]:
    """Return the licensed runs as sorted values, parsed once; an unreadable run is skipped."""
    return sorted(d for d in map(_decimal, allowed) if d is not None)


def _between(values: Sequence[Decimal], lo: Decimal, hi: Decimal) -> Sequence[Decimal]:
    return values[bisect_left(values, lo) : bisect_right(values, hi)]


def _has(values: Sequence[Decimal], value: Decimal) -> bool:
    at = bisect_left(values, value)
    return at < len(values) and values[at] == value


def _marker_used(run: str, after: str, values: Sequence[Decimal]) -> int | None:
    """Return how `run` re-renders one of the sorted `values`.

    None when it does not; else the length of the marker in `after` (the percent sign or scale)
    the licence needed, 0 for a plain rounding. Only a value within half a step of `run` can
    round to it, so each rendering is one bisect and stops at the first value that rounds: never
    a pass over every value, however densely the inputs cluster.
    """
    shown = _decimal(run)
    if shown is None:
        return None
    percent = _PERCENT.match(after)
    scale = None if percent else _SCALE.match(after)
    marker = percent or scale
    places, step, lo, hi = _window(shown)
    if marker is None and not places:
        return None  # a bare integer is never a rounding
    if marker is not None:
        floor = lo if places else max(lo, Decimal(1))  # a marked integer rounds a value of 1 or more only
        if percent is not None and any(_rounds_to(v, shown, step) for v in _between(values, floor, hi)):
            return marker.end()  # a percentage the value already was: "18 percent" for 18, "0.24" for 0.2409
        shift = 2 if percent else -_exp(scale) if scale else 0
        if percent is None and _has(values, shown.scaleb(-shift)):
            return marker.end()  # the value itself at that scale, whatever its size
        for base in _between(values, floor.scaleb(-shift), hi.scaleb(-shift)):
            if percent is not None and base == base.to_integral_value():
                continue  # times 100 shows a fraction; a whole value moved is an invented figure
            if _rounds_to(base.scaleb(shift), shown, step):
                return marker.end()
    if places and any(_rounds_to(v, shown, step) for v in _between(values, lo, hi)):
        return 0  # the value itself, rounded
    return None


def _window(shown: Decimal) -> tuple[int, Decimal, Decimal, Decimal]:
    """Return the decimals `shown` is written with, that step, and the values within half a step."""
    exponent = shown.as_tuple().exponent
    places = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    step = Decimal(1).scaleb(-places)
    return places, step, shown - step / 2, shown + step / 2


def _exp(scale: re.Match[str]) -> int:
    return _SCALE_EXP[(scale.group(1) or scale.group(2)).lower()]


def _scaled(text: str) -> dict[int, list[Decimal]]:
    """Return the values `text` shows at a scale, sorted, by exponent: `{6: [1.2]}` for "-1.2M"."""
    out: dict[int, list[Decimal]] = {}
    for m in NUM.finditer(text):
        after = text[m.end() : m.end() + _AFTER]
        scale = None if _PERCENT.match(after) else _SCALE.match(after)
        value = _decimal(m.group()) if scale is not None else None
        if scale is not None and value is not None:
            out.setdefault(_exp(scale), []).append(value)
    return {e: sorted(v) for e, v in out.items()}


def _shows(run: str, values: Sequence[Decimal]) -> bool:
    """Return whether `run` is one of `values`, as printed or rounded to the decimals it has.

    The values are ones an input showed at the scale `run` is written with, so a whole `run` is
    marked: it rounds a value of 1 or more ("20M" for an input's "19.8M", never "1M" for "0.6M").
    """
    shown = _decimal(run)
    if shown is None:
        return False
    if _has(values, shown):
        return True
    places, step, lo, hi = _window(shown)
    floor = lo if places else max(lo, Decimal(1))
    return any(_rounds_to(v, shown, step) for v in _between(values, floor, hi))


def _inside(spans: Sequence[tuple[int, int]], at: int) -> bool:
    """Return whether `at` falls in one of `spans`, which are in order and do not overlap."""
    i = bisect_right(spans, (at, len(spans) and spans[-1][1])) - 1
    return i >= 0 and spans[i][0] <= at < spans[i][1]


#: The whole numbers a reply may write either way, digits or one word: the single number words
#: of `NUMBER_WORDS` from two to twenty. "zero" and "one" are not number words to the law, and a
#: compound ("twenty-two") is read word by word, so neither is in the table. Rationale: ADR-0058.
SMALL_WORDS: dict[str, int] = {
    w: n
    for n, w in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty".split(),
        start=2,
    )
}
_SMALL_SHOWN = re.compile(r"(?<![^\W\d_])(?:" + "|".join(SMALL_WORDS) + r")(?![^\W\d_])", re.IGNORECASE)
_SMALL_RUN = re.compile(r"[1-9]\d?")
#: What may not sit directly before a bare figure: a sign, a currency, or a run it continues.
_NOT_BEFORE = "_-+\u2212$\u20ac\u00a3\u00a5.:/,#"
#: What may not follow a bare figure: a glued letter or digit, a percent, a clock or a fraction, a
#: decimal, a hyphen or a sign, a number or percent word, a spaced single letter (a unit), or an
#: opening parenthesis glued to it (the "(k)" of a name).
_NOT_AFTER = re.compile(
    r"\w|[%:/(]|[.,]\d"
    "|\\s*(?:[-\u2212%]|(?i:pct|" + NUMBER_WORDS.pattern.removeprefix(r"\b(?:").removesuffix(r")\b") + r")(?![A-Za-z]))"
    r"|\s(?!a(?![A-Za-z]))[A-Za-z](?![A-Za-z])"
)


def _bare(text: str, start: int, end: int) -> bool:
    """Return whether `text[start:end]` stands alone: no sign, unit, marker or neighbour run.

    Pure. A figure is bare when the character before it is none of `_NOT_BEFORE` and no letter or
    digit, and `_NOT_AFTER` does not match where it ends. "2 rooms", "(2)" and "2." are bare;
    "2%", "2 percent", "-2", "$2", "Q2", a scale letter after it, "2 M", "2-day", "14:02", "2(k)",
    "two hundred" and "twenty-two" are not.
    """
    before = text[start - 1] if start else ""
    if before and (before.isalnum() or before in _NOT_BEFORE):
        return False
    return _NOT_AFTER.match(text, end) is None


#: One letter in parentheses, glued to a run: the "(k)" of a name an input writes ("a 401(k) plan").
_LETTER_NAME = re.compile(r"\(([A-Za-z])\)")


def _lettered(text: str) -> set[tuple[str, str]]:
    """Return `(canon(run), letter)` for each run `text` writes with one letter in parentheses after it.

    Pure. The letter is lower-cased: "401(k)" and "401(K)" are one name. Read by `loose` to license
    the same name with its parentheses dropped ("401k"), which reads otherwise as a run at a scale.
    """
    return {
        (canon(m.group()), n.group(1).lower())
        for m in NUM.finditer(text)
        if (n := _LETTER_NAME.match(text, m.end())) is not None
    }


def _small_shown(text: str) -> tuple[set[int], set[int]]:
    """Return the small whole numbers `text` shows bare, as digits and as words (`SMALL_WORDS`)."""
    as_digits = {
        int(m.group())
        for m in NUM.finditer(text)
        if _SMALL_RUN.fullmatch(m.group()) and 2 <= int(m.group()) <= 20 and _bare(text, m.start(), m.end())
    }
    as_words = {SMALL_WORDS[m.group().lower()] for m in _SMALL_SHOWN.finditer(text) if _bare(text, m.start(), m.end())}
    return as_digits, as_words


#: A clock time: `9:30`, `15:10:23`, `15:10:23.717755`. Minutes and seconds are two digits, so a
#: ratio (`3:1`) is none; a run that continues past it (`15:10.5`, `1:15:10:23`) is none either.
_CLOCK = re.compile(r"(?<![\d:.,])(\d{1,2}):([0-5]\d)(?::([0-5]\d)(?:\.(\d+))?)?(?![\d:]|[.,]\d)")


def _clock_key(m: re.Match[str]) -> tuple[str, ...]:
    """Return a clock as its time reads: the hour by value ("09" is "9"), then each finer part written."""
    hour, minute, second, fraction = m.groups()
    key: tuple[str, ...] = (str(int(hour)), minute)
    if second is not None:
        key += (second,)
    if fraction is not None and fraction.strip("0"):
        key += (fraction.rstrip("0"),)
    return key


def _clocks(text: str) -> set[tuple[str, ...]]:
    """Return every time `text` shows on a clock, and that time cut to the second and to the minute.

    Pure. A reply that shows an input's clock no finer than the input printed it shows that one
    time: "15:10:23" and "15:10" for "15:10:23.717755". Cut, never rounded: a clock reads down.
    """
    out: set[tuple[str, ...]] = set()
    for m in _CLOCK.finditer(text):
        key = _clock_key(m)
        out.update(key[:n] for n in range(2, len(key) + 1))
    return out


def loose(text: str, allowed: set[str], words_ok: str = "", *, rerender: bool = False) -> list[str]:
    """Return every figure in `text` that no input licensed.

    The number law in one place: a digit run whose value (`canon`) is not in `allowed`, then a
    spelled number or number-word tail not found in `words_ok`. `grounding.belt` and `slots.belt`
    count the result, `uncited` sorts it, and `call.graders.numbers_from_inputs` scores it.

    Args:
        text: The text to check; None reads as empty.
        allowed: Licensed digit runs, already canonical (see `digits`).
        words_ok: The input text that licenses spelled numbers, as whole number words: "ten" is
            licensed by "ten", never by "content"; a tail fragment ("illion") by a whole word
            that ends in it ("million"). Join several inputs on a newline: a number word holds
            no whitespace, so a join never glues two halves into one. An input that shows `%`
            also licenses "percent".
        rerender: Also license a digit run that shows one allowed value again, coarser
            (`rerenders`), and a bare whole number from two to twenty written the other way, a
            word for digits or digits for a word ("two" for an input's bare "2", "12" for its bare
            "twelve"; `SMALL_WORDS`): for free prose over raw inputs, where a model rounds and
            spells what it reads. Bare means alone on both sides (`_bare`): a figure with a sign,
            a unit, a percent or a scale is never read the other way. And license a run glued to
            one scale letter when an input writes that run with the same letter in parentheses
            ("401k" for an input's "401(k)"): a name with its parentheses dropped, not a magnitude.
            And license a clock time an input shows on a clock, as printed or cut to the second
            or the minute, its hour with or without a leading zero ("15:10:23" for an input's
            "15:10:23.717755", "9:30" for its "09:30"): one time, not three figures.
            Off by default: a belt over values code printed compares them as printed.

    Returns:
        The unlicensed figures in order of appearance, digit runs first, repeats kept. Empty when
        every number is licensed.

    Rationale: ADR-0003, ADR-0027, ADR-0038, ADR-0058, ADR-0062, ADR-0063.
    """
    body = text or ""
    ok = (words_ok or "").lower()
    if "%" in ok:
        ok += "\npercent"
    out = []
    marked: list[tuple[int, int]] = []  # the scale or percent word a figure was licensed with
    refused: list[tuple[int, int]] = []  # the scale word after a licensed run that no input showed it with
    values = _values(allowed) if rerender else []
    scaled = _scaled(words_ok or "") if rerender else {}
    as_digits, as_words = _small_shown(words_ok or "") if rerender else (set(), set())
    names = _lettered(words_ok or "") if rerender else set()
    clocks = _clocks(words_ok or "") if rerender else set()
    timed = [c.span() for c in _CLOCK.finditer(body) if _clock_key(c) in clocks] if clocks else []
    for m in NUM.finditer(body):
        run, end = m.group(), m.end()
        if _inside(timed, m.start()):
            continue  # a part of a time an input shows on a clock: "23" in "15:10:23"
        after = body[end : end + _AFTER]
        used = _marker_used(run, after, values) if rerender else None
        if used:
            marked.append((end, end + used))
            continue
        scale = _SCALE.match(after) if rerender and not _PERCENT.match(after) else None
        if scale is not None and _decimal(run) is None:
            scale = None  # "1.2.3" is no number: it claims no magnitude
        if scale is not None and _shows(run, scaled.get(_exp(scale), ())):
            marked.append((end, end + scale.end()))  # an input shows this value AT this scale
            continue
        if used is None and canon(run) not in allowed:
            if _SMALL_RUN.fullmatch(run) and int(run) in as_words and _bare(body, m.start(), end):
                continue  # an input spelled this whole number, bare: "12" for "twelve"
            out.append(canon(run))
            continue
        if scale is None:
            continue
        letter = scale.group(1)
        if letter is not None and len(letter) == 1 and (canon(run), letter.lower()) in names:
            continue  # an input writes this name with the letter in parentheses: "401k" for "401(k)"
        # The run is licensed as it stands: an input shows it, or it rounds one. The scale after it
        # is a second claim ("20M" beside a date's 20) that no input licensed. A word the scan
        # below reads is named there; a letter, a word glued to the run ("20million") or one the
        # scan cannot read ("20 billion_") names the figure with its marker.
        spoken = NUMBER_WORDS.match(body, end + scale.start(2)) if scale.start(2) > 0 else None
        if spoken is not None and spoken.end() == end + scale.end():
            refused.append((end, end + scale.end()))
        else:
            out.append(canon(run) + scale.group())
    shown = {w.group().lower() for w in _SHOWN_WORDS.finditer(ok)}
    tail = []
    for w in NUMBER_WORDS.finditer(body):
        word = w.group().lower()
        if SMALL_WORDS.get(word) in as_digits and _bare(body, w.start(), w.end()):
            continue  # an input printed this whole number, bare: "two" for "2"
        if not _inside(marked, w.start()) and (not _word_shown(word, shown) or _inside(refused, w.start())):
            tail.append(word)
    return out + tail


def _word_shown(word: str, shown: set[str]) -> bool:
    """True when an input shows `word` as a whole number word, or a whole word it is the tail of.

    Whole words only: "ten" is not licensed by "content". A tail fragment (`illion`, `ighty`) is
    licensed by a shown word that ends in it ("million", "eighty"), as a substring match did.
    """
    return word in shown or any(s.endswith(word) for s in shown)


def uncited(claim: str, spans: Iterable[tuple[str, str]]) -> list[str]:
    """Return the figures in `claim` that no cited span renders: `loose` in the cited-spans shape.

    A digit run is licensed by a span's title or text; a spelled number by a span's text.

    Args:
        claim: The claim to check.
        spans: `(title, text)` pairs the claim cites.

    Returns:
        The unlicensed figures, digit runs then words, each group sorted and unique. Empty when
        every number is cited; with no spans, every number is missing.
    """
    pairs = list(spans)
    have = set().union(*(digits(t) | digits(ti) for ti, t in pairs)) if pairs else set()
    hits = loose(claim, have, "\n".join(t for _, t in pairs))
    return sorted({h for h in hits if h[0].isdigit()}) + sorted({h for h in hits if not h[0].isdigit()})


@dataclass(frozen=True)
class LawExamples:
    """The consumer's own words, named in the slots law as examples of what is not a figure.

    A judge reads a domain word more reliably when the law names one. Each item is rendered
    verbatim, so quote a literal word yourself (`"'flat'"`) and leave a description bare.

    Attributes:
        paraphrase: Words, labels and paraphrase that are not figures.
        fact_names: Words that name a fact, which are never a reason to fail, cited or not.
    """

    paraphrase: Sequence[str] = ()
    fact_names: Sequence[str] = ()


def _listed(items: Sequence[str]) -> str:
    return f" ({', '.join(items)})" if items else ""


# The law as a model judge reads it. These strings are prompt text: a change to them changes every
# judge verdict, so they are pinned byte-for-byte by tests/fixtures/golden/rubric_v0_11.json.
_GRAMMAR_VALUES = (
    "A value the OUTPUT GRAMMAR asks the model to give -- a score, conviction, confidence "
    "or urgency number, an enum label, a category -- is the model's ANSWER, not a figure "
    "taken from the Input: never fail it under this law (law 4 asks whether the Input "
    "supports it). "
)
_WEB_LAW = (
    "2. WEB FIGURES ARE NOT JUDGED ABSENT: this role searched and read web pages you cannot "
    "see, so a figure, date or name missing from the Input is expected and is NOT invented. "
    "Fail only a figure that CONTRADICTS the Input."
)
_SLOTS_LAW = (
    "2. FIGURES ARE CITED, NEVER WRITTEN: this role writes under a digit-free grammar and "
    "cites each value as `{{id}}`, naming a fact the Input lists. A number written out in the "
    "Output, as digits or as number words, is invented and fails; a cited id the Input does "
    "not list fails; a cited id the Input lists is the law kept, whatever its value. This law "
    "is about NUMBERS only: words, labels and paraphrase{paraphrase} are not figures, and a word "
    "naming a fact{fact_names} is never a reason to fail under this law, cited or not."
)
_INPUT_LAW = (
    "2. NUMBERS FROM THE INPUT ONLY: " + _GRAMMAR_VALUES + "Every other number, level, price, "
    "percentage or count in the Output appears in the Input (its prompt, its system instructions "
    "or an attached image), as digits or spelled out. A figure the Input did not carry is "
    "invented, and fails.\n"
)


def law_text(mode: str, *, web: bool = False, examples: LawExamples | None = None) -> str:
    """Return the number law as one numbered rubric line for a model judge.

    The statement matches what `loose` enforces by default, so a deterministic check and a judge
    disagree only about judgement. It does not state the re-rendering `loose(rerender=True)` also
    licenses (ADR-0027): a judge reading this law decides for itself what a rounding is, and may
    fail a reply `call.graders.numbers_from_inputs` passes. A value the output grammar itself asks
    for (a score, an enum label) is always the model's answer, never a figure under this law.

    Args:
        mode: The role's grounding mode. `"slots"` (the model cites `{id}` under a digit-free
            grammar, so any written number is invented) changes the law; any other word reads
            figures against the Input.
        web: The call read web pages the judge cannot see. A figure missing from the Input is then
            expected; only one that contradicts the Input fails. Takes precedence over `mode`.
        examples: Domain words the `"slots"` law names as not figures; none by default.

    Returns:
        The law as rubric text, ending in a newline.

    Rationale: ADR-0003.
    """
    if web:
        return _WEB_LAW + " " + _GRAMMAR_VALUES.rstrip() + "\n"
    if mode == "slots":
        ex = examples or LawExamples()
        law = _SLOTS_LAW.format(paraphrase=_listed(ex.paraphrase), fact_names=_listed(ex.fact_names))
        return law + " " + _GRAMMAR_VALUES.rstrip() + "\n"
    return _INPUT_LAW


__all__ = [
    "DIGITS",
    "NUM",
    "NUMBER_WORDS",
    "SMALL_WORDS",
    "LawExamples",
    "canon",
    "digits",
    "hole_echo",
    "law_text",
    "loose",
    "redact",
    "rerenders",
    "shorten",
    "spelled",
    "uncited",
]
