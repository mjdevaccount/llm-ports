---
status: accepted
date: 2026-12-10
---

# A clock time is one figure

Amends ADR-0027 for one shape: in free prose, a time written on a clock is one figure, licensed
by an input that shows that time on a clock, and never three digit runs each licensed on its own.
The judge's statement of the law (`law_text`) is unchanged.

## Context and problem statement

The law reads digit runs (`NUM`), and a colon ends one. A clock is therefore two or three runs:
`15:10:23.717755` reads as 15, 10 and 23.717755. A reply that copies that clock to the second,
"at 15:10:23", writes a bare `23`. No input printed 23, and a whole number is never a rounding
(ADR-0027), so the reply was scored as inventing a figure. The same reading refused "9:30" beside
an input's "09:30": an integer keeps its zeros (`canon`), so `9` is not `09`.

Neither reply invented anything. Both show the input's one time, no finer than the input printed
it.

Measured in one consumer: every prompt of three roles carried a sub-second clock over seven days,
because a timestamp serialised with its default text form prints microseconds, and a reply that
quoted one failed on its seconds field. That consumer cut the fraction off every clock before the
model and the grader read it. The cut works, and it is the law's reading being repaired outside
the law.

## Decision drivers

- One law: a reply that copies a time from its input invents no figure (ADR-0003).
- A licence is narrow. The reply's clock must be the input's clock: the same hour and minute, and
  nothing finer than the input printed.
- Nothing licensed today is refused. A clock no input shows is read run by run, as before.
- A seconds field on its own stays a figure: "23 contracts" beside `15:10:23.717755` is named.

## Considered options

1. Leave the law, and cut every clock at each consumer's seam.
2. Drop leading zeros and decimals from every run beside a colon.
3. Read a clock as one figure, licensed by an input's clock of the same time.

## Decision outcome

Option 3, in `numbers.loose(rerender=True)`:

- A clock is `H:MM`, `H:MM:SS` or `H:MM:SS.f`: an hour of one or two digits, minutes and seconds
  of two digits from 00 to 59. A ratio ("3:1") is none. A run that continues past the shape
  ("15:10.5", "15:10:23,5", "1:15:10:23") is none.
- A clock reads by its time: the hour by value ("09" is "9"), then each finer part as written.
  Zeros past the second are no finer ("15:10:23.000" is "15:10:23").
- An input's clock shows its time, and that time cut to the second and to the minute. A reply's
  clock is licensed when an input shows it: "15:10:23" and "15:10" for `15:10:23.717755`, "9:30"
  for `09:30`, "09:30" for `9:30`.
- A clock reads down, never up. "15:10:24" for `15:10:23.717755` is not that time, and a cut
  fraction ("15:10:23.71") is not licensed as a clock.
- A reply's clock that no input shows is read as it always was, run by run. So "15:10" beside the
  loose runs 15 and 10 still passes, "15:10:24" names `24`, and "15:10:23.72" passes as the
  rounding of 23.717755 it is.
- With `rerender=False` (the belts, `uncited`) nothing changes: a belt over values code printed
  compares them as printed.

Option 1 repairs the reading once per consumer and leaves "9:30" refused. Option 2 licenses a bare
"23" and a bare "9" anywhere in the reply, which is the invented small integer ADR-0027 exists to
catch.

### Consequences

- Good: a copied clock, cut to the second or the minute or written without its leading zero, is no
  invention. A consumer that cut sub-second clocks before the law can stop.
- Good: the licence needs the input's own hour and minute, so a dense prompt licenses no more
  clocks than it prints.
- Neutral: a twelve-hour reading is not a re-rendering. "3:45 PM" beside `15:45` names `3`.
- Neutral: a UTC offset printed as `+00:00` is a clock to this reader, and licenses a reply's
  "0:00". Nothing on the page tells an offset from a time.
- Bad: a duration or a score written as a clock is one too. Beside an input's "ran 12:30" a
  reply's "12:30" is licensed as that clock, where exact comparison licensed the same two runs.

## More information

`tests/grounding/test_number_law.py` states the rule the slow way (clauses `8 ...`; a `Clock` is
built from its parts, so the statement parses nothing, and the generated replies cut, unpad and
move a prompt's clock) and holds `loose` equal to it. `tests/grounding/test_numbers.py`
(`TestAClockIsOneFigure`) pins each direction and each shape that is no clock.
