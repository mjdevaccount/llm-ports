"""Exact binomial bounds and a certified confidence threshold, in the standard library.

- `lower_bound(k, n, alpha)` / `upper_bound(k, n, alpha)`: one-sided Clopper-Pearson bounds on a
  success rate from `k` successes in `n` trials. Exact (never anti-conservative), so a promotion
  or a threshold read off them holds at the declared error, not only on average.
- `calibrate`: the lowest confidence threshold whose accepted answers are certified to err at most
  `max_error`, by fixed-sequence testing from the strictest threshold down (stop at the first
  threshold that is not certified). Testing in a fixed order is what keeps the guarantee: picking
  the best-looking threshold after the fact does not hold the declared error rate. Thresholds
  accepting too few cases to certify even with no error are skipped; which ones depends on the
  scores alone, so the skip does not spend the guarantee. The thresholds tested are a grid
  declared before the data is read (`GRID`, steps of 0.01), the learn-then-test shape.

Invariants:
    - Pure: no I/O, no clock, `math` only.
    - A bound the data cannot define (`n == 0`) is None, never a number.
    - `calibrate` never returns a threshold whose certified error exceeds `max_error`; when none
      qualifies the threshold is None, and the caller abstains or escalates.

Rationale: ADR-0060.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_ITER = 200
_EPS = 3e-16
_TINY = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, _ITER + 1):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + num / c
            c = c if abs(c) > _TINY else _TINY
            h *= d * c
        if abs(d * c - 1.0) < _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Return the regularized incomplete beta function `I_x(a, b)` for `a, b > 0`, `0 <= x <= 1`."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_quantile(q: float, a: float, b: float) -> float:
    """Return `x` with `I_x(a, b) == q`, by bisection (monotone in `x`)."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _counts(k: int, n: int) -> bool:
    """True when `(k, n)` is a usable count (`0 <= k <= n`, `n > 0`)."""
    return 0 < n and 0 <= k <= n


def lower_bound(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Return the one-sided `1 - alpha` Clopper-Pearson lower bound on a rate from `k` of `n`.

    Returns:
        The bound in `[0, 1]`; 0.0 when `k == 0`; None when `n == 0` or `k` is outside `[0, n]`.
        Never raises.
    """
    if not _counts(k, n) or not 0.0 < alpha < 1.0:
        return None
    if k == 0:
        return 0.0
    return _beta_quantile(alpha, k, n - k + 1)


def upper_bound(k: int, n: int, alpha: float = 0.05) -> float | None:
    """Return the one-sided `1 - alpha` Clopper-Pearson upper bound on a rate from `k` of `n`.

    Returns:
        The bound in `[0, 1]`; 1.0 when `k == n`; None when `n == 0` or `k` is outside `[0, n]`.
        Never raises.
    """
    if not _counts(k, n) or not 0.0 < alpha < 1.0:
        return None
    if k == n:
        return 1.0
    return _beta_quantile(1.0 - alpha, k + 1, n - k)


@dataclass(frozen=True)
class Threshold:
    """What `calibrate` certified.

    Attributes:
        threshold: The lowest certified confidence threshold (accept a reply scoring at or above
            it); None when no threshold is certified.
        accepted: Calibration cases at or above `threshold`; 0 when None.
        errors: Wrong answers among them.
        coverage: `accepted` over all calibration cases; None when there were none.
        error_bound: The certified upper bound on the error among accepted answers; None when
            nothing was certified.
        reason: One line: what was certified, or why nothing was.
    """

    threshold: float | None
    accepted: int
    errors: int
    coverage: float | None
    error_bound: float | None
    reason: str


#: The thresholds `calibrate` tests by default, strictest first: 1.00, 0.99, ..., 0.01.
GRID: tuple[float, ...] = tuple(round(1.0 - i / 100, 2) for i in range(100))


def calibrate(
    scored: Iterable[tuple[float, bool]],
    *,
    max_error: float,
    alpha: float = 0.05,
    min_accepted: int = 30,
    grid: Sequence[float] = GRID,
) -> Threshold:
    """Return the lowest threshold whose accepted answers err at most `max_error`, certified.

    Args:
        scored: `(confidence, correct)` per held-out calibration case. Hold these out from
            whatever chose the confidence function.
        max_error: The error rate allowed among accepted answers, in `(0, 1)`.
        alpha: The chance the certificate is wrong (one-sided, over the whole fixed sequence).
        min_accepted: The fewest accepted cases a threshold may be certified on; raised to the
            fewest that could certify `max_error` with no error at all.
        grid: The thresholds to test, declared before the data is read; tested strictest first.

    Returns:
        The certified threshold, or one with `threshold=None` naming why. Never raises.
    """
    if not 0.0 < alpha < 1.0 or not 0.0 < max_error < 1.0:
        return Threshold(None, 0, 0, None, None, f"alpha {alpha:g} or max_error {max_error:g} out of (0, 1)")
    cases = sorted(((float(s), bool(c)) for s, c in scored if math.isfinite(s)), key=lambda p: -p[0])
    total = len(cases)
    if total == 0:
        return Threshold(None, 0, 0, None, None, "no calibration cases")
    # Fewer accepted cases than `floor` cannot certify even with no error, so those thresholds are
    # skipped, not tested: which are skipped depends on the scores alone, never on correctness.
    floor = max(min_accepted, math.ceil(math.log(alpha) / math.log1p(-max_error)))
    best: Threshold | None = None
    why = f"fewer than {floor} cases at any threshold"
    accepted = errors = 0
    for t in sorted(set(grid), reverse=True):
        while accepted < total and cases[accepted][0] >= t:
            errors += 0 if cases[accepted][1] else 1
            accepted += 1
        if accepted < floor:
            continue
        bound = upper_bound(errors, accepted, alpha)
        if bound is None or bound > max_error:
            why = f"at {t:g}: {errors}/{accepted} wrong, error bound {bound} > {max_error:g}"
            break
        best = Threshold(
            t, accepted, errors, accepted / total, bound, f"{errors}/{accepted} wrong, error bound {bound:.3g}"
        )
    return best if best is not None else Threshold(None, 0, 0, 0.0, None, why)


__all__ = ["GRID", "Threshold", "betainc", "calibrate", "lower_bound", "upper_bound"]
