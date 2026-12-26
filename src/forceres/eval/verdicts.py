"""Applies the rules for calling a hypothesis supported (D-006, D-035) to counts per seed."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from forceres.eval.stats import wilson

Counts = Sequence[tuple[int, int]]  # (episodes counted, episodes run) for each training seed


def pooled(counts: Counts) -> tuple[int, int, float, float]:
    k, n = sum(c for c, _ in counts), sum(n for _, n in counts)
    return k, n, *wilson(k, n)


def _clearly_above(a: Counts, b: Counts) -> bool:
    return pooled(a)[2] > pooled(b)[3]


def _above_at_every_seed(a: Counts, b: Counts) -> bool:
    return all(x / n > y / m for (x, n), (y, m) in zip(a, b, strict=True))


def compare(higher: Counts, lower: Counts) -> str:
    """Is the first rate higher? Pooled 95% intervals must not overlap and all seeds must agree."""
    if _clearly_above(higher, lower) and _above_at_every_seed(higher, lower):
        return "supported"
    if _clearly_above(lower, higher) and _above_at_every_seed(lower, higher):
        return "opposite"
    return "inconclusive"


def widens(fused_1: Counts, raw_1: Counts, fused_4: Counts, raw_4: Counts) -> str:
    """Is E4's lead over E3 larger at 4 times the noise? (D-035)"""

    def leads(fused: Counts, raw: Counts) -> list[Fraction]:  # exact, so that ties stay ties
        return [Fraction(x, n) - Fraction(y, m) for (x, n), (y, m) in zip(fused, raw, strict=True)]

    larger = all(b > a for a, b in zip(leads(fused_1, raw_1), leads(fused_4, raw_4), strict=True))
    return "supported" if larger and _clearly_above(fused_4, raw_4) else "inconclusive"
