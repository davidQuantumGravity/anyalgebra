"""Exact alternating products on sparse, possibly lazy, basis tables."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from itertools import combinations

from anyalgebra._denominators import denominator, scaled

Cell = tuple[tuple[int, Fraction], ...]
Pair = tuple[int, int]


def _unordered_pairs(
    x: Mapping[int, object], y: Mapping[int, object]
) -> Iterator[Pair]:
    """Visit each unordered support pair once without storing a set of pairs."""
    for i in x:
        for j in y:
            if i < j:
                yield i, j
            elif i > j and (j not in x or i not in y):
                yield j, i


def alternating(
    left: Sequence[int | Fraction],
    right: Sequence[int | Fraction],
    basis: Callable[[int, int], Cell] | Mapping[Pair, Cell],
) -> tuple[Fraction, ...]:
    """Contract [i,j] against x_i y_j - x_j y_i for i < j.

    Callers supply equally sized exact vectors and an antisymmetric table.
    Lazy tables only need the active upper triangle, even for a cold call.
    """
    x = {i: a for i, a in enumerate(left) if a.numerator}
    y = {i: b for i, b in enumerate(right) if b.numerator}
    total = [Fraction()] * len(left)
    if not x or not y:
        return tuple(total)
    pairs: Iterator[Pair]
    if not callable(basis) and len(basis) < len(x) * len(y):
        pairs = ((i, j) for i, j in basis if i < j)
    elif x.keys() == y.keys():
        # The support comes from enumerate, hence every combination is ordered.
        pairs = combinations(x, 2)
    else:
        pairs = _unordered_pairs(x, y)
    dx, dy = denominator(x.values()), denominator(y.values())
    if dx is None or dy is None:
        for i, j in pairs:
            weight = left[i] * right[j] - left[j] * right[i]
            if weight:
                cell = basis(i, j) if callable(basis) else basis.get((i, j), ())
                for k, c in cell:
                    total[k] += c * weight
        return tuple(total)
    a = {i: scaled(q, dx) for i, q in x.items()}
    b = {j: scaled(q, dy) for j, q in y.items()}
    # Group equal coefficient denominators so an unseen basis cell never
    # forces a global table scan or a large common denominator.
    sums: dict[tuple[int, int], int] = {}
    for i, j in pairs:
        p = a.get(i, 0) * b.get(j, 0) - a.get(j, 0) * b.get(i, 0)
        if not p:
            continue
        cell = basis(i, j) if callable(basis) else basis.get((i, j), ())
        for k, c in cell:
            key = (k, c.denominator)
            sums[key] = sums.get(key, 0) + c.numerator * p
    for (k, d), v in sums.items():
        if v:
            term = Fraction(v, d * dx * dy)
            total[k] = total[k] + term if total[k] else term
    return tuple(total)
