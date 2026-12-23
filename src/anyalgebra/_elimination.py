"""Sparse fraction-free elimination for already validated rational data.

Keep leftmost pivots in the original coordinate order. Rows may be scaled by
any nonzero integer until the final normalization. Neither modular rank tests
nor numerical tolerances are used to decide a pivot.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from fractions import Fraction
from math import gcd
from typing import TypeVar

from anyalgebra._denominators import denominator, scaled
from anyalgebra.core.rational import Rational

_Key = TypeVar("_Key")
Row = dict[int, int]
Pivots = dict[int, Row]
Scalar = int | Fraction | Rational


def update(row: dict[_Key, int], j: _Key, c: int) -> None:
    value = row.get(j, 0) + c
    if value:
        row[j] = value
    else:
        row.pop(j, None)


def integral(
    rows: Iterable[Sequence[Scalar]], *, augment: bool = False
) -> list[Row] | None:
    """Clear denominators row by row, optionally adjoining a negative identity."""
    result = []
    for j, row in enumerate(rows):
        if any(type(x) not in (int, Fraction, Rational) for x in row):
            return None
        d = denominator(row)
        if d is None:
            return None
        entries = {i: scaled(x, d) for i, x in enumerate(row) if x.numerator}
        if augment:
            entries[len(row) + j] = -d
        result.append(entries)
    return result


def cancel(row: Row, pivot: Row, j: int) -> Row:
    """Cancel a pivot with coprime multipliers and control coefficient growth."""
    g = gcd(row[j], pivot[j])
    a, b = pivot[j] // g, row[j] // g
    if a != 1:
        row = {i: a * c for i, c in row.items()}
    for i, c in pivot.items():
        # Fuse the scaled subtraction with sparse zero removal. This
        # inner loop also runs for each right-multiplication recurrence.
        value = row.get(i, 0) - b * c
        if value:
            row[i] = value
        else:
            row.pop(i, None)
    if row and abs(a) > 1:
        common = gcd(*row.values())
        if common > 1:
            row = {i: c // common for i, c in row.items()}
    return row


def eliminate(rows: Iterable[Row]) -> Pivots:
    """Return sparse echelon rows indexed by the first nonzero column."""
    pivots: Pivots = {}
    for source in rows:
        row = source.copy()
        while row:
            j = min(row)
            if j not in pivots:
                pivots[j] = row
                break
            row = cancel(row, pivots[j], j)
    return pivots


def reduce_above(pivots: Pivots) -> tuple[int, ...]:
    """Eliminate above the pivots in place. Each row retains its pivot scale."""
    order = tuple(sorted(pivots))
    for ix in range(len(order) - 1, -1, -1):
        j = order[ix]
        for k in order[:ix]:
            row = pivots[k]
            if j in row:
                pivots[k] = cancel(row, pivots[j], j)
    return order


def kernel(pivots: Pivots, width: int) -> Iterator[tuple[Fraction, ...]]:
    """Back substitute once per free column, in canonical order."""
    order = sorted(pivots.items(), reverse=True)
    zero, one = Fraction(), Fraction(1)
    for j in range(width):
        if j in pivots:
            continue
        vector = [zero] * width
        vector[j] = one
        for k, row in order:
            total = sum(
                (vector[i] * c for i, c in row.items() if i != k and vector[i]), zero
            )
            if total:
                vector[k] = -total / row[k]
        yield tuple(vector)


def coordinates(
    pivots: Pivots, target: Sequence[Rational]
) -> tuple[Rational, ...] | None:
    """Reduce a target against the echelon form of [basis | -I].

    A final marker column records the target's scale throughout cancellation.
    A remaining ambient coordinate means the vector is outside the span.
    """
    raw = integral([target], augment=True)
    if raw is None:
        return None
    width = len(target)
    marker = width + len(pivots)
    row = raw[0]
    row[marker] = -row.pop(width)
    while (j := min(row)) < width:
        if j not in pivots:
            return None
        row = cancel(row, pivots[j], j)
    return tuple(Rational(row.get(i, 0), row[marker]) for i in range(width, marker))
