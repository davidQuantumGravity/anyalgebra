"""Bounded, lossless conversion between fractions and integer coordinates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import lcm
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from anyalgebra._bilinear import Formula, Vector
    from anyalgebra.core.rational import Rational

Rationals = tuple[Fraction, ...]
_ZERO = Fraction()


def all_fractions(values: tuple[object, ...]) -> TypeGuard[Rationals]:
    """A tuple of native Fractions needs no input conversion."""
    for value in values:  # noqa: SIM110 - avoid a generator per coordinate vector
        if type(value) is not Fraction:
            return False
    return True


def denominator(
    values: Iterable[Fraction | Rational | int], *, force: bool = False
) -> int | None:
    """Bound accidental bit growth from coprime denominators in auto mode."""
    d = 1
    largest = 1
    for q in values:
        v = q.denominator
        if v == 1:
            continue
        if v > largest:
            largest = v
        if d % v:
            d = lcm(d, v)
            if not force and d.bit_length() > largest.bit_length() + 64:
                return None
    return d


def scaled(q: Fraction | Rational | int, d: int) -> int:
    return q.numerator * (d // q.denominator)


def integers(values: Iterable[Fraction | Rational | int], d: int) -> Vector:
    """Scale a whole vector without a separate function call per coordinate."""
    return tuple([v.numerator * (d // v.denominator) for v in values])


def clear(
    x: Sequence[int | Fraction], y: Sequence[int | Fraction]
) -> tuple[Vector, Vector, int] | None:
    """Return integer inputs with a common output divisor, or decline."""
    dx, dy = denominator(x), denominator(y)
    if dx is None or dy is None:
        return None
    return integers(x, dx), integers(y, dy), dx * dy


def restore(z: Iterable[int], d: int) -> Rationals:
    return tuple([Fraction(v, d) if v else _ZERO for v in z])


def exact_product(rule: Formula, x: Rationals, y: Rationals) -> Rationals | None:
    """Use an integer bilinear rule when clearing denominators is cheap."""
    pair = clear(x, y)
    if pair is None:
        return None
    a, b, d = pair
    return restore(rule.apply(a, b), d * rule.divisor)


SparseRows = Sequence[Sequence[tuple[int, Fraction]]]
_IntegralRows = list[list[tuple[int, int]]]


def _adjoint_commutator(
    x: _IntegralRows, y: _IntegralRows, d: int, weights: tuple[int, ...]
) -> tuple[Rationals, ...] | None:
    """Use one product when both inputs are self-adjoint for D = diag(weights)."""
    n = len(x)
    if len(weights) != n or min(weights, default=0) <= 0:
        return None
    for matrix in (x, y):
        weighted = [[0] * n for _ in range(n)]
        for i, row in enumerate(matrix):
            for j, value in row:
                weighted[i][j] = weights[i] * value
            for j in range(i):
                if weighted[i][j] != weighted[j][i]:
                    return None

    # H = Xᵀ D Y = D X Y, so D [X,Y] = H - Hᵀ. Each pair of
    # output coordinates shares a numerator and has its own scale.
    h = [[0] * n for _ in range(n)]
    for k, terms in enumerate(x):
        for i, value in terms:
            line = h[i]
            u = weights[k] * value
            for j, v in y[k]:
                line[j] += u * v
    out = [[_ZERO] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            diff = h[i][j] - h[j][i]
            if diff:
                t = Fraction(diff, d * weights[i])
                out[i][j] = t
                out[j][i] = (
                    -t if weights[i] == weights[j] else Fraction(-diff, d * weights[j])
                )
    return tuple(map(tuple, out))


def square_product(
    left: SparseRows,
    right: SparseRows,
    *,
    commutator: bool,
    weights: tuple[int, ...] | None = None,
) -> tuple[Rationals, ...] | None:
    """Multiply sparse exact rows into a dense square matrix in one scale."""
    n = len(left)
    if min(sum(map(len, left)), sum(map(len, right))) < n:
        return None
    dx = denominator(v for row in left for _, v in row)
    dy = denominator(v for row in right for _, v in row)
    if dx is None or dy is None:
        return None
    x = [[(j, scaled(v, dx)) for j, v in row] for row in left]
    y = [[(j, scaled(v, dy)) for j, v in row] for row in right]
    if commutator and weights is not None:
        exact = _adjoint_commutator(x, y, dx * dy, weights)
        if exact is not None:
            return exact
    rows = []
    for i in range(n):
        result = [0] * n
        for k, u in x[i]:
            for j, v in y[k]:
                result[j] += u * v
        if commutator:
            for k, u in y[i]:
                for j, v in x[k]:
                    result[j] -= u * v
        rows.append(restore(result, dx * dy))
    return tuple(rows)
