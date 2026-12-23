"""Exact trace forms and Jacobi checks on validated sparse entries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb

from anyalgebra._bilinear import IntCell
from anyalgebra._denominators import denominator, scaled

Table = Sequence[Sequence[IntCell]]
Triple = tuple[int, int, int]
Entry = tuple[int, int, Fraction]


def trace_gram(
    operators: Sequence[Sequence[Entry]],
) -> tuple[tuple[Fraction, ...], ...]:
    """Match only transposed nonzeros in Tr(A_i A_j)."""
    n = len(operators)
    d = denominator(q for entries in operators for _, _, q in entries)
    if d is None:
        # Do not combine coprime denominators from unrelated operators.
        fractions: dict[tuple[int, int], list[tuple[int, Fraction]]] = {}
        result = [[Fraction()] * n for _ in operators]
        for i, entries in enumerate(operators):
            for a, b, c in entries:
                fractions.setdefault((a, b), []).append((i, c))
        for (a, b), first in fractions.items():
            for i, x in first:
                for j, y in fractions.get((b, a), ()):
                    if i <= j:
                        result[i][j] += x * y
                        result[j][i] = result[i][j]
        return tuple(map(tuple, result))
    by: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, entries in enumerate(operators):
        for a, b, c in entries:
            by.setdefault((a, b), []).append((i, scaled(c, d)))
    total = [[0] * n for _ in operators]
    for (a, b), coefficients in by.items():
        other = by.get((b, a), ())
        for i, u in coefficients:
            for j, v in other:
                if i <= j:
                    total[i][j] += u * v
    result = [[Fraction()] * n for _ in operators]
    for i in range(n):
        for j in range(i, n):
            if total[i][j]:
                result[i][j] = result[j][i] = Fraction(total[i][j], d * d)
    return tuple(map(tuple, result))


@dataclass(frozen=True, slots=True)
class JacobiCertificate:
    """The certified prefix excludes the failure, direct evaluations include it.

    Seeds are the basis indices selected for direct checks. All other indices
    are inferred only after proving closure under brackets and linearity.
    """

    certified_triples: int
    direct_triples: int
    seeds: tuple[int, ...]
    failure: Triple | None


def _clean(cell: IntCell) -> IntCell:
    if len(cell) == 1 and cell[0][1]:
        return cell
    row: dict[int, int] = {}
    for k, c in cell:
        row[k] = row.get(k, 0) + c
    return tuple((k, c) for k, c in row.items() if c)


def _close(table: Table, proven: set[int], new: int) -> None:
    """Extend D = {x: ad_x is a derivation} under brackets and linearity."""
    pending = [new]
    while pending:
        i = pending.pop()
        if i in proven:
            continue
        for j in proven:
            outside = None
            for k, _ in table[i][j]:
                if k not in proven and k != i:
                    if outside is not None:
                        break
                    outside = k
            else:
                if outside is not None:
                    pending.append(outside)
        proven.add(i)


def _preceding(n: int, i: int, j: int, k: int) -> int:
    """Lexicographic position among the increasing triples, zero-based."""
    return comb(n, 3) - comb(n - i, 3) + comb(n - i - 1, 2) - comb(n - j, 2) + k - j - 1


def _fails(table: Table, i: int, j: int, k: int) -> bool:
    total: dict[int, int] = {}
    for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
        for m, u in table[a][b]:
            for r, v in table[m][c]:
                total[r] = total.get(r, 0) + u * v
    return any(total.values())


def jacobi(raw: Table, *, generate: bool) -> JacobiCertificate:
    """Check a validated alternating integer table, optionally using generators.

    For D = {x : ad_x is a derivation}, x,y in D imply that ad_[x,y]
    equals the commutator of two derivations and is itself a derivation.
    Hence a bracket with only one unknown coordinate proves that coordinate.
    Taking the first unproved index preserves the first lexicographic failure.
    """
    n = len(raw)
    t = [[_clean(c) if c else () for c in row] for row in raw]
    bound = max(
        (sum(abs(v) for _, v in cell) for row in t for cell in row if cell), default=0
    )
    bits = max(1, (3 * bound * bound).bit_length())
    # Each Jacobiator coordinate is strictly smaller than 2**bits in
    # magnitude. Reducing modulo the base, then dividing, proves the signed
    # evaluation vanishes only when every coordinate vanishes.
    packed = (
        [
            [sum(v << (k * bits) for k, v in cell) if cell else 0 for cell in row]
            for row in t
        ]
        if n**3 * bits <= 128_000_000
        else None
    )
    known: set[int] = set()
    seeds: list[int] = []
    visits = 0
    for i in range(n - 2):
        if i in known:
            continue
        seeds.append(i)
        tail = [j for j in range(i + 1, n) if j not in known]
        for j, k in combinations(tail, 2):
            visits += 1
            if packed is None:
                failed = _fails(t, i, j, k)
            else:
                residual = 0
                for u, c in t[i][j]:
                    residual += c * packed[u][k]
                for u, c in t[j][k]:
                    residual += c * packed[u][i]
                for u, c in t[k][i]:
                    residual += c * packed[u][j]
                failed = bool(residual)
            if failed:
                return JacobiCertificate(
                    _preceding(n, i, j, k), visits, tuple(seeds), (i, j, k)
                )
        if generate:
            _close(t, known, i)
    return JacobiCertificate(comb(n, 3), visits, tuple(seeds), None)
