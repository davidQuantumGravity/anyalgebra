"""Left-associated powers from the orbit of the right multiplication map."""

from __future__ import annotations

from typing import TYPE_CHECKING

from anyalgebra._contraction import coordinates, from_scaled, table_for
from anyalgebra._denominators import denominator, scaled
from anyalgebra._elimination import Pivots, Row, cancel, update
from anyalgebra.core.domains import QQ
from anyalgebra.core.elements import SparseElement

if TYPE_CHECKING:
    from anyalgebra.algebra.multilinear import FiniteMultilinearStructure


def _residue(exponent: int, relation: list[int]) -> list[int]:
    """Return the coefficients of t^exponent modulo t^d - sum c_i t^i."""
    size = len(relation)
    if size == 1:
        return [relation[0] ** exponent]
    if not exponent:
        return [1] + [0] * (size - 1)
    # The leading bit already represents t. In degree two the entire
    # square and reduction fits in two coefficients, t² = c + d t.
    bits = bin(exponent)[3:]
    if size == 2:
        c, d = relation
        u, v = 0, 1
        for bit in bits:
            vv = v * v
            u, v = u * u + c * vv, 2 * u * v + d * vv
            if bit == "1":
                u, v = c * v, u + d * v
        return [u, v]
    p = [0, 1] + [0] * (size - 2)
    for bit in bits:
        # Square and, if needed, shift one place before reducing.
        w = [0] * (2 * size)
        offset = int(bit)
        for i, a in enumerate(p):
            if a:
                w[offset + 2 * i] += a * a
                for j in range(i):
                    w[offset + i + j] += 2 * a * p[j]
        for i in range(len(w) - 1, size - 1, -1):
            if w[i]:
                for j, c in enumerate(relation):
                    w[i - size + j] += w[i] * c
        p = w[:size]
    return p


def _relation(v: Row, basis: Pivots, n: int, degree: int) -> list[int] | None:
    """Prove the first dependence, tracking combinations in the trailing columns."""
    row = v.copy()
    row[n + degree] = 1
    while (j := min(row)) < n:
        if j not in basis:
            basis[j] = row
            return None
        row = cancel(row, basis[j], j)
    # The minimal polynomial on a cyclic subspace divides the characteristic
    # polynomial of an integer matrix over Q. Its monic coefficients are integral.
    divisor = row[n + degree]
    result = []
    for i in range(degree):
        q, r = divmod(-row.get(n + i, 0), divisor)
        if r:
            raise ArithmeticError("nonintegral right multiplication recurrence")
        result.append(q)
    return result


def _combine(
    orbit: list[Row], relation: list[int], power: int, step: int
) -> tuple[Row, int]:
    degree = len(orbit)
    # If the recurrence for R_x itself is integral, remove the entire operator
    # scale first. This avoids huge cancelling powers for idempotents and cycles.
    if step > 1 and all(c % step ** (degree - i) == 0 for i, c in enumerate(relation)):
        relation = [c // step ** (degree - i) for i, c in enumerate(relation)]
        weights = _residue(power, relation)
        weights = [v * step ** (degree - 1 - i) for i, v in enumerate(weights)]
        scale = step ** (degree - 1)
    else:
        weights = _residue(power, relation)
        scale = step**power if any(weights) else 1
    result: Row = {}
    for value, vector in zip(weights, orbit, strict=True):
        if value:
            for i, c in vector.items():
                result[i] = result.get(i, 0) + value * c
    return result, scale


def left_power(
    structure: FiniteMultilinearStructure, x: SparseElement, exponent: int
) -> SparseElement | None:
    """Evaluate R_x^(exponent-1) x with R_x(v) = v*x, even without a unit.

    With X = dx*x and integer operator T = dx*dc*R_x, the k-th orbit
    vector is T^k X. A dependence remains valid after every further T.
    Build only the columns actually visited and bound the dependence search.
    """
    if (
        type(x) is not SparseElement
        or x.parent is not structure.module
        or structure.module.domain is not QQ()
        # A few products do not pay for indexing a fresh algebra or
        # constructing dense right multiplication in high dimension.
        or (
            exponent < 6
            and (
                structure.operation._index is None
                or (structure.module.rank > 8 and len(x._coordinate_pairs) > 4)
            )
        )
        or not structure.operation._native_inputs((x,))
    ):
        return None
    coords = coordinates(x)
    if not coords:
        return x
    dx = denominator(coords.values())
    if dx is None:
        return None
    table = table_for(structure)
    if table.denominator is None:
        return None
    dc, cells = table.integral
    n = structure.module.rank
    if len(coords) == 1 and exponent < 10:
        # A short monomial path needs neither an orbit matrix nor a
        # recurrence. Stop as soon as a product branches into a sum.
        j, scalar = next(iter(coords.items()))
        k = j
        multiplier = 1
        for _ in range(exponent - 1):
            cell = cells.get((k, j), ())
            if not cell:
                return structure.module.zero()
            if len(cell) != 1:
                break
            k, coefficient = cell[0]
            multiplier *= coefficient
        else:
            return from_scaled(
                structure.module,
                {k: scalar.numerator**exponent * multiplier},
                dx**exponent * dc ** (exponent - 1),
            )
    source = {j: scaled(v, dx) for j, v in coords.items()}
    step = dx * dc
    if exponent >= 10 and 2 * len(source) >= n and 3 <= n <= 128:
        q = table.quadratic
        if q is not None:
            # R_X maps the span of e_0 and X into itself. This proves
            # the recurrence for left powers even in a nonassociative
            # algebra. Neither a declared unit nor a type name suffices.
            b = sum(q[i] * t * t for i, t in source.items())
            result, scale = _combine(
                [{0: 1}, source], [b, 2 * source.get(0, 0)], exponent, dx
            )
            return from_scaled(structure.module, result, scale)
    columns: dict[int, Row] = {}
    dense = 2 * len(source) >= n and 4 <= n <= 64 and len(cells) >= n * n // 2
    basis: Pivots = {}
    orbit: list[Row] = []
    v = source
    target = exponent - 1
    # The short case costs only a few operator applications. For high rank
    # cap the auxiliary echelon system even if a recurrence is not found.
    limit = min(n, 64) if exponent >= 10 else 0
    for degree in range(target):
        if degree <= limit and limit:
            relation = _relation(v, basis, n, degree)
            if relation is not None:
                result, scale = _combine(orbit, relation, target, step)
                return from_scaled(structure.module, result, dx * scale)
            orbit.append(v)
        w: Row = {}
        totals = [0] * n if dense else []
        for i, t in v.items():
            column = columns.get(i)
            if column is None:
                column = {}
                for j, value in source.items():
                    for k, c in cells.get((i, j), ()):
                        column[k] = column.get(k, 0) + value * c
                columns[i] = column
            if dense:
                for k, c in column.items():
                    totals[k] += t * c
            else:
                for k, c in column.items():
                    update(w, k, t * c)
        if dense:
            w = {k: c for k, c in enumerate(totals) if c}
        if not w:
            return structure.module.zero()
        v = w
    return from_scaled(structure.module, v, dx * step**target)
