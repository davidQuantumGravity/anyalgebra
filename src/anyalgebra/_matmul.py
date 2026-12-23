"""Exact matrix dot products over binary algebras, in left-to-right order."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from operator import mul
from typing import TYPE_CHECKING, cast

from anyalgebra._bilinear import Transform, Vector
from anyalgebra._contraction import from_scaled
from anyalgebra._denominators import denominator, scaled
from anyalgebra.core.domains import _RationalElement
from anyalgebra.core.elements import SparseElement
from anyalgebra.easy import Element

if TYPE_CHECKING:
    from anyalgebra.matrices import Mat

_Block = dict[int, dict[int, int]]
_Lines = list[tuple[_Block, int]]
_Transformed = dict[int, Vector]
_RawLine = list[tuple[int, tuple[tuple[int, _RationalElement], ...]]]


def _clear(lines: Iterable[tuple[Element, ...]]) -> _Lines | None:
    """One scale per left row or right column, shared across its nonzero entries."""
    result: _Lines = []
    for line in lines:
        # ordinary_entries has checked the domain, parent and payload type.
        # Read immutable sparse pairs directly, avoiding a second dictionary
        # of unscaled coordinates for every nonzero matrix entry.
        terms = cast(
            _RawLine,
            [
                (k, e.raw._coordinate_pairs)
                for k, e in enumerate(line)
                if e.raw._coordinate_pairs
            ],
        )
        d = denominator(c.value for _, v in terms for _, c in v)
        if d is None:
            return None
        if d == 1:
            block = {k: {i: c.value.numerator for i, c in v} for k, v in terms}
        else:
            block = {k: {i: scaled(c.value, d) for i, c in v} for k, v in terms}
        result.append((block, d))
    return result


def _encode(
    lines: _Lines, n: int, transform: Transform
) -> list[tuple[_Transformed, int]]:
    repeated: dict[Vector, Vector] = {}

    def encode(entry: dict[int, int]) -> Vector:
        dense = [0] * n
        for i, v in entry.items():
            dense[i] = v
        key = tuple(dense)
        if n < 16:
            return transform(key)
        if key not in repeated:
            repeated[key] = transform(key)
        return repeated[key]

    return [({k: encode(v) for k, v in terms.items()}, d) for terms, d in lines]


def _smallest(lines: _Lines) -> dict[int, int]:
    """Use the shortest nonzero entry to estimate the work per product."""
    return min((e for row, _ in lines for e in row.values()), key=len, default={})


def ordinary_entries(left: Mat, right: Mat) -> bool:
    """Only fuse literal elements with the matrix's declared parent."""
    source = left.algebra
    return all(
        type(v) is Element
        and v.algebra is source
        and type(v.raw) is SparseElement
        and v.raw.parent is source.structure.module
        and source.structure.operation._native_inputs((v.raw,))
        for matrix in (left, right)
        for row in matrix
        for v in row
    )


_Encoded = list[tuple[_Transformed, int]]


@dataclass(frozen=True, slots=True)
class _Prepared:
    """Private, read-only transforms owned by one frequently used operand."""

    table: object
    entries: tuple[tuple[object, ...], ...]
    lines: _Lines
    encoded: _Encoded | None

    def valid(self, matrix: Mat) -> bool:
        return (
            self.table is matrix.algebra.structure.operation._index
            and len(self.entries) == len(matrix.entries)
            and all(
                len(old) == len(row)
                and all(
                    pairs is value.raw._coordinate_pairs
                    for pairs, value in zip(old, row, strict=True)
                )
                for old, row in zip(self.entries, matrix.entries, strict=True)
            )
        )


def _prepared(matrix: Mat, left: bool) -> _Prepared | None:
    cached = matrix._left if left else matrix._right
    if isinstance(cached, _Prepared) and cached.valid(matrix):
        return cached
    return None


def _remember(matrix: Mat, left: bool, lines: _Lines, encoded: _Encoded | None) -> None:
    # First use only marks the role. Build a snapshot on reuse and bound
    # both the retained scalar count and the width of large integers.
    cached = matrix._left if left else matrix._right
    saved: _Prepared | bool = True
    if cached is not None and matrix.rows * matrix.columns <= 4096:
        size = sum(len(v) for row, _ in lines for v in row.values())
        if encoded is not None:
            size += sum(len(v) for row, _ in encoded for v in row.values())
        if size <= 32_768:
            bits = sum(
                t.bit_length()
                for row, _ in lines
                for v in row.values()
                for t in v.values()
            )
            if encoded is not None:
                bits += sum(
                    t.bit_length()
                    for row, _ in encoded
                    for v in row.values()
                    for t in v
                )
            if bits <= 4_000_000:
                saved = _Prepared(
                    matrix.algebra.structure.operation._index,
                    tuple(
                        tuple(e.raw._coordinate_pairs for e in row) for row in matrix
                    ),
                    lines,
                    encoded,
                )
    if left:
        matrix._left = saved
    else:
        matrix._right = saved


def matmul(left: Mat, right: Mat) -> list[list[Element]] | None:
    """Fuse the dot products or return None for ordinary element dispatch."""
    source = left.algebra
    if left.columns == 1 and left.rows == right.columns == 1:
        return [[left[0, 0] * right[0, 0]]]
    if not ordinary_entries(left, right):
        return None
    a_cache, b_cache = _prepared(left, True), _prepared(right, False)
    rows = a_cache.lines if a_cache else _clear(left)
    cols = b_cache.lines if b_cache else _clear(zip(*right.entries, strict=True))
    if rows is None or cols is None:
        return None
    n = source.rank
    if n >= 16 and source.structure.operation._index is None:
        # Avoid building a full table for a few isolated basis products.
        count = sum(
            len(e) for lines in (rows, cols) for row, _ in lines for e in row.values()
        )
        if count <= 16:
            return None
    table = source._product_table
    if table.denominator is None:
        return None
    module = source.structure.module

    def finish(t: dict[int, int], d: int) -> Element:
        return Element(source, from_scaled(module, t, d))

    # A linear output transform commutes with the sum over the shared
    # matrix index. Apply it only once per output. Reuse the left and
    # right transforms across every row and column. Bound expanded storage.
    u, v = _smallest(rows), _smallest(cols)
    if (
        table.use_formula(len(u) * len(v), u, v)
        and table.formula.products * sum(len(row) for row, _ in rows + cols)
        <= 1_000_000
    ):
        rule = table.formula
        if a_cache is not None and a_cache.encoded is not None:
            first = a_cache.encoded
        else:
            first = _encode(rows, n, rule.left)
            _remember(left, True, rows, first)
        if b_cache is not None and b_cache.encoded is not None:
            second = b_cache.encoded
        else:
            second = _encode(cols, n, rule.right)
            _remember(right, False, cols, second)

        def transformed(x: _Transformed, y: _Transformed, d: int) -> Element:
            common = x.keys() & y.keys()
            if not common:
                return source.zero
            first_index = common.pop()
            products = list(map(mul, x[first_index], y[first_index]))
            for k in common:
                for i, (a, b) in enumerate(zip(x[k], y[k], strict=True)):
                    products[i] += a * b
            return finish(
                {i: v for i, v in enumerate(rule.output(tuple(products))) if v},
                d * rule.divisor,
            )

        if n >= 16 and left.rows * right.columns * left.columns <= 32_768:
            # Equal transformed inputs share a tuple, held alive by the
            # two line arrays. A permutation of summands preserves a dot
            # product, but the order of the two factors must be retained.
            dots: dict[tuple[int, tuple[tuple[int, int], ...]], SparseElement] = {}

            def shared(x: _Transformed, y: _Transformed, d: int) -> Element:
                key = d, tuple(sorted((id(x[k]), id(y[k])) for k in x if k in y))
                if key in dots:
                    return Element(source, dots[key])
                value = transformed(x, y, d)
                dots[key] = value.raw
                return value

            return [[shared(a, b, dx * dy) for b, dy in second] for a, dx in first]
        return [[transformed(a, b, dx * dy) for b, dy in second] for a, dx in first]

    if a_cache is None:
        _remember(left, True, rows, None)
    if b_cache is None:
        _remember(right, False, cols, None)

    def dot(x: _Block, y: _Block, d: int) -> Element:
        total: dict[int, int] = {}
        for k in x.keys() & y.keys():
            table.accumulate(total, x[k], y[k])
        return finish(total, d * table.integral[0])

    return [[dot(a, b, dx * dy) for b, dy in cols] for a, dx in rows]
