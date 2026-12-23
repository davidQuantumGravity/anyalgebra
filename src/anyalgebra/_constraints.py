"""Sparse exact constraint systems assembled from nonzero structure constants.

A single common denominator scales a binary table. A homogeneous linear
condition can be multiplied by any nonzero power of that denominator.
The unit and composition equations explicitly restore the relative scales.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from itertools import chain

from anyalgebra._bilinear import IntCells
from anyalgebra._elimination import Pivots, Row, eliminate, kernel, update
from anyalgebra.core.rational import Rational

_Triples = dict[tuple[int, int, int], Row]
_Arrows = dict[int, list[tuple[int, int, int]]]
Associator = dict[tuple[int, int, int, int], int]


def solutions(pivots: Pivots, width: int) -> Iterator[tuple[Rational, ...]]:
    for vector in kernel(pivots, width):
        yield tuple(Rational(x.numerator, x.denominator) for x in vector)


def derivation_rows(n: int, cells: IntCells) -> _Triples:
    # For each nonzero c_ij^k, contribute to D(xy)-D(x)y-xD(y).
    rows: _Triples = defaultdict(dict)
    for (i, j), terms in cells.items():
        for k, c in terms:
            for r in range(n):
                update(rows[i, j, r], r * n + k, c)
                update(rows[r, j, k], i * n + r, -c)
                update(rows[i, r, k], j * n + r, -c)
    return rows


def paths(cells: IntCells) -> Associator:
    """Return (xy)z - x(yz), indexed only at composable nonzero constants."""
    left: _Arrows = defaultdict(list)
    right: _Arrows = defaultdict(list)
    for (i, j), terms in cells.items():
        for k, c in terms:
            left[i].append((j, k, c))
            right[j].append((i, k, c))
    terms3: Associator = {}
    for (i, j), terms in cells.items():
        for k, c in terms:
            for h, r, v in left[k]:
                update(terms3, (i, j, h, r), c * v)
            for h, r, v in right[k]:
                update(terms3, (h, i, j, r), -c * v)
    return terms3


def nucleus_rows(assoc: Associator) -> list[_Triples]:
    slots: list[_Triples] = [defaultdict(dict) for _ in range(3)]
    for (i, j, k, r), v in assoc.items():
        slots[0][j, k, r][i] = v
        slots[1][i, k, r][j] = v
        slots[2][i, j, r][k] = v
    return slots


def commutation(cells: IntCells) -> dict[tuple[int, int], Row]:
    rows: dict[tuple[int, int], Row] = defaultdict(dict)
    for (i, j), terms in cells.items():
        for k, c in terms:
            update(rows[j, k], i, c)
            update(rows[i, k], j, -c)
    return rows


def has_unit(n: int, d: int, cells: IntCells) -> bool:
    rows: _Triples = defaultdict(dict)
    for j in range(n):
        rows[0, j, j][n] = d
        rows[1, j, j][n] = d
    for (i, j), terms in cells.items():
        for k, c in terms:
            rows[0, j, k][i] = c
            rows[1, i, k][j] = c
    return n not in eliminate(rows.values())


def nuclear(
    assoc: Associator, slots: tuple[int, ...], cells: IntCells | None = None
) -> Pivots:
    rows = nucleus_rows(assoc)
    system = chain.from_iterable(rows[i].values() for i in slots)
    if cells is None:
        return eliminate(system)
    return eliminate(chain(system, commutation(cells).values()))


class Invariants:
    """Share one validated table and the ranks needed by an algebra report."""

    def __init__(self, n: int, d: int, cells: IntCells, *, separate: bool) -> None:
        self.n, self.d, self.cells = n, d, cells
        self.assoc = paths(cells)
        self.comm = commutation(cells)
        self.individual: tuple[int, ...] = ()
        if separate:
            # The combined kernels need only the pivot rows of each slot.
            slots = [eliminate(s.values()) for s in nucleus_rows(self.assoc)]
            self.individual = tuple(n - len(pivots) for pivots in slots)
            common = eliminate(chain.from_iterable(s.values() for s in slots))
        else:
            common = nuclear(self.assoc, (0, 1, 2))
        self.nucleus = n - len(common)
        self.center = n - len(eliminate(chain(common.values(), self.comm.values())))
        self.derivations = n * n - len(eliminate(derivation_rows(n, cells).values()))

    def annihilators(self) -> tuple[int, int, int]:
        left: dict[tuple[int, int], Row] = defaultdict(dict)
        right: dict[tuple[int, int], Row] = defaultdict(dict)
        for (i, j), terms in self.cells.items():
            for k, c in terms:
                if c:
                    left[j, k][i] = c
                    right[i, k][j] = c
        l_pivots = eliminate(left.values())
        r_pivots = eliminate(right.values())
        both = eliminate(chain(l_pivots.values(), r_pivots.values()))
        return self.n - len(l_pivots), self.n - len(r_pivots), self.n - len(both)


def associator_at(cells: IntCells, i: int, j: int, k: int) -> Row:
    """Check one triple without materializing the entire associator."""
    row: Row = {}
    for p, c in cells.get((i, j), ()):
        for r, v in cells.get((p, k), ()):
            update(row, r, c * v)
    for p, c in cells.get((j, k), ()):
        for r, v in cells.get((i, p), ()):
            update(row, r, -c * v)
    return row


def _xor_alternative(n: int, cells: IntCells) -> bool | None:
    """For XOR-graded tables every term of either law ends at i XOR j XOR k."""
    if n & (n - 1) or len(cells) != n * n:
        return None
    rows = [[0] * n for _ in range(n)]
    for (i, j), terms in cells.items():
        if len(terms) != 1 or terms[0][0] != i ^ j:
            return None
        rows[i][j] = terms[0][1]
    for i, x in enumerate(rows):
        for j in range(i, n):
            y = rows[j]
            ij = i ^ j
            scale = x[j] + y[i]
            for k, z in enumerate(rows):
                if scale * rows[ij][k] != y[k] * x[j ^ k] + x[k] * y[i ^ k]:
                    return False
                if scale * z[ij] != z[i] * rows[k ^ i][j] + z[j] * rows[k ^ j][i]:
                    return False
    return True


def alternative(n: int, cells: IntCells, probe: int) -> bool:
    # A single failure suffices. Successful probes never certify the law.
    # [x², x] needs only one traversal of the square. Symmetric cells
    # cancel before accumulation, including the coefficient of x itself.
    square = cells.get((probe, probe), ())
    if len(square) == 1:
        # Canonical cells have sorted, nonzero coefficients. For a
        # single nonzero summand equality is a direct cell comparison.
        p, _ = square[0]
        if cells.get((p, probe), ()) != cells.get((probe, p), ()):
            return False
    elif square:
        residual: Row = {}
        for p, c in square:
            left = cells.get((p, probe), ())
            right = cells.get((probe, p), ())
            if left != right:
                for r, v in left:
                    residual[r] = residual.get(r, 0) + c * v
                for r, v in right:
                    residual[r] = residual.get(r, 0) - c * v
        if any(residual.values()):
            return False
    if n > 8:
        for i in range(min(n, 8)):
            for j in (n - 1, n // 2, 0):
                if associator_at(cells, i, i, j) or associator_at(cells, j, i, i):
                    return False
                x = associator_at(cells, i, probe, j)
                y = associator_at(cells, probe, i, j)
                if any(y.get(k, 0) != -v for k, v in x.items()) or len(x) != len(y):
                    return False
    if n <= 32:
        answer = _xor_alternative(n, cells)
        if answer is not None:
            return answer
    if n**4 > 1_000_000 or n**3 > 50_000:
        # Stream the same adjacent transpositions with bounded memory.
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    row = associator_at(cells, i, j, k)
                    if row:
                        neg = {r: -v for r, v in row.items()}
                        if neg != associator_at(cells, j, i, k) or neg != associator_at(
                            cells, i, k, j
                        ):
                            return False
        return True
    a = paths(cells)
    return all(
        a.get((j, i, k, r), 0) == -v and a.get((i, k, j, r), 0) == -v
        for (i, j, k, r), v in a.items()
    )


def composition(
    d: int, cells: IntCells, signs: tuple[int, ...], one: int
) -> bool | None:
    """Collect coefficients of N(xy) - N(x)N(y) by symmetric monomial."""
    symmetric: dict[tuple[int, int, int], int] = {}
    producers: _Arrows = defaultdict(list)
    for (a, b), terms in cells.items():
        for k, v in terms:
            update(symmetric, (a, b, k), v * signs[b])
            update(symmetric, (b, a, k), v * signs[b])
            producers[k].append((a, b, v))
    if any(k != one for _, _, k in symmetric):
        return False
    # G_ij = 2 d <e_i,e_j> and P = d xy. Then 2 G(P,P) = d G(x,x) G(y,y).
    g = {(i, j): v for (i, j, _), v in symmetric.items()}
    # Decline a large dense expansion before allocating the quartic residual.
    if (
        len(g) ** 2 + sum(len(producers[a]) * len(producers[b]) for a, b in g)
        > 1_000_000
    ):
        return None
    residual: Associator = {}
    for (a, b), v in g.items():
        for i, j, t in producers[a]:
            for k, h, u in producers[b]:
                key = (i, k, j, h) if i <= k else (k, i, j, h)
                if j > h:
                    key = (*key[:2], h, j)
                update(residual, key, 2 * t * u * v)
        for (i, j), w in g.items():
            key = (min(a, b), max(a, b), min(i, j), max(i, j))
            update(residual, key, -d * v * w)
    return not residual
