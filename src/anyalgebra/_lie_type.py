"""Recognize a semisimple Lie algebra over ``Q`` in any basis, without its roots.

A generic Cartan subalgebra has roots in a number field of enormous degree,
up to the order of the Weyl group.  The type does not need them one by one.
Let ``x`` be a regular element, ``H`` its centralizer and ``K`` the Killing
form.  The roots are the points ``a`` of the algebra ``F_p[t]/P``, where ``P``
is the polynomial of ``ad x`` on the root spaces, and sums over all roots are
traces of that algebra.  Three numbers decide the type of an algebra whose
components are all isomorphic: its dimension, its rank, and the sum over the
roots of ``(a, a)^2``.  With the Killing form a long root has
``(a, a) = 1/h``, where ``h`` is the dual Coxeter number.

**Why a computation modulo a prime decides this.**  Let ``p`` be a prime that
divides no denominator of the structure constants, for which the Killing form
stays nondegenerate, and for which ``x`` has distinct nonzero eigenvalues
modulo ``p`` on a complement of an abelian centralizer of dimension ``r``.
Then the root spaces lift to the ``p``-adic integers by Hensel's lemma, ``r``
is the rank, and the scalar products of the lifted roots are rational numbers
whose reductions are the ones computed here.  Those rational numbers come
from a short list, and the prime is larger than every numerator that can
occur, so equality modulo ``p`` is equality.  A prime or an element that
fails one of the conditions is noticed and replaced.

**Several simple components.**  The components correspond to the field
embeddings of the centroid.  An element ``f`` of the centroid is found over
``Q`` exactly, its minimal polynomial is factored over ``Q``, and each factor
gives an ideal that is simple over ``Q``.  Over the reals, a real root of a
factor is one simple real algebra and a pair of complex roots is one complex
simple algebra regarded as real.  The signature at each real root follows
from the exact signatures of ``K(q(f) u, v)`` for quadratic polynomials ``q``
that are negative at that root only.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from fractions import Fraction
from math import gcd, lcm

from anyalgebra import _polynomials as poly
from anyalgebra._elimination import eliminate, integral, kernel, reduce_above
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra, Vector, _Span, inertia

Type = tuple[str, int]
Table = list[list[tuple[int, int, int]]]  # i -> (j, k, c) with [x_i, x_j] = c x_k + ...
Rows = list[list[int]]


# --- the list of types -------------------------------------------------------


def _root_counts(family: str, rank: int) -> tuple[int, int, int, int]:
    """Return long roots, short roots, the length ratio, the dual Coxeter number."""
    n = rank
    if family == "A":
        return n * (n + 1), 0, 1, n + 1
    if family == "B":
        return 2 * n * (n - 1), 2 * n, 2, 2 * n - 1
    if family == "C":
        return 2 * n, 2 * n * (n - 1), 2, n + 1
    if family == "D":
        return 2 * n * (n - 1), 0, 1, 2 * n - 2
    return {
        ("E", 6): (72, 0, 1, 12),
        ("E", 7): (126, 0, 1, 18),
        ("E", 8): (240, 0, 1, 30),
        ("F", 4): (24, 24, 2, 9),
        ("G", 2): (6, 6, 3, 4),
    }[family, rank]


def square_sum(family: str, rank: int) -> Fraction:
    """Return the sum over the roots of ``(a, a)^2`` for the Killing form."""
    long, short, ratio, dual = _root_counts(family, rank)
    return Fraction(long, dual**2) + Fraction(short, (ratio * dual) ** 2)


def types_with(rank: int, dimension: int) -> list[Type]:
    """Return the simple types with a rank and dimension: one, two or three."""
    names = [("A", 1), ("B", 2), ("C", 3), ("D", 4)]
    found = [(family, rank) for family, least in names if rank >= least]
    found += [
        kind
        for kind in (("E", 6), ("E", 7), ("E", 8), ("F", 4), ("G", 2))
        if kind[1] == rank
    ]
    return [kind for kind in found if sum(_root_counts(*kind)[:2]) + rank == dimension]


# --- linear algebra modulo a prime -------------------------------------------


def _reduce(value: Fraction, p: int) -> int | None:
    if value.denominator % p == 0:
        return None
    return value.numerator * pow(value.denominator, -1, p) % p


def _table(algebra: LieAlgebra, p: int) -> Table | None:
    table: Table = [[] for _ in range(algebra.dimension)]
    known: dict[Fraction, int] = {}
    for (i, j), cell in algebra._cells.items():
        for k, c in cell:
            value = known.get(c)
            if value is None:
                value = _reduce(c, p)
                if value is None:
                    return None
                known[c] = value
            table[i].append((j, k, value))
    return table


def _adjoint(table: Table, x: Sequence[int], p: int) -> Rows:
    """Return the matrix of ``ad x`` modulo ``p``, acting on columns."""
    size = len(table)
    rows = [[0] * size for _ in range(size)]
    for value, entries in zip(x, table, strict=True):
        if value:
            for j, k, c in entries:
                rows[k][j] += value * c
    return [[value % p for value in row] for row in rows]


def _apply(rows: Rows, v: Sequence[int], p: int) -> list[int]:
    return [sum(map(int.__mul__, row, v)) % p for row in rows]


def _echelon(rows: Rows, p: int) -> dict[int, list[int]]:
    """Return reduced echelon rows by pivot column."""
    pivots: dict[int, list[int]] = {}
    for source in rows:
        row = list(source)
        for column, other in pivots.items():
            factor = row[column]
            if factor:
                row = [(a - factor * b) % p for a, b in zip(row, other, strict=True)]
        pivot = next((k for k, value in enumerate(row) if value), None)
        if pivot is None:
            continue
        inverse = pow(row[pivot], -1, p)
        row = [value * inverse % p for value in row]
        for column, other in pivots.items():
            factor = other[pivot]
            if factor:
                pivots[column] = [
                    (a - factor * b) % p for a, b in zip(other, row, strict=True)
                ]
        pivots[pivot] = row
    return pivots


def _null(rows: Rows, width: int, p: int) -> Rows:
    pivots = _echelon(rows, p)
    found = []
    for free in range(width):
        if free not in pivots:
            vector = [0] * width
            vector[free] = 1
            for column, row in pivots.items():
                vector[column] = -row[free] % p
            found.append(vector)
    return found


# --- the modular invariants --------------------------------------------------


class _Invariants:
    """Rank, number of components, and the sum of ``(a, a)^2`` modulo ``p``."""

    __slots__ = ("components", "p", "rank", "squares")

    def __init__(self, rank: int, components: int, squares: int, p: int) -> None:
        self.rank, self.components = rank, components
        self.squares, self.p = squares, p


def _invariants(
    table: Table, x: Sequence[int], p: int, rng: random.Random
) -> _Invariants | None:
    """Return the invariants, or None if ``x`` or ``p`` fails a condition."""
    size = len(table)
    matrix = _adjoint(table, x, p)
    centralizer = _null(matrix, size, p)
    rank = len(centralizer)
    count = size - rank
    v = [rng.randrange(p) for _ in range(size)]
    u = [rng.randrange(p) for _ in range(size)]
    orbit = [v]
    for _ in range(2 * count + 3):
        orbit.append(_apply(matrix, orbit[-1], p))
    values = [sum(map(int.__mul__, u, w)) % p for w in orbit]
    minimal = poly.recurrence(values, p)
    # Distinct nonzero eigenvalues, one for each root, and zero on the rest.
    if len(minimal) != count + 2 or minimal[0] or not minimal[1]:
        return None
    roots = minimal[1:]
    if len(poly.common_divisor(roots, poly.derivative(roots, p), p)) != 1:
        return None
    adjoints = [_adjoint(table, h, p) for h in centralizer]
    if any(any(_apply(adjoint, h, p)) for adjoint in adjoints for h in centralizer):
        return None

    def numerator(sequence: Sequence[int]) -> poly.Poly:
        found = [
            sum(minimal[m] * sequence[m - j - 1] for m in range(j + 1, count + 2)) % p
            for j in range(count + 1)
        ]
        return poly.divide(found, roots, p)[1]

    # u . v restricted to each root space is nonzero, because ``minimal``
    # has full degree, so the value of every root on h can be read off.
    inverse = poly.invert(numerator(values), roots, p)
    if inverse is None:
        return None
    coordinates = []
    for adjoint in adjoints:
        left = [
            sum(map(int.__mul__, u, column)) % p
            for column in zip(*adjoint, strict=True)
        ]
        sequence = [sum(map(int.__mul__, left, w)) % p for w in orbit[: count + 1]]
        product = poly.multiply(numerator(sequence), inverse, p)
        coordinates.append(poly.divide(product, roots, p)[1])
    sums = poly.power_sums(roots, max(count, 1), p)

    def trace(a: Sequence[int]) -> int:
        return sum(map(int.__mul__, a, sums)) % p

    def times(a: Sequence[int], b: Sequence[int]) -> poly.Poly:
        return poly.divide(poly.multiply(a, b, p), roots, p)[1]

    gram = [[0] * rank for _ in range(rank)]
    for i in range(rank):
        for j in range(i, rank):
            gram[i][j] = gram[j][i] = trace(times(coordinates[i], coordinates[j]))
    augmented = [row + [int(i == j) for j in range(rank)] for i, row in enumerate(gram)]
    solved = _echelon(augmented, p)
    if any(i not in solved for i in range(rank)):
        return None
    length: poly.Poly = []
    for i in range(rank):
        dual = [0] * count
        for j in range(rank):
            weight = solved[i][rank + j]
            if weight:
                for k, value in enumerate(coordinates[j]):
                    dual[k] = (dual[k] + weight * value) % p
        term = times(coordinates[i], poly.trim(dual))
        length = poly.subtract(length, [-value for value in term], p)
    if trace(length) != rank % p:  # pragma: no cover - an identity
        return None
    squares = trace(times(length, length))

    # f(x) = h extends to the centroid exactly when [f u, w] = [u, f w] for
    # u, w in the image of ad x; f u is ad h of a preimage of u.
    equations: Rows = []
    for _ in range(3):
        y = [rng.randrange(p) for _ in range(size)]
        z = [rng.randrange(p) for _ in range(size)]
        first = _adjoint(table, _apply(matrix, y, p), p)
        second = _adjoint(table, _apply(matrix, z, p), p)
        columns = [
            [
                (a + b) % p
                for a, b in zip(
                    _apply(first, _apply(adjoint, z, p), p),
                    _apply(second, _apply(adjoint, y, p), p),
                    strict=True,
                )
            ]
            for adjoint in adjoints
        ]
        equations += [list(row) for row in zip(*columns, strict=True)]
    components = rank - len(_echelon([row for row in equations if any(row)], p))
    return _Invariants(rank, components, squares, p)


def _killing_is_regular(algebra: LieAlgebra, p: int) -> bool:
    rows = []
    for source in algebra.killing_form():
        row = [_reduce(value, p) for value in source]
        if None in row:  # pragma: no cover - the table was reduced before
            return False
        rows.append([value for value in row if value is not None])
    return len(_echelon(rows, p)) == algebra.dimension


def _primes() -> Iterator[int]:
    for _ in range(4):
        yield from poly.PRIMES[:4]


def _measure(algebra: LieAlgebra) -> _Invariants:
    """Return the invariants of a semisimple algebra from a random element."""
    rng = random.Random(algebra.dimension)
    for p in _primes():
        table = _table(algebra, p)
        if table is None or not _killing_is_regular(algebra, p):
            continue
        x = [rng.randrange(p) for _ in table]
        found = _invariants(table, x, p, rng)
        if found is not None:
            return found
    raise EasyError(
        "split", f"no regular element of {algebra.name} was found"
    )  # pragma: no cover - needs repeated random failure


def _component_type(algebra: LieAlgebra, found: _Invariants) -> Type:
    count, p = found.components, found.p
    for kind in types_with(found.rank // count, algebra.dimension // count):
        if _reduce(count * square_sum(*kind), p) == found.squares:
            return kind
    raise EasyError(
        "type", f"{algebra.name} does not match any simple type"
    )  # pragma: no cover - the classification is complete


# --- the centroid and the ideals ---------------------------------------------


def _combination(
    coefficients: Sequence[int | Fraction], rows: Sequence[Vector]
) -> Vector:
    return tuple(
        sum(
            (
                Fraction(c) * row[k]
                for c, row in zip(coefficients, rows, strict=True)
                if c
            ),
            Fraction(0),
        )
        for k in range(len(rows[0]))
    )


def _primitive(vector: Vector) -> Vector:
    scale = lcm(*(value.denominator for value in vector))
    integers = [int(value * scale) for value in vector]
    content = gcd(*integers) or 1
    return tuple(Fraction(value // content) for value in integers)


def _null_space(rows: Sequence[Sequence[Fraction]], width: int) -> list[Vector]:
    raw = integral(rows)
    assert raw is not None
    return [_primitive(vector) for vector in kernel(eliminate(raw), width)]


def _rational_adjoint(algebra: LieAlgebra, x: Vector) -> list[list[Fraction]]:
    size = algebra.dimension
    rows = [[Fraction(0)] * size for _ in range(size)]
    for (i, j), cell in algebra._cells.items():
        if x[i]:
            for k, c in cell:
                rows[k][j] += x[i] * c
    return rows


def _centroid_element(algebra: LieAlgebra, components: int) -> list[Vector]:
    """Return the matrix of a generator of the centroid, by columns.

    ``components`` is the dimension of the centroid.  The answer commutes
    with every adjoint map; this is checked before it is returned.
    """
    size = algebra.dimension
    rng = random.Random(size)
    units = [tuple(Fraction(int(i == j)) for j in range(size)) for i in range(size)]
    for attempt in range(1, 40):
        bound = 1 + attempt // 4

        def small(length: int, bound: int = bound) -> Vector:
            return tuple(Fraction(rng.randint(-bound, bound)) for _ in range(length))

        x = small(size)
        torus = _null_space(_rational_adjoint(algebra, x), size)
        if any(any(algebra.bracket(a, b)) for a in torus for b in torus):
            continue
        equations: list[tuple[Fraction, ...]] = []
        for _ in range(3):
            y, z = small(size), small(size)
            u, w = algebra.bracket(x, y), algebra.bracket(x, z)
            columns = [
                tuple(
                    a - b
                    for a, b in zip(
                        algebra.bracket(algebra.bracket(h, y), w),
                        algebra.bracket(u, algebra.bracket(h, z)),
                        strict=True,
                    )
                )
                for h in torus
            ]
            equations += list(zip(*columns, strict=True))
        solutions = _null_space(equations, len(torus))
        if len(solutions) != components:
            continue
        h = _combination(small(components), [_combination(s, torus) for s in solutions])
        # f [x, y] = [h, y], and f [u, w] = [f u, w] reaches the torus.
        pairs = [(algebra.bracket(x, e), algebra.bracket(h, e)) for e in units]
        for _ in range(len(torus) + 3):
            y, z = small(size), small(size)
            w = algebra.bracket(x, z)
            pairs.append(
                (
                    algebra.bracket(algebra.bracket(x, y), w),
                    algebra.bracket(algebra.bracket(h, y), w),
                )
            )
        raw = integral([(*source, *image) for source, image in pairs])
        assert raw is not None
        pivots = eliminate(raw)
        if sorted(pivots) != list(range(size)):
            continue
        reduce_above(pivots)
        images = [
            tuple(
                Fraction(pivots[j].get(size + k, 0), pivots[j][j]) for k in range(size)
            )
            for j in range(size)
        ]
        if len(_minimal_polynomial(images, x)) != components + 1:
            continue
        if all(
            algebra.bracket(images[i], units[j])
            == _combination(algebra.basis_bracket(i, j), images)
            for i in range(size)
            for j in range(size)
        ):
            return images
    raise EasyError(
        "split", f"the simple ideals of {algebra.name} were not separated"
    )  # pragma: no cover - needs repeated random failure


def _minimal_polynomial(images: Sequence[Vector], x: Vector) -> list[Fraction]:
    span = _Span(len(x))
    vector = x
    while span.add(vector):
        vector = _combination(vector, images)
    relation = span.coordinates(vector)
    assert relation is not None
    return [-value for value in relation] + [Fraction(1)]


def _polynomial_images(
    coefficients: Sequence[int | Fraction], images: Sequence[Vector]
) -> list[Vector]:
    """Return a polynomial in a linear map, by the images of the basis."""
    size = len(images)
    total = [[Fraction(0)] * size for _ in range(size)]
    for value in reversed(coefficients):
        total = [list(_combination(row, images)) for row in total]
        for k in range(size):
            total[k][k] += value
    return [tuple(row) for row in total]


class Ideal:
    """An ideal that is simple over ``Q``, with its real decomposition.

    ``basis`` spans the ideal inside the whole algebra and ``algebra`` has
    the structure constants in that basis.  Over the complex numbers it is a
    sum of ``copies`` algebras of type ``kind``.  ``characters`` has one
    entry for each of its simple real summands that is a real form, namely
    the number of noncompact minus the number of compact directions, and
    ``complex_pairs`` counts the summands that are complex algebras regarded
    as real.
    """

    __slots__ = ("algebra", "basis", "characters", "complex_pairs", "copies", "kind")

    def __init__(
        self,
        algebra: LieAlgebra,
        basis: tuple[Vector, ...],
        kind: Type,
        characters: tuple[int, ...],
        complex_pairs: int,
    ) -> None:
        self.algebra, self.basis, self.kind = algebra, basis, kind
        self.characters, self.complex_pairs = characters, complex_pairs
        self.copies = len(characters) + 2 * complex_pairs

    def __repr__(self) -> str:
        family, rank = self.kind
        times = f"{self.copies} x " if self.copies > 1 else ""
        return f"Ideal({times}{family}{rank}, dimension={self.algebra.dimension})"


def _restrict(algebra: LieAlgebra, basis: Sequence[Vector], name: str) -> LieAlgebra:
    size = len(basis)
    span = _Span(algebra.dimension)
    for vector in basis:
        span.add(vector)
    brackets: dict[tuple[int, int], Vector] = {}
    for i in range(size):
        for j in range(i):
            found = span.coordinates(algebra.bracket(basis[i], basis[j]))
            assert found is not None
            brackets[i, j] = found
            brackets[j, i] = tuple(-value for value in found)
    return LieAlgebra(brackets, size, name=name)


def _signature(form: Sequence[Sequence[Fraction]]) -> int:
    positive, negative, _ = inertia(form)
    return positive - negative


def _characters(
    algebra: LieAlgebra, images: Sequence[Vector], minimal: Sequence[int]
) -> tuple[int, ...]:
    """Return the Killing character at each real root of the minimal polynomial."""
    form = algebra.killing_form()
    whole = _signature(form)
    found = []
    for low, high in poly.real_root_intervals(minimal):
        quadratic = _polynomial_images([low * high, -low - high, 1], images)
        difference = whole - _signature([_combination(row, form) for row in quadratic])
        found.append(difference // 2)
    return tuple(found)


def simple_ideals(algebra: LieAlgebra) -> tuple[Ideal, ...]:
    """Return the ideals of a semisimple algebra that are simple over ``Q``."""
    size = algebra.dimension
    if size == 0:
        return ()
    if not algebra.is_semisimple():
        raise EasyError(
            "semisimple", f"{algebra.name} is not semisimple; see radical()"
        )
    measured = _measure(algebra)
    units = tuple(
        tuple(Fraction(int(i == j)) for j in range(size)) for i in range(size)
    )
    if measured.components == 1:
        kind = _component_type(algebra, measured)
        character = _signature(algebra.killing_form())
        return (Ideal(algebra, units, kind, (character,), 0),)
    images = _centroid_element(algebra, measured.components)
    start = tuple(Fraction(k + 1) for k in range(size))
    minimal = _minimal_polynomial(images, start)
    if len(minimal) != measured.components + 1:  # pragma: no cover - unlucky start
        minimal = _whole_minimal_polynomial(images)
    factors = poly.factor_rational(minimal)
    found = []
    for index, factor in enumerate(factors, 1):
        if len(factors) == 1:
            part, basis, inner = algebra, units, images
        else:
            columns = _polynomial_images(factor, images)
            basis = tuple(_null_space(list(zip(*columns, strict=True)), size))
            part = _restrict(algebra, basis, f"{algebra.name}[{index}]")
            span = _Span(size)
            for vector in basis:
                span.add(vector)
            inner = []
            for vector in basis:
                image = span.coordinates(_combination(vector, images))
                assert image is not None
                inner.append(image)
        degree = len(factor) - 1
        own = _measure(part)
        if own.components != degree:  # pragma: no cover - contradicts the proof
            raise EasyError("split", f"{algebra.name} was not separated into ideals")
        characters = (
            (_signature(part.killing_form()),)
            if degree == 1
            else _characters(part, inner, factor)
        )
        found.append(
            Ideal(
                part,
                basis,
                _component_type(part, own),
                characters,
                (degree - len(characters)) // 2,
            )
        )
    return tuple(
        sorted(found, key=lambda ideal: (-ideal.kind[1], ideal.kind[0], ideal.copies))
    )


def _whole_minimal_polynomial(images: Sequence[Vector]) -> list[Fraction]:
    """Return the minimal polynomial from every basis vector in turn."""
    size = len(images)
    best: list[Fraction] = []
    for k in range(size):
        found = _minimal_polynomial(
            images, tuple(Fraction((k + 2) ** j) for j in range(size))
        )
        if len(found) > len(best):
            best = found
    return best


class GaussTest:
    """A quick test whether ``ad x`` can be diagonalizable over ``Q(i)``.

    The test works modulo a prime ``p`` with ``p = 1`` modulo 4, so that a
    polynomial that splits over ``Q(i)`` splits there too.  It serves only to
    pass over elements that cannot belong to a split Cartan subalgebra; the
    elements it lets through are examined exactly.
    """

    # The largest prime below 2**61 that is 1 modulo 4.
    prime = 2305843009213693921

    def __init__(self, algebra: LieAlgebra) -> None:
        self._table = _table(algebra, self.prime)
        size, p = algebra.dimension, self.prime
        rng = random.Random(size)
        self._left = [rng.randrange(p) for _ in range(size)]
        self._right = [rng.randrange(p) for _ in range(size)]

    def __call__(self, x: Vector) -> bool:
        p, table = self.prime, self._table
        values = [_reduce(value, p) for value in x]
        if table is None or None in values:  # pragma: no cover - 61-bit denominators
            return True
        matrix = _adjoint(table, [value or 0 for value in values], p)
        vector = self._right
        sequence = []
        for _ in range(2 * len(table) + 2):
            sequence.append(sum(map(int.__mul__, self._left, vector)) % p)
            vector = _apply(matrix, vector, p)
        minimal = poly.recurrence(sequence, p)
        return len(minimal) < 3 or poly.power([0, 1], p, minimal, p) == [0, 1]
