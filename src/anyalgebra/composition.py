"""Composition algebras, involutions, and their tensor products.

This module builds the classical algebras with involution exactly, by the
Cayley--Dickson doubling, and checks the properties that make them what they
are instead of assuming them::

    import anyalgebra.composition as ca

    O = ca.octonions()
    print(ca.is_composition(O), ca.is_alternative(O))  # True True
    S = ca.sedenions()
    print(ca.is_composition(S), ca.is_alternative(S))  # False False

An involution is recorded as one sign per basis element.  That covers the
standard conjugation of every Cayley--Dickson algebra and the factor-wise
conjugations of their tensor products.  The returned objects are the handles
of :mod:`anyalgebra.easy`, so elements multiply with ``*`` and print in every
form.

Doubling convention, for an algebra ``A`` with conjugation ``a -> a*`` and a
rational parameter ``gamma``::

    (a, b) (c, d) = (a c + gamma d* b,  d a + b c*)
    (a, b)*       = (a*, -b)

``gamma = -1`` gives the division chain R, C, H, O; ``gamma = +1`` gives a
split form.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import cast

from anyalgebra import _constraints
from anyalgebra._bilinear import IntCells
from anyalgebra._denominators import clear, restore
from anyalgebra._dickson import standard
from anyalgebra._elimination import eliminate, integral
from anyalgebra.easy import Algebra, EasyError, Element, algebra

Table = dict[tuple[str, str], dict[str, Fraction]]


def _table(source: Algebra) -> dict[tuple[int, int], tuple[Fraction, ...]]:
    return {
        (i, j): cell
        for i, row in enumerate(source.constants())
        for j, cell in enumerate(row)
    }


def _build(
    name: str,
    labels: Sequence[str],
    products: Mapping[tuple[int, int], Mapping[int, Fraction]],
    signs: Sequence[int],
) -> Algebra:
    table: dict[tuple[str, str], dict[str, Fraction]] = {}
    for (i, j), cell in products.items():
        table[(labels[i], labels[j])] = {labels[k]: v for k, v in cell.items()}
    unit = "1" if "1" in labels else None
    plain = algebra(tuple(labels), table, name=name, unit=unit)
    return Algebra(plain.structure, name=name, unit=unit, conjugation_signs=signs)


def reals() -> Algebra:
    """Return the one-dimensional algebra of rational scalars."""
    return _build("R", ("1",), {(0, 0): {0: Fraction(1)}}, (1,))


def cayley_dickson(
    source: Algebra, *, gamma: int | Fraction = -1, name: str
) -> Algebra:
    """Double an algebra with involution by the Cayley--Dickson process.

    The new basis is the old one followed by the old one times a new unit
    ``l`` with ``l*l = gamma``.  Labels are ``1, e1, e2, ...`` in that order.
    """
    signs = source.conjugation_signs
    if signs is None or source.unit_index != 0:
        raise EasyError(
            "involution",
            "doubling needs a declared conjugation and the unit as first basis element",
        )
    if gamma == 0:
        raise EasyError("involution", "the doubling parameter must not be zero")
    scale = Fraction(gamma)
    n = source.rank
    products: dict[tuple[int, int], dict[int, Fraction]] = {}
    # Each nonempty source cell contributes once to each quadrant. The
    # second and fourth quadrants reverse the order of the basis pair.
    for (i, j), cell in source._product_table.cells.items():
        products[i, j] = dict(cell)
        products[j, n + i] = {n + k: v for k, v in cell}
        products[n + i, j] = {n + k: signs[j] * v for k, v in cell}
        products[n + j, n + i] = {k: scale * signs[i] * v for k, v in cell}
    labels = ("1", *(f"e{index}" for index in range(1, 2 * n)))
    doubled_signs = (*signs, *(-1 for _ in range(n)))
    return _build(name, labels, products, doubled_signs)


def complexes() -> Algebra:
    """Return the complex numbers over the rationals, basis ``1, e1``."""
    return cayley_dickson(reals(), name="C")


def split_complexes() -> Algebra:
    """Return the split complex numbers, where ``e1*e1 = 1``."""
    return cayley_dickson(reals(), gamma=1, name="Cs")


def quaternions() -> Algebra:
    """Return the quaternions by doubling the complex numbers."""
    return cayley_dickson(complexes(), name="H")


def split_quaternions() -> Algebra:
    """Return the split quaternions by a split doubling of the complex numbers."""
    return cayley_dickson(complexes(), gamma=1, name="Hs")


def octonions() -> Algebra:
    """Return the octonions by doubling the quaternions."""
    return cayley_dickson(quaternions(), name="O")


def split_octonions() -> Algebra:
    """Return the split octonions by a split doubling of the quaternions."""
    return cayley_dickson(quaternions(), gamma=1, name="Os")


def sedenions() -> Algebra:
    """Return the sedenions, the first doubling that is not a composition algebra."""
    return cayley_dickson(octonions(), name="S")


def _basis_sign(i: int, j: int) -> int:
    """Sign of e_i e_j in the standard doubling, output index i XOR j."""
    sign = 1
    while i or j:
        half = 1 << ((i | j).bit_length() - 1)
        if j < half:
            i -= half
            if j:
                sign = -sign
        elif i < half:
            i, j = j - half, i
        else:
            if j == half:
                sign = -sign
            i, j = j - half, i - half
    return sign


def cayley_dickson_product(
    left: Sequence[int | Fraction], right: Sequence[int | Fraction]
) -> tuple[Fraction, ...]:
    """Multiply standard tower coordinates without building an algebra table.

    Use equal positive power-of-two lengths in the basis of repeated
    gamma=-1 doubling. Dense products from dimension 16 reuse transformed
    diagonal products across the tower. Sparse products visit active pairs directly.
    """
    n = len(left)
    if n != len(right) or n == 0 or n & (n - 1):
        raise EasyError("coordinates", "lengths must be the same positive power of two")
    integers = True
    for operand in (left, right):
        for t in operand:
            if type(t) is not int:
                if type(t) is not Fraction:
                    raise EasyError(
                        "coordinates", "coordinates must be integers or Fractions"
                    )
                integers = False
    if integers and type(left) in (tuple, list) and type(right) in (tuple, list):
        pairs = (n - left.count(0)) * (n - right.count(0))
    else:
        pairs = sum(map(bool, left)) * sum(map(bool, right))
    if not pairs:
        return (Fraction(),) * n
    rule = standard(n)
    if pairs >= rule.products:
        if integers:
            a_int, b_int = (
                cast(tuple[int, ...], tuple(left)),
                cast(tuple[int, ...], tuple(right)),
            )
            scaled_product = rule.apply(a_int, b_int)
            if n >= 16:
                # The tower has integral structure constants. The common
                # transform divisor n/4 cancels exactly, even for negative
                # outputs. Check the low bits before the arithmetic shift.
                mask = rule.divisor - 1
                shift = mask.bit_length()
                result = []
                for coefficient in scaled_product:
                    if coefficient & mask:
                        raise ArithmeticError("nonintegral Cayley-Dickson coordinate")
                    result.append(Fraction(coefficient >> shift))
                return tuple(result)
            return restore(scaled_product, rule.divisor)
        pair = clear(left, right)
        if pair is not None:
            x, y, d = pair
            return restore(rule.apply(x, y), d * rule.divisor)
    # Iterate the support directly. Converting every zero coordinate into
    # a new Fraction is disproportionately expensive for long sparse vectors.
    support = [(j, b) for j, b in enumerate(right) if b]
    if 8 * pairs <= n:
        # At most one output per active pair. Normalize only those slots
        # instead of scanning and rebuilding a mostly empty result.
        totals: dict[int, int | Fraction] = {}
        for i, a in enumerate(left):
            if a:
                for j, b in support:
                    k = i ^ j
                    totals[k] = totals.get(k, 0) + _basis_sign(i, j) * a * b
        values = [Fraction()] * n
        for k, value in totals.items():
            if value:
                values[k] = Fraction(value)
        return tuple(values)
    out: list[int | Fraction] = [0] * n
    for i, a in enumerate(left):
        if a:
            for j, b in support:
                out[i ^ j] += _basis_sign(i, j) * a * b
    zero = Fraction()
    return tuple(Fraction(value) if value else zero for value in out)


def tensor(left: Algebra, right: Algebra, *, name: str | None = None) -> Algebra:
    """Return the tensor product of two algebras with factor-wise product.

    The basis is ordered with the right factor running fastest.  A basis
    element is labeled ``a.b``, with the unit factors left out, so the unit is
    ``1``.  Where the two factors share a label, the right factor's ``e1, e2,
    ...`` become ``f1, f2, ...``, or ``g1, g2, ...`` in a third factor.  The
    declared conjugation conjugates both factors;
    :func:`factor_conjugation` gives the one-sided ones.
    """
    if left.unit_index is None or right.unit_index is None:
        raise EasyError("unit", "both factors need a declared unit")

    shared = (set(left.labels) & set(right.labels)) - {"1"}

    # The first letter that no part of a left label starts with: f, then g, ...
    taken = {part[0] for text in left.labels for part in text.split(".")}
    letter = next(c for c in "fghkmnpqrstuvw" if c not in taken)

    def second_name(b: str) -> str:
        if not shared:
            return b
        return letter + b[1:] if b.startswith("e") and b[1:].isdigit() else b + "_2"

    def label(a: str, b: str) -> str:
        if a == "1":
            return b if b == "1" else second_name(b)
        return a if b == "1" else f"{a}.{second_name(b)}"

    pairs = list(product(range(left.rank), range(right.rank)))
    labels = [label(left.labels[i], right.labels[j]) for i, j in pairs]
    if len(set(labels)) != len(labels):
        raise EasyError(
            "table", "the factor labels do not give distinct product labels"
        )
    width = right.rank
    products = {
        (i * width + j, k * width + m): {
            a * width + b: x * y for a, x in first for b, y in second
        }
        for (i, k), first in left._product_table.cells.items()
        for (j, m), second in right._product_table.cells.items()
    }
    both = _factor_signs(left, right, first=True, second=True)
    return _build(name or f"{left.name}x{right.name}", labels, products, both)


def _factor_signs(
    left: Algebra, right: Algebra, *, first: bool, second: bool
) -> tuple[int, ...]:
    one = tuple(1 for _ in range(max(left.rank, right.rank)))
    a = left.conjugation_signs if first else one[: left.rank]
    b = right.conjugation_signs if second else one[: right.rank]
    if a is None or b is None:
        raise EasyError("involution", "a factor declares no conjugation")
    return tuple(x * y for x, y in product(a, b))


def factor_conjugation(
    left: Algebra, right: Algebra, *, first: bool = False, second: bool = False
) -> tuple[int, ...]:
    """Return the signs that conjugate the chosen factors of ``tensor(left, right)``."""
    return _factor_signs(left, right, first=first, second=second)


def factors_conjugation(
    factors: Sequence[Algebra], conjugated: Iterable[int]
) -> tuple[int, ...]:
    """Return the signs that conjugate chosen factors of an iterated tensor product.

    ``factors`` lists the algebras in the order they were tensored, as in
    ``tensor(tensor(A, B), C)``, and ``conjugated`` the positions, from zero,
    of the factors to conjugate.  Use the result with :func:`conjugate` or
    with ``Mat.conj`` and ``Mat.dagger``.
    """
    chosen = set(conjugated)
    if not factors or not chosen <= set(range(len(factors))):
        raise EasyError("involution", "the positions must name existing factors")
    per_factor = []
    for position, factor in enumerate(factors):
        signs = factor.conjugation_signs
        if position not in chosen:
            per_factor.append((1,) * factor.rank)
        elif signs is None:
            raise EasyError("involution", f"{factor.name} declares no conjugation")
        else:
            per_factor.append(signs)
    result = []
    for combination in product(*per_factor):
        sign = 1
        for value in combination:
            sign *= value
        result.append(sign)
    return tuple(result)


def conjugate(x: Element, signs: Sequence[int]) -> Element:
    """Apply a sign involution to an element."""
    if len(signs) != x.algebra.rank or any(sign not in (1, -1) for sign in signs):
        raise EasyError("involution", "one sign, +1 or -1, per basis element")
    return x.algebra(
        *(sign * value for sign, value in zip(signs, x.vector, strict=True))
    )


def _signs(source: Algebra, signs: Sequence[int] | None) -> tuple[int, ...]:
    chosen = source.conjugation_signs if signs is None else tuple(signs)
    if chosen is None:
        raise EasyError("involution", f"{source.name} declares no conjugation")
    return chosen


def _exact_cells(source: Algebra) -> tuple[int, IntCells] | None:
    if type(source) is not Algebra or source.structure.operation._native_type is None:
        return None
    table = source._product_table
    return table.integral if table.denominator is not None else None


def is_involution(source: Algebra, signs: Sequence[int] | None = None) -> bool:
    """Decide exactly whether the signs give an anti-automorphism of order two.

    The condition ``(x y)* = y* x*`` is bilinear, so the basis grid decides it.
    """
    chosen = _signs(source, signs)
    if len(chosen) == source.rank and all(
        type(v) is int and v in (1, -1) for v in chosen
    ):
        table = _exact_cells(source)
        if table is not None:
            _, cells = table
            return all(
                tuple((k, chosen[k] * c) for k, c in terms)
                == tuple(
                    (k, chosen[i] * chosen[j] * c) for k, c in cells.get((j, i), ())
                )
                for (i, j), terms in cells.items()
            )
    return all(
        conjugate(a * b, chosen) == conjugate(b, chosen) * conjugate(a, chosen)
        for a, b in product(source.basis, repeat=2)
    )


def is_automorphism(source: Algebra, images: Sequence[Element]) -> bool:
    """Decide exactly whether basis images define an algebra automorphism.

    ``images[i]`` is the image of the i-th basis element.  The map must be
    invertible and satisfy ``f(x y) = f(x) f(y)``, which the basis grid decides.
    """
    if len(images) != source.rank or any(x.algebra is not source for x in images):
        raise EasyError(
            "coordinates", "one image in the same algebra per basis element"
        )

    def apply(x: Element) -> Element:
        total = source.zero
        for value, image in zip(x.vector, images, strict=True):
            if value != 0:
                total = total + image * value
        return total

    multiplicative = all(
        apply(a * b) == images[i] * images[j]
        for (i, a), (j, b) in product(enumerate(source.basis), repeat=2)
    )
    return multiplicative and _rank([list(x.vector) for x in images]) == source.rank


def _rank(rows: list[list[Fraction]]) -> int:
    raw = integral(rows)
    if raw is not None:
        return len(eliminate(raw))
    rank = 0
    for column in range(len(rows[0]) if rows else 0):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][column] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][column] != 0:
                factor = rows[r][column] / rows[rank][column]
                rows[r] = [
                    x - factor * y for x, y in zip(rows[r], rows[rank], strict=True)
                ]
        rank += 1
    return rank


def inner(x: Element, y: Element) -> Fraction:
    """Return the symmetric form ``(x y* + y x*) / 2`` as a rational number."""
    source = x.algebra
    value = (x * y.conj() + y * x.conj()) / 2
    unit = source.unit_index
    scalar = value.vector[unit] if unit is not None else Fraction(0)
    if unit is None or value != source.scalar(scalar):
        raise EasyError("norm", "x y* + y x* is not a multiple of the unit")
    return scalar


def is_composition(source: Algebra) -> bool:
    """Decide exactly whether the norm is multiplicative, ``N(xy) = N(x) N(y)``.

    The quartic identity is equivalent to its polarization
    ``<ac, bd> + <ad, bc> = 2 <a, b> <c, d>`` on all basis quadruples.
    """
    signs, one = source.conjugation_signs, source.unit_index
    if signs is not None and one is not None and all(type(v) is int for v in signs):
        table = _exact_cells(source)
        if table is not None:
            answer = _constraints.composition(*table, signs, one)
            if answer is not None:
                return answer
    try:
        form = {
            (i, j): inner(a, b)
            for (i, a), (j, b) in product(enumerate(source.basis), repeat=2)
        }
    except EasyError:
        return False
    products = _table(source)

    def pair(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
        return sum(
            (
                x * y * form[(i, j)]
                for i, x in enumerate(u)
                if x
                for j, y in enumerate(v)
                if y
            ),
            Fraction(0),
        )

    indices = range(source.rank)
    return all(
        pair(products[(a, c)], products[(b, d)])
        + pair(products[(a, d)], products[(b, c)])
        == 2 * form[(a, b)] * form[(c, d)]
        for a, b, c, d in product(indices, repeat=4)
    )


def is_alternative(source: Algebra) -> bool:
    """Decide exactly whether ``(xx)y = x(xy)`` and ``(yx)x = y(xx)`` always hold.

    Both laws are quadratic in ``x``; their linearizations on the basis grid
    are equivalent to them over the rationals.
    """
    table = _exact_cells(source)
    if table is not None:
        probe = int(source.unit_index == 0 and source.rank > 1)
        return _constraints.alternative(source.rank, table[1], probe)
    basis = source.basis
    return all(
        (a * b) * c + (b * a) * c == a * (b * c) + b * (a * c)
        and (c * a) * b + (c * b) * a == c * (a * b) + c * (b * a)
        for a, b, c in product(basis, repeat=3)
    )


def is_associative(source: Algebra) -> bool:
    """Decide exactly whether the product is associative."""
    table = _exact_cells(source)
    if table is not None:
        cells = table[1]
        return all(
            not _constraints.associator_at(cells, i, j, k)
            for i, j, k in product(range(source.rank), repeat=3)
        )
    return all(
        (a * b) * c == a * (b * c) for a, b, c in product(source.basis, repeat=3)
    )


def is_commutative(source: Algebra) -> bool:
    """Decide exactly whether the product is commutative."""
    table = _exact_cells(source)
    if table is not None:
        cells = table[1]
        return all(cells.get((j, i)) == terms for (i, j), terms in cells.items())
    return all(a * b == b * a for a, b in product(source.basis, repeat=2))


def left_divide(a: Element, b: Element) -> Element:
    """Return ``a^{-1} b``, which solves ``a x = b`` in an alternative algebra."""
    return a.inv() * b


def right_divide(b: Element, a: Element) -> Element:
    """Return ``b a^{-1}``, which solves ``x a = b`` in an alternative algebra."""
    return b * a.inv()
