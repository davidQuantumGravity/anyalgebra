"""Lie algebras in any basis: recognition, Levi decomposition, comparison."""

from __future__ import annotations

import random
from collections.abc import Callable
from fractions import Fraction

import pytest

import anyalgebra._lie_type as lt
import anyalgebra._polynomials as poly
import anyalgebra.composition as ca
import anyalgebra.lie as al
import anyalgebra.lie_structure as ls
import anyalgebra.matrix_lie as ml
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra

Number = int | Fraction


def scrambled(g: LieAlgebra, seed: int, steps: int = 3) -> LieAlgebra:
    """Return the same algebra in a random basis."""
    rng = random.Random(seed)
    size = g.dimension
    basis = [[Fraction(int(i == j)) for j in range(size)] for i in range(size)]
    for _ in range(steps * size):
        i, j = rng.sample(range(size), 2)
        c = rng.choice((-2, -1, 1, 2))
        basis[i] = [a + c * b for a, b in zip(basis[i], basis[j], strict=True)]
    return lt._restrict(g, [tuple(row) for row in basis], "scrambled")


def direct_sum(*parts: LieAlgebra) -> LieAlgebra:
    size = sum(part.dimension for part in parts)
    brackets = {}
    start = 0
    for part in parts:
        n = part.dimension
        for i in range(n):
            for j in range(n):
                value = [Fraction(0)] * size
                value[start : start + n] = part.basis_bracket(i, j)
                brackets[start + i, start + j] = tuple(value)
        start += n
    return LieAlgebra(brackets, size, name="sum")


def quaternion_algebra(modulus: list[int], a: list[int], b: list[int]) -> LieAlgebra:
    """Imaginary quaternions, ``i^2 = a`` and ``j^2 = b``, over ``Q[t]/modulus``."""
    degree = len(modulus) - 1

    def times(x: list[Number], y: list[Number]) -> list[Number]:
        total: list[Number] = [0] * (2 * degree - 1)
        for i, u in enumerate(x):
            for j, v in enumerate(y):
                total[i + j] += u * v
        for k in range(2 * degree - 2, degree - 1, -1):
            for j in range(degree):
                total[k - degree + j] -= total[k] * modulus[j]
        return total[:degree]

    def unit(s: int) -> list[Number]:
        return [int(k == s) for k in range(degree)]

    rules: list[tuple[int, int, int, list[Number]]] = [
        (0, 1, 2, [2 * v for v in unit(0)]),
        (1, 2, 0, [-2 * v for v in b]),
        (2, 0, 1, [-2 * v for v in a]),
    ]
    brackets = {}
    for p, q, r, c in rules:
        for s in range(degree):
            for t in range(degree):
                value: list[Number] = [0] * (3 * degree)
                value[r * degree : (r + 1) * degree] = times(times(unit(s), unit(t)), c)
                first, second = p * degree + s, q * degree + t
                brackets[first, second] = tuple(value)
                brackets[second, first] = tuple(-v for v in value)
    found = LieAlgebra(brackets, 3 * degree, name="quaternions")
    assert found.jacobi_holds()
    return found


ALGEBRAS: list[Callable[[], LieAlgebra]] = [
    lambda: al.sl(2),
    lambda: al.so(3),
    lambda: al.so(4),
    lambda: al.so(3, 1),
    lambda: al.so(2, 2),
    lambda: al.sl(3),
    lambda: al.su(2, 1),
    lambda: al.so(5),
    lambda: al.su(2, 2),
    lambda: al.so(4, 3),
    lambda: al.sp(3),
]


@pytest.mark.parametrize("build", ALGEBRAS)
def test_the_answer_does_not_depend_on_the_basis(
    build: Callable[[], LieAlgebra],
) -> None:
    g = build()
    expected = ls.identify(g)
    for seed in range(4):
        assert ls.identify(scrambled(g, seed)) == expected


@pytest.mark.parametrize(
    ("modulus", "a", "b", "expected"),
    [
        ([0, 1], [-3], [-5], "A1, real form su(2)"),
        ([0, 1], [-3], [5], "A1, real form sl(2,R)"),
        ([1, 0, 1], [1, 0], [1, 0], "A1+A1, real form sl(2,C)"),
        ([-2, 0, 1], [-1, 0], [-1, 0], "A1+A1, real form su(2) + su(2)"),
        # sqrt(2) is positive at one real place and negative at the other.
        ([-2, 0, 1], [-1, 0], [0, 1], "A1+A1, real form sl(2,R) + su(2)"),
        ([-2, 0, 0, 1], [-1, 0, 0], [-1, 0, 0], "A1+A1+A1, real form sl(2,C) + su(2)"),
        (
            [1, -3, 0, 1],
            [-1, 0, 0],
            [0, 1, 0],
            "A1+A1+A1, real form sl(2,R) + sl(2,R) + su(2)",
        ),
    ],
)
def test_algebras_that_are_simple_over_q_but_not_over_r(
    modulus: list[int], a: list[int], b: list[int], expected: str
) -> None:
    g = quaternion_algebra(modulus, a, b)
    assert ls.identify(g) == expected
    assert ls.identify(scrambled(g, 5)) == expected
    (ideal,) = ls.simple_ideals(g)
    assert ideal.copies == len(modulus) - 1 and ideal.kind == ("A", 1)


def test_a_sum_is_separated_into_its_ideals() -> None:
    mixed = quaternion_algebra([-2, 0, 1], [-1, 0], [0, 1])
    g = scrambled(direct_sum(al.sl(3), mixed, al.so(3), al.sp(2)), 2, 1)
    assert ls.cartan_type(g) == "A2+B2+A1+A1+A1"
    assert ls.identify(g).endswith("sl(3,R) + so(3,2) + sl(2,R) + su(2) + su(2)")
    ideals = ls.simple_ideals(g)
    assert [ideal.algebra.dimension for ideal in ideals] == [8, 10, 3, 6]
    assert repr(ideals[3]) == "Ideal(2 x A1, dimension=6)"
    for first in ideals:
        for second in ideals:
            clash = any(any(g.bracket(x, y)) for x in first.basis for y in second.basis)
            assert clash is (first is second)


def test_so_n_and_sp_2n_of_equal_dimension_are_told_apart() -> None:
    assert lt.types_with(6, 78) == [("B", 6), ("C", 6), ("E", 6)]
    for size in range(3, 9):
        sums = [lt.square_sum(family, size) for family in "BC"]
        assert sums[0] != sums[1]
    assert len({lt.square_sum(*kind) for kind in lt.types_with(6, 78)}) == 3
    assert ls.identify(al.so(4, 3)) == "B3, real form so(4,3)"
    assert ls.identify(al.sp(3)) == "C3, real form sp(6,R)"


@pytest.mark.slow
def test_octonionic_exceptional_algebras_in_a_mixed_basis() -> None:
    octonions = ca.octonions()
    f4 = ml.su(3, octonions)
    size = f4.dimension
    units = [[Fraction(int(i == j)) for j in range(size)] for i in range(size)]
    mixed = [
        tuple(a + b for a, b in zip(units[k], units[(k + 1) % size], strict=True))
        if k + 1 < size
        else tuple(units[k])
        for k in range(size)
    ]
    assert ls.identify(lt._restrict(f4, mixed, "mixed")) == "F4, real form f4"
    assert ls.cartan_type(ml.sl(3, octonions)) == "E6"


def test_recognition_errors_and_the_empty_algebra() -> None:
    affine = LieAlgebra({(0, 1): [0, 1], (1, 0): [0, -1]}, 2, name="aff")
    with pytest.raises(EasyError, match="not semisimple") as caught:
        ls.simple_ideals(affine)
    assert caught.value.code == "semisimple"
    assert ls.simple_ideals(LieAlgebra({}, 0)) == ()
    assert ls.cartan_type(LieAlgebra({}, 0)) == "0"


# --- polynomials -------------------------------------------------------------


def test_rational_factors_and_roots() -> None:
    assert poly.factor_rational([4, 0, 0, 0, 1]) == [[2, -2, 1], [2, 2, 1]]
    # x^4 - 10x^2 + 1 factors modulo every prime but not over Q.
    assert poly.factor_rational([1, 0, -10, 0, 1]) == [[1, 0, -10, 0, 1]]
    assert poly.factor_rational([Fraction(-1, 6), Fraction(1, 6), 1]) == [
        [-1, 3],
        [1, 2],
    ]
    assert poly.factor_rational([3, 7]) == [[3, 7]] and poly.factor_rational([5]) == []
    assert poly.rational_roots([0, 0, -2, 0, 1]) == [0]
    huge = 10**20 + 39
    assert poly.rational_roots([-huge, huge - 1, 1]) == [-huge, 1]
    assert poly.rational_roots([Fraction(-3, 7), 1]) == [Fraction(3, 7)]
    assert poly.rational_roots([4]) == [] and poly.rational_roots([1, 0, 1]) == []


def test_factoring_random_products() -> None:
    rng = random.Random(3)
    for _ in range(25):
        product = [1]
        for _ in range(3):
            factor = [rng.randint(-9, 9) for _ in range(rng.randint(1, 3))]
            factor.append(rng.randint(1, 4))
            product = [
                sum(
                    product[i] * factor[k - i]
                    for i in range(len(product))
                    if 0 <= k - i < len(factor)
                )
                for k in range(len(product) + len(factor) - 1)
            ]
        simple = poly.squarefree_part(product)
        rebuilt = [1]
        for factor in poly.factor_rational(simple):
            assert len(poly.factor_rational(factor)) == 1
            rebuilt = poly.multiply(rebuilt, factor, 2**521 - 1)
        half = 2**520
        signed = [v - 2 * half + 1 if v > half else v for v in rebuilt]
        assert signed == simple


def test_real_roots_are_isolated() -> None:
    # (x^2 - 2)(x^2 + 1)(x - 1)
    found = list(poly.real_root_intervals([2, -2, 1, -1, -1, 1]))
    assert len(found) == 3
    for (low, high), root in zip(found, (-1.41421356, 1.0, 1.41421356), strict=True):
        assert low < root < high
    assert list(poly.real_root_intervals([1, 0, 1])) == []
    assert list(poly.real_root_intervals([5])) == []


def test_arithmetic_modulo_a_prime() -> None:
    p = 101
    assert poly.divide([1, 2], [1, 0, 1], p) == ([], [1, 2])
    assert poly.multiply([], [1], p) == [] and poly.monic([], p) == []
    assert poly.invert([1, 1], [100, 0, 1], p) is None  # x + 1 divides x^2 - 1
    # Fibonacci numbers satisfy x^2 = x + 1.
    fibonacci = [0, 1, 1, 2, 3, 5, 8, 13]
    assert poly.recurrence(fibonacci, p) == [100, 100, 1]
    assert poly.power_sums([100, 100, 1], 6, p) == [2, 1, 3, 4, 7, 11]


# --- Levi decomposition and comparison ---------------------------------------


def inhomogeneous(g: LieAlgebra, name: str) -> LieAlgebra:
    """Add translations on which the matrices of ``g`` act."""
    matrices = g.matrices
    assert matrices is not None
    d, n = g.dimension, len(matrices[0])
    zero = Fraction(0)
    brackets = {}
    for i in range(d):
        for j in range(d):
            brackets[i, j] = (*g.basis_bracket(i, j), *[zero] * n)
        for v in range(n):
            image = [row[v] for row in matrices[i]]
            brackets[i, d + v] = (*[zero] * d, *image)
            brackets[d + v, i] = (*[zero] * d, *[-x for x in image])
    found = LieAlgebra(brackets, d + n, name=name)
    assert found.jacobi_holds()
    return found


def heisenberg() -> LieAlgebra:
    return LieAlgebra({(0, 1): [0, 0, 1], (1, 0): [0, 0, -1]}, 3, name="heis")


def test_the_poincare_algebra_splits_into_lorentz_and_translations() -> None:
    poincare = inhomogeneous(al.so(3, 1), "poincare")
    for g in (poincare, scrambled(poincare, 1), scrambled(poincare, 7)):
        found = ls.structure(g)
        assert found.levi_name == "A1+A1, real form sl(2,C)"
        assert len(found.levi) == 6 and len(found.radical) == 4
        assert len(found.nilradical) == 4
        # The complement is a subalgebra, not only a complement.
        assert len(ls.subalgebra(g, found.levi)[1]) == 6
        assert not found.is_reductive and not found.is_solvable
    assert ls.structure(poincare).show() == (
        "poincare: dimension 10, neither semisimple nor solvable\n"
        "  semisimple part: A1+A1, real form sl(2,C), dimension 6\n"
        "  radical: dimension 4\n"
        "  nilradical: dimension 4"
    )
    # The dilation is the one derivation that is not inner.
    assert ls.derivation_dimension(poincare) == 11


def test_a_radical_that_is_not_abelian_needs_several_steps() -> None:
    # sp(2,R) acts on the Heisenberg algebra: the Jacobi algebra, dimension 6.
    # [h,e]=2e, [h,f]=-2f, [e,f]=h, [e,q]=p, [f,p]=q, [h,p]=p, [h,q]=-q, [p,q]=z.
    rules = {
        (2, 0): (0, 2),
        (2, 1): (1, -2),
        (0, 1): (2, 1),
        (0, 4): (3, 1),
        (1, 3): (4, 1),
        (2, 3): (3, 1),
        (2, 4): (4, -1),
        (3, 4): (5, 1),
    }
    brackets = {}
    for (i, j), (k, c) in rules.items():
        brackets[i, j] = [c * int(m == k) for m in range(6)]
        brackets[j, i] = [-c * int(m == k) for m in range(6)]
    jacobi = LieAlgebra(brackets, 6, name="jacobi")
    assert jacobi.jacobi_holds()
    for g in (jacobi, scrambled(jacobi, 3), scrambled(jacobi, 4)):
        found = ls.structure(g)
        assert found.levi_name == "A1, real form sl(2,R)"
        assert len(found.radical) == len(found.nilradical) == 3
        assert len(ls.subalgebra(g, found.levi)[1]) == 3
        assert ls.lower_central_series(g) == ls.derived_series(g) == (6,)


def test_kinds_of_algebras() -> None:
    gl3 = ls.structure(al.gl(3))
    assert gl3.is_reductive and gl3.levi_name == "A2, real form sl(3,R)"
    assert "reductive" in gl3.show() and repr(gl3).startswith("Structure(gl(3)")
    simple = ls.structure(al.so(5))
    assert simple.is_semisimple and "semisimple" in simple.show()
    nilpotent = ls.structure(heisenberg())
    assert nilpotent.is_nilpotent and nilpotent.is_solvable
    assert nilpotent.semisimple is None and "nilpotent" in nilpotent.show()
    assert ls.derived_series(heisenberg()) == (3, 1, 0)
    assert ls.lower_central_series(heisenberg()) == (3, 1, 0)
    # Rotations and translations of the plane: solvable, not nilpotent, and
    # the eigenvalues of the rotation are imaginary.
    plane = LieAlgebra(
        {
            (0, 1): [0, 0, 1],
            (1, 0): [0, 0, -1],
            (0, 2): [0, -1, 0],
            (2, 0): [0, 1, 0],
        },
        3,
        name="e(2)",
    )
    found = ls.structure(plane)
    assert found.is_solvable and not found.is_nilpotent
    assert len(found.nilradical) == 2 and "solvable" in found.show()
    assert "abelian" in ls.structure(LieAlgebra({}, 2, name="flat")).show()


def test_isomorphism_is_decided_for_reductive_algebras() -> None:
    assert ls.is_isomorphic(al.sp(2), al.so(3, 2)) is True
    assert ls.is_isomorphic(al.sl(4), al.so(3, 3)) is True
    assert ls.is_isomorphic(al.so(3), al.sl(2)) is False
    assert ls.is_isomorphic(al.so(4), al.so(3, 1)) is False
    assert ls.is_isomorphic(al.so(4), al.so(5)) is False
    assert ls.is_isomorphic(al.gl(3), scrambled(al.gl(3), 1)) is True
    gl2 = al.gl(2)
    u2 = direct_sum(al.so(3), LieAlgebra({}, 1))
    assert ls.is_isomorphic(gl2, u2) is False
    # Equal Killing signature and dimensions, but different simple ideals.
    first = direct_sum(al.su(3), al.sl(2), al.sl(2))
    second = direct_sum(al.su(3), al.so(3, 1))
    assert ls.is_isomorphic(first, second) is False


def test_invariants_separate_or_leave_open() -> None:
    poincare = inhomogeneous(al.so(3, 1), "poincare")
    euclid = inhomogeneous(al.so(4), "euclid")
    assert ls.is_isomorphic(poincare, euclid) is False
    assert ls.is_isomorphic(poincare, scrambled(poincare, 2)) is None
    flat = LieAlgebra({}, 3, name="flat")
    assert ls.is_isomorphic(flat, heisenberg()) is False
    # [h, x] = x, [h, y] = c y: c and the derivation count tell some apart.
    sheared = LieAlgebra(
        {
            (0, 1): [0, 1, 0],
            (1, 0): [0, -1, 0],
            (0, 2): [0, 1, 1],
            (2, 0): [0, -1, -1],
        },
        3,
    )
    scaled = LieAlgebra(
        {
            (0, 1): [0, 1, 0],
            (1, 0): [0, -1, 0],
            (0, 2): [0, 0, 1],
            (2, 0): [0, 0, -1],
        },
        3,
    )
    assert ls.is_isomorphic(sheared, scaled) is False
    assert ls.invariants(scaled)["derivations"] == 6


def test_explicit_isomorphisms_of_split_algebras() -> None:
    for first, second in (
        (al.sp(2), al.so(3, 2)),
        (al.sl(4), al.so(3, 3)),
        (al.so(2, 2), direct_sum(al.sl(2), al.sl(2))),
    ):
        images = ls.isomorphism(first, second)
        size = first.dimension
        for i in range(size):
            for j in range(i):
                c = first.basis_bracket(i, j)
                expected = tuple(
                    sum(c[k] * images[k][m] for k in range(size)) for m in range(size)
                )
                assert second.bracket(images[i], images[j]) == expected


def test_explicit_isomorphism_errors() -> None:
    with pytest.raises(EasyError, match="dimensions differ"):
        ls.isomorphism(al.sl(2), al.sl(3))
    with pytest.raises(EasyError, match="types B3 and C3 differ"):
        ls.isomorphism(al.so(4, 3), al.sp(3))
    with pytest.raises(EasyError):
        ls.isomorphism(al.so(3), al.sl(2))
    with pytest.raises(EasyError, match="split over Q"):
        ls.isomorphism(al.gl(2), al.gl(2))
    with pytest.raises(EasyError, match="kind must be"):
        ls.root_decomposition(al.sl(2), kind="complex")
    compact = ls.root_decomposition(al.so(3, 2), kind="imaginary")
    assert compact.kinds == ("imaginary", "imaginary") and compact.type == "B2"
