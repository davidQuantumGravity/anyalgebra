"""Cross-check built-in domain contractions and matrix products by definition."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from itertools import product
from typing import cast

import pytest

import anyalgebra.composition as ca
import anyalgebra.easy as aa
import anyalgebra.matrices as am
from anyalgebra._contraction import _quotient
from anyalgebra.algebra.multilinear import (
    FiniteMultilinearStructure,
    StructureConstants,
    _evaluate_terms,
    evaluate_multilinear,
)
from anyalgebra.core.domains import Domain, QQ, ZZ, _RationalElement
from anyalgebra.core.modules import Basis, FreeModule
from anyalgebra.fixtures import composition as fixtures
from anyalgebra.linear.matrix import MatrixSpace


@pytest.mark.parametrize("arity", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("domain", [ZZ(), QQ()])
def test_arbitrary_arity_matches_the_ordered_expansion(
    domain: Domain[object], arity: int
) -> None:
    module = FreeModule(domain, Basis(("x", "y", "z"), coefficient_domain=domain))
    entries = []
    for i, key in enumerate(product(range(3), repeat=arity)):
        for k in range(3):
            if (i + k) % 3:
                c = (-1) ** k * (i + k)
                entries.append(
                    ((*key, k), domain.element(c if domain is ZZ() else (c, i + 3)))
                )
    constants = StructureConstants.from_sparse(
        (module.basis,) * arity, module.basis, entries
    )
    a = FiniteMultilinearStructure.from_structure_constants(module, constants)
    for values in ({0: 1}, {0: 3}, {0: -2, 2: 4}, {0: 2, 1: -1, 2: 5}, {}):
        args = tuple(
            module.element({(i + s) % 3: q for i, q in values.items()})
            for s in range(arity)
        )
        actual = evaluate_multilinear(a, *args)
        assert actual == _evaluate_terms(a, args)
        assert actual.parent is module


@pytest.mark.parametrize(
    "factory",
    [
        fixtures.quaternion_fixture,
        fixtures.split_quaternion_fixture,
        fixtures.octonion_fixture,
        fixtures.split_octonion_fixture,
    ],
)
def test_integer_formula_restores_the_integer_parent(
    factory: Callable[[], FiniteMultilinearStructure],
) -> None:
    a = factory()
    z = a.module
    x = z.element({i: (2**270 + 3 * i) * (-1) ** i for i in range(z.rank)})
    y = z.element({i: 5 - i * 2 for i in range(z.rank)})
    for left, right in (
        (x, y),
        (y, x),
        (z.element({1: 3}), z.element({0: -4})),
        (z.element({0: 2}), z.element({0: 1, 1: 3})),
    ):
        value = evaluate_multilinear(a, left, right)
        assert value == _evaluate_terms(a, (left, right))
        assert all(
            type(c.value) is int and c.parent is ZZ()
            for c in value.coordinates().values()
        )
    assert a.operation._index is not None
    d, cells = a.operation._index.integral
    assert a.operation._index.formula.matches(d, cells)
    with pytest.raises(ArithmeticError, match="nonintegral"):
        _quotient(3, 2)


def test_reference_is_independent_of_cached_multiplication() -> None:
    o = aa.octonions()
    x, y = o(*range(1, 9)), o(*range(8, 0, -1))
    ref = o.multiplication("reference")
    expected = ref(x, y)
    assert o.structure.operation._index is None
    assert evaluate_multilinear(o.structure, x.raw, y.raw) == expected.raw
    assert o.structure.operation._index is o._product_table
    assert o.multiplication()(x, y) == x * y == expected
    _, cells = o._product_table.integral
    cells[0, 0] = ((0, -1),)
    assert not o.multiplication().verify()
    assert ref(x, y) == expected
    assert o.multiplication("integer")(x, y) != expected


def _matrix_reference(x: am.Mat, y: am.Mat) -> am.Mat:
    ref = x.algebra.multiplication("reference")
    return am.matrix(
        x.algebra,
        [
            [
                sum((ref(x[i, k], y[k, j]) for k in range(x.columns)), x.algebra.zero)
                for j in range(y.columns)
            ]
            for i in range(x.rows)
        ],
    )


@pytest.mark.parametrize(
    "factory", [aa.quaternions, aa.octonions, aa.split_octonions, ca.sedenions]
)
def test_rectangular_matrix_contraction_including_mixed_support(
    factory: Callable[[], aa.Algebra],
) -> None:
    a = factory()
    x = a(*(Fraction(k + 1, 5) for k in range(a.rank)))
    y = a(*(Fraction(2 * k - 7, 3) for k in range(a.rank)))
    bad = a(Fraction(1, 2**99), Fraction(1, 3**80), *range(1, a.rank - 1))
    b = am.matrix(a, [[x, -y, x], [0, x, 0], [0, 0, 0]])
    for v in (y, a[2], bad):
        c = am.matrix(a, [[v, y], [x, -y], [x, 0]])
        actual = b @ c
        assert actual == _matrix_reference(b, c)
        assert all(t.algebra is a for row in actual for t in row)
        assert am.inner(c, c) == _matrix_reference(c, c.dagger()).trace().vector[0]
    assert am.matrix(a, [[x]]) @ am.matrix(a, [[y]]) == am.matrix(a, [[x * y]])


def test_tiny_support_in_a_large_algebra_and_unrelated_table_denominators() -> None:
    s = ca.sedenions()
    tiny = am.matrix(s, [[s.e1, 0], [0, s.e2]])
    assert tiny @ tiny == _matrix_reference(tiny, tiny)
    assert s.structure.operation._index is None
    a = aa.algebra(
        ("x", "y"),
        {("x", "y"): {"x": Fraction(1, 2**99), "y": Fraction(-1, 3**70)}},
        unit=None,
    )
    m = am.matrix(a, [[a.x, a.y], [a.x + a.y, a.x - a.y]])
    assert m @ m == _matrix_reference(m, m)


def test_matrix_space_scalar_domains_have_exact_dot_products() -> None:
    a = MatrixSpace(2, 3, ZZ()).element(((1, 0, 2), (-2, 3, 4)))
    b = MatrixSpace(3, 2, ZZ()).element(((2, 1), (1, 0), (0, -3)))
    c = a @ b
    assert c.parent.entry_parent is ZZ()
    assert c == c.parent.element(((2, -5), (-1, -14)))
    assert c.scale(-3) == c.parent.element(((-6, 15), (3, 42)))
    zeros = MatrixSpace(2, 0, ZZ()).zero() @ MatrixSpace(0, 3, ZZ()).zero()
    assert zeros == zeros.parent.element(((0, 0, 0), (0, 0, 0)))
    for q in (Fraction(3, 5), Fraction(1, 2**121)):
        t = Fraction(-1, 3**80)
        left = MatrixSpace(1, 2, QQ()).element(
            (((q.numerator, q.denominator), (t.numerator, t.denominator)),)
        )
        right = MatrixSpace(2, 1, QQ()).element((((1, 3),), ((-2, 7),)))
        got = cast(_RationalElement, (left @ right).entry(0, 0))
        assert Fraction(got.value.numerator, got.value.denominator) == q / 3 - 2 * t / 7


def test_paired_products_collect_one_sided_and_overlapping_cells() -> None:
    # This table is neither symmetric nor skew, and only y*x has a z term.
    table = aa.algebra(
        ("1", "x", "y", "z"),
        {
            ("x", "x"): {"x": -2},
            ("x", "y"): {"1": 3, "x": Fraction(2, 3), "y": 1},
            ("y", "x"): {"x": Fraction(1, 3), "y": 1, "z": -5},
            ("z", "y"): {"x": 7},
        },
        unit="1",
    )
    a = aa.Algebra(table.structure, conjugation_signs=(1, -1, -1, -1))
    ref = a.multiplication("reference")
    u, v = a(2, 1, -3, 4), a(1, 2, 1, -5)
    bad = a(1, Fraction(1, 2**101), 0, Fraction(1, 3**80))
    for x, y in [*product(a.basis, repeat=2), (u, v), (bad, u), (u, a.zero)]:
        xy, yx = ref(x, y), ref(y, x)
        assert aa.comm(x, y) == xy - yx
        assert aa.anticomm(x, y) == xy + yx
    left, right = a.generic("u"), a.generic("v")
    assert aa.comm(left, right) == left * right - right * left
    assert aa.anticomm(left, right) == left * right + right * left
    assert aa.anticomm(u, left) == u * left + left * u  # type: ignore[type-var]
    m, n = am.matrix(a, [[u, v]]), am.matrix(a, [[v, bad]])
    assert am.inner(m, n) == _matrix_reference(m, n.dagger()).trace().vector[0]
    with pytest.raises(aa.EasyError, match="cannot combine"):
        aa.comm(u, table.x)


def test_lie_brackets_match_all_ordered_terms_and_find_a_failed_identity() -> None:
    from anyalgebra.lie import LieAlgebra

    data: dict[tuple[int, int], tuple[int | Fraction, ...]] = {
        (0, 1): (1, -2, 0, 0),
        (2, 1): (0, 1, Fraction(3, 5), 1),
        (3, 2): (0, 1, 0, Fraction(1, 3)),
    }
    data.update({(j, i): tuple(-v for v in cell) for (i, j), cell in data.items()})
    g = LieAlgebra(data, 4)
    assert g.jacobi_failure() == (0, 1, 2)
    u, v = (1, -2, 3, 4), (2, 4, -3, 1)
    cases: tuple[tuple[tuple[int | Fraction, ...], tuple[int | Fraction, ...]], ...] = (
        (u, v),
        (u, u),
        ((0, 0, 5, 0), (0, -4, 0, 0)),
        (u, (0, 0, 0, 0)),
        ((Fraction(1, 2**101), Fraction(1, 3**83), 2, -1), v),
        ((0, 1), (1, 2, 3)),
    )
    for x, y in cases:
        expected = tuple(
            sum(
                (
                    a * b * g.basis_bracket(i, j)[k]
                    for i, a in enumerate(x)
                    for j, b in enumerate(y)
                ),
                Fraction(),
            )
            for k in range(4)
        )
        assert g.bracket(x, y) == expected
        assert all(type(q) is Fraction for q in g.bracket(x, y))


def test_ternary_grid_with_a_missing_pair_and_coprime_coefficients() -> None:
    module = aa.octonions().structure.module
    constants = StructureConstants.from_sparse(
        (module.basis,) * 3,
        module.basis,
        [
            ((i, j, k, (i + j + k) % 8), QQ().element((i + 1, k + 1)))
            for i, j, k in product(range(4), repeat=3)
            if i != j
        ],
    )
    a = FiniteMultilinearStructure.from_structure_constants(module, constants)
    x = module.element({0: 2, 1: 3})
    y = module.element({0: (1, 2**99), 1: (1, 3**80), 2: 1})
    for args in ((x, x, x), (y, y, x)):
        assert evaluate_multilinear(a, *args) == _evaluate_terms(a, args)


def test_lie_exact_cancellation_and_short_and_dense_row_products() -> None:
    from anyalgebra import lie

    g = lie.LieAlgebra(
        {
            (0, 1): (1, 0, 0),
            (1, 0): (-1, 0, 0),
            (0, 2): (-1, 0, 0),
            (2, 0): (1, 0, 0),
        },
        3,
    )
    x = (Fraction(1, 2**99), Fraction(1, 3**80), Fraction(-2))
    assert g.bracket(x, x) == g.bracket((1, 0, 0), (0, 1, 1)) == (Fraction(),) * 3
    assert lie.preserves_form(
        lie.rotation(2, 0, 0, 1, Fraction(1, 3)), ((1, 0), (0, 1))
    )
    assert lie.preserves_form(((1, 0), (0, 1)), ((1, 0), (0, 0)))


def test_fused_products_respect_element_overrides_and_do_not_mutate_inputs() -> None:
    class Twice(aa.Element):
        def __mul__(self, other: object) -> aa.Element:
            return super().__mul__(other) * 2

    a = aa.quaternions()
    entry = Twice(a, a[1].raw)
    x = am.matrix(a, [[entry, a[2]]])
    y = am.matrix(a, [[a[2]], [a[1]]])
    assert (x @ y)[0, 0] == (a[1] * a[2]) * 2 + a[2] * a[1]
    assert am.inner(x, x) == (x @ x.dagger()).trace().vector[0] == 3
    assert x[0, 0] is entry and entry.raw is a[1].raw


def test_kernel_commutator_both_domains_against_independent_products() -> None:
    from anyalgebra.analysis.elementary import commutator

    for a in (fixtures.octonion_fixture(), aa.octonions().structure):
        x = a.module.element({i: i + 1 for i in range(8)})
        y = a.module.element({i: 3 - i for i in range(8)})
        expected = _evaluate_terms(a, (x, y)).subtract(_evaluate_terms(a, (y, x)))
        assert commutator(a, x, y) == expected


def test_rational_subclass_capabilities_keep_the_original_evaluation_order() -> None:
    from anyalgebra.algebra.multilinear import MultilinearEvaluationError
    from anyalgebra.core.rational import Rational
    from anyalgebra.jordan import trace_form

    class Override(_RationalElement):
        def multiply(self, other: object) -> _RationalElement:
            return QQ().element(43)

    c = Override(QQ(), Rational(2))
    space = MatrixSpace(1, 1, QQ())
    x = space.element(((c,),))
    y = space.element(((4,),))
    assert (x @ y).entry(0, 0) == QQ().element(43)

    module = FreeModule(QQ(), Basis(("d1",), coefficient_domain=QQ()))
    constants = StructureConstants.from_sparse(
        (module.basis, module.basis), module.basis, [((0, 0, 0), c)]
    )
    b = FiniteMultilinearStructure.from_structure_constants(module, constants)
    a = aa.wrap(b, unit="d1", conjugation_signs=(1,))
    u, v = a[0], a[0] * 2
    expected = evaluate_multilinear(b, u.raw, v.raw)
    assert (u * v).raw == expected and (u * v).vector == (Fraction(86),)
    assert a.multiplication().method_for(u, v) == "reference"
    assert a.multiplication().algorithm == "reference"
    assert a.multiplication().scalar_multiplications == 1
    assert a.multiplication().additions == 0
    assert a.multiplication("integer")(u, v).raw == expected
    assert not a.multiplication().verify()
    assert trace_form(u, v) == Fraction(86)
    p = am.matrix(a, [[u, u]])
    q = am.matrix(a, [[v, u]])
    assert (p @ q.dagger())[0, 0] == (u * v) + (u * u)
    assert am.inner(p, q) == Fraction(129)

    o = aa.octonions()
    custom_input = aa.Element(o, o.structure.module.element({1: c, 2: 3}))
    assert o.multiplication().method_for(custom_input, o[2]) == "reference"
    with pytest.raises(MultilinearEvaluationError):
        custom_input * o[2]
    with pytest.raises(MultilinearEvaluationError):
        aa.comm(custom_input, o[2] + o[3])
