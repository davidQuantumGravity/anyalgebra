"""Compare the default product and explicit methods with the defining table."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

import anyalgebra.clifford as cl
import anyalgebra.composition as ca
import anyalgebra.easy as aa
import anyalgebra.jordan as aj
from anyalgebra._bilinear import discover
from anyalgebra.algebra.multilinear import _evaluate_terms
from anyalgebra.polynomials import symbols


def _reference(x: aa.Element, y: aa.Element) -> aa.Element:
    return aa.Element(x.algebra, _evaluate_terms(x.algebra.structure, (x.raw, y.raw)))


def _example() -> aa.Algebra:
    return aa.algebra(
        ("u", "v", "w"),
        {
            ("u", "v"): {"u": Fraction(3, 2), "w": -2},
            ("v", "u"): "-u",
            ("w", "v"): {"w": Fraction(2, 3)},
            ("v", "w"): "v",
        },
        unit=None,
        name="O",
    )


def test_automatic_product_and_forced_rational_paths() -> None:
    a = _example()
    auto = a.multiplication()
    assert auto is a.multiplication(method="auto")
    assert auto.verify()
    assert auto.scalar_multiplications == 4
    assert auto.additions == 2
    for method in ("indexed", "integer", "bilinear", "reference"):
        plan = a.multiplication(method=method)
        assert plan.verify()
        for x, y in product(
            (*a.basis, a.zero, a(1, 2, 3), a(Fraction(-2, 3), 4, 5)), repeat=2
        ):
            expected = _reference(x, y)
            assert plan.multiply(x, y) == x * y == expected
            assert plan.multiply(x, y).raw.parent is a.structure.module
    assert a(1, 0, 3) * a.v == a.u * Fraction(3, 2)


def test_plan_boundaries() -> None:
    a, b = _example(), _example()
    plan = a.multiplication()
    reference = a.multiplication("reference")
    assert reference.algorithm == "reference" and reference.scalar_multiplications == 5
    assert a.multiplication("indexed").algorithm == "indexed"
    with pytest.raises(aa.EasyError, match="same algebra"):
        plan.multiply(a.u, b.u)
    with pytest.raises(aa.EasyError, match="same algebra"):
        plan.multiply(a.u, 1)  # type: ignore[arg-type]
    with pytest.raises(aa.EasyError, match="method"):
        a.multiplication(method="unknown")
    import inspect

    assert tuple(inspect.signature(a.multiplication).parameters) == ("method",)
    assert plan(a.u, a.v) == plan.multiply(a.u, a.v) == a.u * a.v
    assert reference(a.v, a.u) == a.v * a.u


@pytest.mark.parametrize(
    ("signature", "rank"),
    [
        ((2, 0), 7),
        ((1, 1), 7),
        ((1, 2), 21),
        ((1, 3), 56),
        ((2, 2), 49),
        ((0, 4), 56),
        ((4, 1), 168),
    ],
)
def test_clifford_blade_permutation(signature: tuple[int, int], rank: int) -> None:
    a = cl.clifford(*signature)
    plan = a.multiplication()
    assert plan.algorithm.startswith("clifford(")
    assert plan.scalar_multiplications == rank
    assert plan.verify()
    x, y = a(*range(1, a.rank + 1)), a(*range(-a.rank, 0))
    assert x * y == _reference(x, y)


def test_table_free_tower_against_classical_four_products() -> None:
    # Independent defining recursion. No sign function, table or fast
    # multiplication code is used in the reference.
    def bar(x: tuple[int, ...]) -> tuple[int, ...]:
        return x[:1] + tuple(-u for u in x[1:])

    def ordinary(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
        if len(x) == 1:
            return (x[0] * y[0],)
        h = len(x) // 2
        a, b, c, d = x[:h], x[h:], y[:h], y[h:]
        ac, db = ordinary(a, c), ordinary(bar(d), b)
        da, bc = ordinary(d, a), ordinary(b, bar(c))
        return tuple(u - v for u, v in zip(ac, db, strict=True)) + tuple(
            u + v for u, v in zip(da, bc, strict=True)
        )

    rng = Random(811)
    n = 256
    x, y = (tuple(rng.randrange(-5000, 5000) for _ in range(n)) for _ in range(2))
    actual = ca.cayley_dickson_product(
        [Fraction(i, 3) for i in x], [Fraction(i, 5) for i in y]
    )
    assert actual == tuple(Fraction(t, 15) for t in ordinary(x, y))
    # The growth guard declines integer scaling, even at dense support.
    u = (Fraction(1, 2**130), Fraction(1, 3**95)) + (Fraction(2),) * 6
    v = (Fraction(-1),) * 8
    a = aa.octonions()
    assert ca.cayley_dickson_product(u, v) == _reference(a(*u), a(*v)).vector


def test_no_unsigned_transform_for_twisted_or_degenerate_products() -> None:
    a = cl.grassmann(3)
    assert a.multiplication().verify()
    assert a.multiplication().algorithm != "walsh"
    assert a.e1 * a.e2 == -a.e2 * a.e1
    assert not a.e2 * a.e2
    assert a.multiplication().method_for(a.one, a.e2) == "indexed"
    assert a.one * a.e2 == a.e2
    b = cl.clifford(2, 2)
    assert b.e1 * b.e2 == b.e12
    assert "_product_table" not in vars(b)
    assert (b.e1 * 2) * (b.e2 * 3) == b.e12 * 6


@pytest.mark.parametrize(
    ("make", "name", "rank"),
    [
        (ca.reals, "integer", 1),
        (ca.complexes, "complex", 3),
        (ca.split_complexes, "walsh", 2),
        (aa.quaternions, "quaternion", 8),
        (aa.split_quaternions, "split-quaternion", 7),
        (aa.octonions, "octonion", 30),
        (aa.split_octonions, "split-octonion", 28),
        (ca.split_octonions, "split-octonion", 28),
        (ca.sedenions, "sedenion", 98),
        (
            lambda: ca.cayley_dickson(ca.octonions(), gamma=1, name="Os"),
            "double(octonion)",
            120,
        ),
        (
            lambda: ca.cayley_dickson(ca.octonions(), gamma=2, name="O"),
            "polarization",
            136,
        ),
        (
            lambda: ca.cayley_dickson(ca.sedenions(), gamma=1, name="T"),
            "double(sedenion)",
            392,
        ),
        (
            lambda: ca.tensor(ca.complexes(), ca.quaternions()),
            "tensor(complex, quaternion)",
            24,
        ),
    ],
)
def test_recognizes_multiplication_by_coefficients(
    make: Callable[[], aa.Algebra], name: str, rank: int
) -> None:
    a = make()
    plan = a.multiplication()
    assert plan.algorithm == name
    assert plan.scalar_multiplications == rank
    assert plan.verify()
    x = a(*(Fraction(2 * i - 3, 5) for i in range(a.rank)))
    y = a(*(Fraction(i + 1, 7) for i in range(a.rank)))
    assert plan.multiply(x, y) == _reference(x, y)
    assert a.multiplication("bilinear").multiply(y, x) == _reference(y, x)
    assert plan.method_for(a.basis[0], a.basis[0]) == "indexed"


def _convolution(n: int, op: Callable[[int, int], int]) -> aa.Algebra:
    labels = tuple(f"x{i}" for i in range(n))
    return aa.algebra(
        labels,
        {
            (a, b): labels[op(i, j) % n]
            for i, a in enumerate(labels)
            for j, b in enumerate(labels)
        },
        unit=None,
    )


def test_walsh_and_cyclic_are_distinct_and_exact() -> None:
    for op, name, count in (
        (int.__xor__, "walsh", 16),
        (int.__add__, "cyclic-karatsuba", 41),
    ):
        a = _convolution(16, op)
        plan = a.multiplication()
        assert plan.algorithm == name
        assert plan.scalar_multiplications == count
        assert plan.verify()
        x, y = a(*range(1, 17)), a(*range(-16, 0))
        assert plan.method_for(x, y) == ("bilinear" if name == "walsh" else "integer")
        huge = x * (2**300)
        assert plan.method_for(huge, huge) == "bilinear"
        assert huge * huge == _reference(huge, huge)
        assert x * y == _reference(x, y)
    assert (
        ca.tensor(ca.split_complexes(), ca.split_complexes()).multiplication().algorithm
        == "walsh"
    )


def test_automatic_polarization_and_noncommutativity() -> None:
    # Opposite cross terms, equal cross terms and general rational cells.
    table: dict[tuple[str, str], aa.Product] = {
        ("x", "x"): "y",
        ("y", "y"): "z",
        ("z", "z"): "x",
        ("x", "y"): {"x": Fraction(-1, 3), "y": 2},
        ("y", "x"): {"x": Fraction(1, 3), "y": -2},
        ("y", "z"): "x",
        ("z", "y"): "x",
        ("z", "x"): "-x",
        ("x", "z"): "z",
    }
    a = aa.algebra(("x", "y", "z"), table, unit=None, name="quaternion")
    u, v = a(1, 2, 3), a(7, 5, 4)
    assert u * v == _reference(u, v)
    assert "formula" not in vars(a._product_table)
    plan = a.multiplication()
    wide = u * 2**300
    assert plan.method_for(wide, v) == "integer"
    assert plan.method_for(wide, wide) == "bilinear"
    assert wide * wide == _reference(wide, wide)
    assert plan.algorithm == "polarization"
    assert plan.scalar_multiplications < len(table)
    assert plan.verify()
    assert a.x * a.y != a.y * a.x


def test_proportional_cross_terms_share_one_product() -> None:
    a = aa.algebra(
        ("x", "y"),
        {
            ("x", "x"): "x",
            ("y", "y"): "y",
            ("x", "y"): {"x": Fraction(-2, 7), "y": 2},
            ("y", "x"): {"x": Fraction(3, 7), "y": -3},
        },
        unit=None,
    )
    plan = a.multiplication()
    assert plan.algorithm == "polarization" and plan.scalar_multiplications == 3
    assert plan.verify()
    x, y = a(2**300, 1), a(1, -(3**200))
    assert plan.method_for(x, y) == "bilinear"
    assert x * y == _reference(x, y) and y * x == _reference(y, x)


def test_short_support_grid_uses_the_sorted_source() -> None:
    labels = tuple(f"x{i}" for i in range(32))
    a = aa.algebra(
        labels,
        {
            ("x0", "x1"): {"x0": Fraction(-1, 2), "x1": 2},
            ("x1", "x0"): {"x0": Fraction(1, 2), "x2": -3},
        },
        unit=None,
    )
    x = a.x0 + a.x1 * Fraction(-1, 3)
    assert a.multiplication().method_for(x, x) == "indexed"
    assert x * x == _reference(x, x) and (x * x).vector[0] == 0
    assert "_product_table" not in vars(a)
    assert a.multiplication().verify()
    assert x * x == _reference(x, x)


def test_arbitrary_tables_and_symbolic_agreement() -> None:
    rng = Random(617)
    for n in (2, 3, 4, 5):
        labels = tuple(f"u{i}" for i in range(n))
        cells: dict[tuple[str, str], aa.Product] = {
            (a_label, b_label): {
                label: Fraction(rng.randrange(-2, 3), rng.randrange(1, 7))
                for label in labels
            }
            for a_label, b_label in product(labels, repeat=2)
            if rng.randrange(3)
        }
        a = aa.algebra(labels, cells, unit=None)
        p = a.multiplication("bilinear")
        assert p.verify()
        x, y = a(*range(1, n + 1)), a(*range(-n, 0))
        assert p.multiply(x, y) == x * y == _reference(x, y)
        assert x.symbolic() * y == (x * y).symbolic()
        assert a.constants() == tuple(
            tuple(_reference(u, v).vector for v in a.basis) for u in a.basis
        )
    zero = aa.algebra(("a", "b"), {}, unit=None)
    assert zero.multiplication().verify()
    assert zero.multiplication("bilinear").multiply(zero.a, zero.b) == zero.zero


def test_coprime_denominator_guard_and_override() -> None:
    a = aa.octonions()
    values = (Fraction(1, 2**97), Fraction(1, 3**60), 1, 1, 1, 1, 1, 1)
    x, y = a(*values), a(*range(1, 9))
    assert a.multiplication().method_for(x, y) == "indexed"
    assert a.multiplication("bilinear").multiply(x, y) == x * y == _reference(x, y)
    b = aa.algebra(
        ("x", "y"), {("x", "x"): {"x": values[0], "y": values[1]}}, unit=None
    )
    assert b.multiplication().algorithm == "indexed"
    assert b.multiplication("integer").verify()
    assert b(1, 1) * b(1, 1) == b(*values[:2])


def test_symbolic_accumulation_preserves_terms_and_cancellations() -> None:
    a = _example()
    s, t = symbols("s t")
    x = aa.Generic(a, ((s + 1) ** 9, s * t - 2, (s - 1) ** 9))
    y = aa.Generic(a, (s - t, (s - 1) ** 8, s * t + t))
    z = x * y
    # The first product contributes to two outputs with different weights.
    p, q, r = x.coordinates
    u, v, w = y.coordinates
    assert z.coordinates == (
        p * v * Fraction(3, 2) - q * u,
        q * w,
        -2 * p * v + r * v * Fraction(2, 3),
    )
    for values in ({"s": 0, "t": 2}, {"s": -2, "t": 3}):
        left, right = x.subs(values).element(), y.subs(values).element()
        assert z.subs(values).element() == _reference(left, right)
    o = aa.octonions()
    generic = o.generic("x")
    assert not any((generic * generic.conj()).coordinates[1:])


def test_rejects_near_misses_and_checks_every_coefficient() -> None:
    for handle in (aa.octonions(), aa.split_octonions()):
        d, original = handle._product_table.integral
        fixed = discover(8, d, original)
        assert fixed.matches(d, original)
        for key in ((0, 0), (3, 6), (7, 7)):
            ((k, sign),) = original[key]
            damaged = {**original, key: ((k, -sign),)}
            fallback = discover(8, d, damaged)
            assert fallback is not fixed and fallback.matches(d, damaged)
    a = ca.tensor(aa.quaternions(), ca.complexes())
    scale, cells = a._product_table.integral
    rule = discover(8, scale, cells)
    assert rule.matches(scale, cells)
    for changed in (
        {(0, 0): ((1, 1),)},
        {(2, 2): ((1, 1),)},
        {(5, 5): ((2, 3),)},
        {(7, 7): ((0, -1), (2, 3))},
        {(7, 7): ((0, 11),)},
    ):
        different = {**cells, **changed}
        assert not rule.matches(scale, different)
        assert discover(8, scale, different).matches(scale, different)
    fewer = dict(cells)
    del fewer[7, 7]
    assert discover(8, scale, fewer).matches(scale, fewer)
    # Never accept the identity of a name or the signs of just the generators.
    altered = aa.octonions()
    plan = altered.multiplication()
    assert plan.verify()
    altered._product_table.cells[7, 7] = ((0, Fraction(1)),)
    assert not plan.verify()


def test_verification_detects_invalid_dimensions_and_integer_weights() -> None:
    a = aa.octonions()
    plan = a.multiplication()
    assert plan.verify()
    d, cells = a._product_table.integral
    rule = a._product_table.formula
    invalid = replace(rule, products=rule.products + 1)
    assert not invalid.matches(d, cells)
    with pytest.raises(ValueError, match="number of products"):
        invalid.apply((1,) * 8, (2,) * 8)
    assert not replace(rule, output=lambda _: ()).matches(d, cells)
    cells[1, 2] = ((3, -1),)
    assert not plan.verify()


def test_damaged_clifford_and_doubled_tables_fall_back_exactly() -> None:
    # Keep all generators, squares and basis images, but change a blade
    # product. Agreement on the generators alone cannot certify the algebra.
    for a in (cl.clifford(2, 0), cl.clifford(2, 2)):
        d, cells = a._product_table.integral
        last = a.rank - 1
        ((k, v),) = cells[last, last]
        changed = {**cells, (last, last): ((k, -v),)}
        found = discover(a.rank, d, changed)
        assert not found.name.startswith("clifford") and found.matches(d, changed)
    d, cells = aa.octonions()._product_table.integral
    broken = {**cells, (0, 0): ((7, 1),)}
    assert discover(8, d, broken).matches(d, broken)


def test_tensor_with_rational_weights_and_two_split_conventions() -> None:
    b = aa.algebra(("1", "x"), {("x", "x"): {"1": Fraction(1, 3), "x": 2}})
    b = aa.wrap(b.structure, conjugation_signs=(1, 1))
    for left, right, additions in (
        (b, ca.complexes(), None),
        (aa.octonions(), aa.split_octonions(), 2840),
        (ca.octonions(), ca.split_octonions(), 2840),
        (aa.split_octonions(), aa.octonions(), 2792),
        (ca.split_octonions(), ca.octonions(), 2792),
    ):
        a = ca.tensor(left, right)
        p = a.multiplication()
        assert p.algorithm.startswith("tensor(")
        assert p.verify()
        if additions is not None:
            assert (p.scalar_multiplications, p.additions) == (840, additions)
        x, y = a(*range(1, a.rank + 1)), a(*range(-a.rank, 0))
        assert p.multiply(x, y) == a.multiplication("indexed").multiply(x, y)


def test_cayley_dickson_two_call_recursion_against_defining_tables() -> None:
    a = ca.reals()
    for n in (1, 2, 4, 8, 16, 32, 64):
        if n > 1:
            a = ca.cayley_dickson(a, name=f"A{n}")
        p = a.multiplication()
        if n >= 32:
            assert p.algorithm == "cayley-dickson"
            assert p.scalar_multiplications == {32: 262, 64: 662}[n]
            assert p.verify()
        x = tuple(Fraction(i - 15, 3) for i in range(n))
        y = tuple(Fraction(3 * i + 1, 5) for i in range(n))
        expected = a.multiplication("indexed").multiply(a(*x), a(*y))
        assert ca.cayley_dickson_product(x, y) == expected.vector
        assert a(*x) * a(*y) == expected
        for (i, j), cell in a._product_table.cells.items():
            assert cell == ((i ^ j, Fraction(ca._basis_sign(i, j))),)
    assert ca.cayley_dickson_product(a.e1.vector, a.e2.vector) == a.e3.vector
    with pytest.raises(aa.EasyError, match="power of two"):
        ca.cayley_dickson_product((1, 2, 3), (0, 0, 0))
    with pytest.raises(aa.EasyError, match="integers"):
        ca.cayley_dickson_product((True,), (1,))


def test_albert_polarization_checks_every_cell_and_trace() -> None:
    for source, name, cost in (
        (aa.octonions(), "albert", (152, 851)),
        (aa.split_octonions(), "split-albert", (146, 821)),
        (ca.split_octonions(), "split-albert", (146, 821)),
    ):
        a = aj.hermitian(source, 3)
        plan = a.multiplication()
        assert plan.algorithm == name
        assert (plan.scalar_multiplications, plan.additions) == cost
        assert plan.verify()
        x = a(*(Fraction(i, 3) for i in range(1, 28)))
        y = a(*(Fraction(-5 * i + 2, 7) for i in range(1, 28)))
        expected = _reference(x, y)
        assert plan.method_for(x, y) == "bilinear"
        assert x * y == y * x == expected
        assert aj.trace_form(x, y) == aj.trace_form(y, x) == aj.trace(expected)
        d, cells = a._product_table.integral
        # Same dimension, name and support with one coefficient changed.
        changed = {**cells, (24, 24): ((1, 2), (2, -2))}
        rule = discover(27, d, changed)
        assert rule.name != name and rule.matches(d, changed)


def test_trace_projection_uses_actual_table_and_literal_parent() -> None:
    a = aa.algebra(
        ("d1", "d2", "x"),
        {("d1", "x"): {"d1": 2, "d2": -2}, ("x", "d2"): {"d1": -3, "d2": 1}},
        unit=None,
    )
    x, y = a(2, 3, 4), a(1, 2, 3)
    assert aj.trace_form(x, y) == aj.trace(x * y) == -16
    assert aj.trace_form(y, x) == aj.trace(y * x) == -18
    with pytest.raises(aa.EasyError, match="same algebra"):
        aj.trace_form(x, aa.octonions().e1)


def test_tensor_with_an_idempotent_and_primitive_factor_scale() -> None:
    a = aj.tensor_jordan(aa.quaternions(), 2, ca.reals())
    plan = a.multiplication()
    assert plan.algorithm.startswith("tensor(quaternion, ")
    assert plan.verify()
    x, y = a(*range(1, 13)), a(*range(-12, 0))
    assert x * y == _reference(x, y)
