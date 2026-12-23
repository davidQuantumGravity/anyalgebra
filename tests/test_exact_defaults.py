"""Regression tests for exact dispatch, independently ordered operations and bounds."""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import comb
from operator import mul
from random import Random

import pytest

import anyalgebra.composition as ca
import anyalgebra.easy as aa
import anyalgebra.jordan as aj
from anyalgebra._dickson import standard
from anyalgebra._packed import cyclic
from anyalgebra.analysis import elementary, fingerprint
from anyalgebra.branching import Embedding
from anyalgebra.core.domains import QQ
from anyalgebra.core.rational import Rational
from anyalgebra.experimental.exact_linear import (
    SparseRationalOperator,
    jacobi_basis_triples,
    jacobi_certificate,
    sparse_trace_gram,
)
from anyalgebra.lie import RationalVector
from anyalgebra.linear.matrix import MatrixSpace
from anyalgebra.linear.solve import InconsistentSolution, rref, solve
from anyalgebra.matrices import Mat
from anyalgebra.polynomials import Monomial, Polynomial, symbols
from anyalgebra.weights import Character, lie_type


def test_adams_powers_and_external_charges() -> None:
    e = lie_type("E8")
    adjoint = e.highest_root()
    assert e.symmetric_power(adjoint, 2) == {
        RationalVector((0, 0, 0, 0, 0, 0, 0, 2)): 1,
        RationalVector((1, 0, 0, 0, 0, 0, 0, 0)): 1,
        RationalVector((0,) * 8): 1,
    }
    assert e.exterior_power(adjoint, 2) == {
        RationalVector((0, 0, 0, 0, 0, 0, 1, 0)): 1,
        adjoint: 1,
    }
    system = lie_type("A2+U1")
    h = (1, 0, F(1, 3))
    assert system.exterior_power(h, 2) == {RationalVector((0, 1, F(2, 3))): 1}
    assert system.exterior_power(h, 3) == {RationalVector((0, 0, 1)): 1}
    assert system.exterior_power(h, 4) == {}
    assert system.symmetric_power(h, 0) == {RationalVector((0, 0, 0)): 1}
    assert lie_type("U1").symmetric_power((F(-2, 3),), 101) == {(F(-202, 3),): 1}
    for weight in system.character(h):
        assert type(weight) is RationalVector and all(type(q) is F for q in weight)
    # Arbitrary callers cannot mutate the internal character cache.
    system.dominant_character(h).clear()
    assert system.dominant_character(h) == {RationalVector(h): 1}
    with pytest.raises(aa.EasyError, match="integer Dynkin"):
        system.symmetric_power((F(1, 2), 0, 0), 0)
    projection = Embedding(
        system, lie_type("A2+U1"), ((1, 0, 0), (0, 1, 0), (0, 0, F(2, 3)))
    )
    assert projection.branch(h) == {RationalVector((1, 0, F(2, 9))): 1}
    bad = Embedding(lie_type("A1"), lie_type("A1"), ((F(1, 2),),))
    with pytest.raises(aa.EasyError, match="character"):
        bad.branch((1,))


def test_recurrence_does_not_reassociate_and_handles_zero_orbits() -> None:
    a = aa.algebra(
        ("x", "y"), {("x", "x"): "y", ("y", "x"): "x", ("y", "y"): "x"}, unit=None
    )
    x, y = a.basis
    assert (x * x) * (x * x) == x and x**4 == y
    assert a.structure.operation._index is None
    assert a._product_table.dimension == 2
    assert x**4 == y
    assert x ** (10**18) == y and x ** (10**18 + 1) == x
    nilpotent = aa.algebra(("x", "y"), {("x", "x"): "y"}, unit=None)
    assert nilpotent[0] ** 128 == nilpotent.zero
    scaled = aa.algebra(("p",), {("p", "p"): {"p": F(1, 3)}}, unit=None)
    assert scaled(3) ** (10**18) == scaled(3)
    for obj in (
        a(F(1, 3), F(-2, 5)),
        ca.sedenions()(*range(-8, 8)),
        aa.octonions()(F(1, 2**90), F(1, 3**65), 0, 0, 0, 0, 0, 0),
    ):
        left = obj
        for i in range(2, 25):
            left = left * obj
            if i in (3, 4, 5, 6, 10, 17, 24):
                assert obj**i == left and (obj**i).algebra is obj.algebra


def test_decomposition_preserves_order_and_rejects_missing_lower_weights() -> None:
    system = lie_type("A1+U1")
    charge = F(2, 7)
    sums: Character = {}
    for highest, count in ((6, 2), (4, 3), (2, 1), (0, 5)):
        for weight, m in system.character((highest, charge)).items():
            sums[weight] = sums.get(weight, 0) + count * m
    assert list(system.decompose(sums).items()) == [
        ((F(i), charge), m) for i, m in ((6, 2), (4, 3), (2, 1), (0, 5))
    ]
    del sums[F(2), charge]
    with pytest.raises(aa.EasyError, match="character"):
        system.decompose(sums)


@pytest.mark.parametrize("n", [7, 15, 127, 511, 1023, 2047])
def test_tower_rotation_signs_and_inverse(n: int) -> None:
    from anyalgebra._dickson import _rotate

    a = tuple(range(1, n + 1))
    b = tuple(range(-n, 0))
    actual = _rotate(a, b)
    expected = []
    for j, (x, y) in enumerate(zip(a, b, strict=True), 1):
        for _ in range(j.bit_count()):
            x, y = -y, x
        expected.append((x, y))
    assert actual == tuple(zip(*expected, strict=True))
    assert _rotate(*actual, inverse=True) == (a, b)


@pytest.mark.parametrize("n", [16, 32, 64, 128, 256])
def test_scaled_tower_transforms_and_fused_evaluation(n: int) -> None:
    rng = Random(372 + n)
    a, b = (tuple(rng.randrange(-400, 400) for _ in range(n)) for _ in range(2))
    rule = standard(n)
    assert rule.products == n * (9 * (n.bit_length() - 1) - 13) // 4 + 6
    encoded = tuple(map(mul, rule.left(a), rule.right(b)))
    assert len(encoded) == rule.products
    expected = [0] * n
    for i, j in product(range(n), repeat=2):
        expected[i ^ j] += ca._basis_sign(i, j) * a[i] * b[j]
    assert (
        rule.output(encoded)
        == rule.apply(a, b)
        == tuple(v * rule.divisor for v in expected)
    )
    assert ca.cayley_dickson_product(a, b) == tuple(expected)
    # The output map must be integer-linear even on unpaired, arbitrary
    # coordinates because tensor products use it between transformations.
    u = tuple(i % 5 - 2 for i in range(rule.products))
    v = tuple(i % 3 - 1 for i in range(rule.products))
    assert rule.output(tuple(i + j for i, j in zip(u, v, strict=True))) == tuple(
        i + j for i, j in zip(rule.output(u), rule.output(v), strict=True)
    )


@pytest.mark.parametrize("active", [0, 2, 3])
def test_very_sparse_tower_slots_and_cancellation(active: int) -> None:
    # Four products hit the sparse cutoff at n=32. Six use the regular loop.
    left = [F()] * 32
    right = [F()] * 32
    left[0], left[7] = F(3, 5), F(3, 5)
    for i in (0, 7, 21)[:active]:
        right[i] = F(1, 9)
    expected = [F()] * 32
    for i, j in product((0, 7), (0, 7, 21)):
        expected[i ^ j] += ca._basis_sign(i, j) * left[i] * right[j]
    assert not expected[0]
    result = ca.cayley_dickson_product(left, right)
    assert result == tuple(expected) and all(type(x) is F for x in result)
    with pytest.raises(aa.EasyError):
        ca.cayley_dickson_product([0] * 32, [True] + [0] * 31)


@pytest.mark.parametrize("n", [8, 17, 32, 63])
def test_signed_cyclic_fold_at_extreme_slots(n: int) -> None:
    for a, b in (
        ([-1] * n, [127] * n),
        ([1, -1] * (n // 2) + [1] * (n % 2), [3] * n),
        ([2**90] * n, [-(2**95)] * n),
        ([0] * (n - 1) + [-17], [0] * (n - 1) + [33]),
    ):
        packed = cyclic(n, dict(enumerate(a)), dict(enumerate(b)))
        assert packed is not None
        assert list(packed) == [
            sum(a[i] * b[(k - i) % n] for i in range(n)) for k in range(n)
        ]
    assert cyclic(n, {0: 2**1000}, {0: 3}) is None


def test_cyclic_recognition_requires_every_cell() -> None:
    for n in (4, 7, 8, 11, 12, 16):
        _check_cyclic_table(n)


def _check_cyclic_table(n: int) -> None:
    labels = tuple(f"z{i}" for i in range(n))
    data = {
        (x, y): labels[(i + j) % n]
        for i, x in enumerate(labels)
        for j, y in enumerate(labels)
    }
    for valid in (True, False):
        if not valid:
            data[labels[-1], labels[-1]] = labels[1]
        group = aa.algebra(labels, data, unit=None)
        left = group(*(F(i + 1, 3) for i in range(n)))
        right = group(*(F((-1) ** i, 5) for i in range(n)))
        assert left * right == group.multiplication("reference")(left, right)
        assert group._product_table._cyclic is valid
        if valid:
            # Omit the leading slot and accumulate into a nonempty dot product.
            partial = left - group[0] / 3
            ref = group.multiplication("reference")
            assert partial * right == ref(partial, right)
            row = Mat(group, ((left, -partial),))
            col = Mat(group, ((right,), (right,)))
            assert (row @ col)[0, 0] == ref(left - partial, right)


def test_mixed_radix_powers_and_thin_support() -> None:
    x, y, z = symbols("x y z")
    for value, n in (
        (1 + 2 * x - y, 11),
        (x + x * y + z * F(3, 7), 7),
        (1 + x**100_000 + y, 5),
    ):
        expected = Polynomial.constant(1)
        for _ in range(n):
            # The short base forces the independent sparse product.
            expected = expected * value
        assert (value**n).terms == expected.terms
    assert (x * y * z) ** 10_000 == Polynomial(
        {(("x", 10000), ("y", 10000), ("z", 10000)): F(1)}
    )
    f = (1 + x + y) ** 4
    g = (1 - x - y) ** 4
    assert f * g == (1 - (x + y) ** 2) ** 4
    assert (x - x) ** 0 == 1


def test_repeated_polynomials_keep_order_and_cancel_before_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = aa.algebra(
        ("a", "b", "c", "d", "e"),
        {
            ("a", "a"): {"e": F(5, 9)},
            ("b", "b"): {"e": F(-5, 9)},
            ("a", "b"): {"a": F(2, 3), "c": 1},
            ("b", "a"): {"a": F(-5, 7), "d": 1},
        },
        unit=None,
    )
    x, y = symbols("x y")
    f, g = 1 + x + y, 1 - x * y
    zero = Polynomial()
    u = aa.Generic(a, [f, g, Polynomial(f.terms), g, zero])
    v = aa.Generic(a, [g, f, g, Polynomial(f.terms), zero])

    def expected(p: Polynomial, q: Polynomial) -> aa.Generic:
        return aa.Generic(a, [p * F(2, 3) - q * F(5, 7), zero, p, q, zero])

    uv, vu = expected(f**2, g**2), expected(g**2, f**2)
    expand = Polynomial._product_terms
    calls: list[tuple[Polynomial, Polynomial]] = []

    def tracked(left: Polynomial, right: Polynomial) -> dict[Monomial, F]:
        calls.append((left, right))
        return expand(left, right)

    monkeypatch.setattr(Polynomial, "_product_terms", tracked)
    assert u * v == uv
    assert len(calls) == 2 and (f, f) in calls and (g, g) in calls
    assert v * u == vu
    assert aa.comm(u, v) == uv - vu
    assert aa.anticomm(u, v) == uv + vu
    assert not aa.comm(u, u)


def test_power_and_product_reuse_observe_later_mutations() -> None:
    a = aa.octonions()
    x, y = symbols("x y")
    unit = aa.Generic(a, [x, y, x * y, x**2] * 2)
    # Distinct coordinate pairs can give the very same monomial.
    assert aa.comm(unit, unit) == a.zero
    assert aa.anticomm(unit, unit) == (unit * unit) * 2
    assert unit * unit == ((unit * 2) * unit) / 2
    symbols_v = a.generic("v")
    original = unit * symbols_v
    unit.coordinates[0].terms[(("x", 1),)] = F(-2)
    assert unit * symbols_v != original
    assert unit * symbols_v == (unit * (symbols_v * 2)) / 2

    x, y = symbols("x y")
    f, g = 1 + x + y, 1 - x * y
    symbolic = aa.Generic(a, [f, g] * 4)
    before = symbolic * symbolic
    f.terms[()] = F(9)
    after = symbolic * symbolic
    assert before != after
    fresh = aa.Generic(a, [Polynomial(dict(p.terms)) for p in symbolic.coordinates])
    assert after == fresh * fresh
    u, v = a(*range(1, 9)), a(*range(-8, 0))
    matrix = Mat(a, ((u, v), (v, u)))
    column = Mat(a, ((u,), (v,)))
    for _ in range(3):
        assert (matrix @ column)[0, 0] == u * u + v * v
    u.raw = a(*range(2, 10)).raw
    assert (matrix @ column)[0, 0] == u * u + v * v
    assert (matrix @ column)[1, 0] == v * u + u * v


def test_rational_reports_and_alternative_failures() -> None:
    a = aa.algebra(
        ("a", "b"), {("a", "a"): {"b": F(-3, 7)}, ("b", "a"): "a"}, unit=None
    )
    report = fingerprint.algebra_fingerprint(a.structure)
    assert dict(a.facts()) == {
        "dimension": report.dimension,
        "commutative": report.commutative,
        "associative": report.associative,
        "unit": report.unit_status,
        "nucleus dimension": report.nucleus_dimension,
        "center dimension": report.center_dimension,
        "derivation dimension": report.derivation_dimension,
    }
    assert not ca.is_alternative(a)
    assert not aj.satisfies_jordan_identity(a)
    assert elementary.center(a.structure).dimension == report.center_dimension
    assert not ca.is_composition(a)
    with pytest.raises(fingerprint.FingerprintAnalysisError, match="work"):
        a.facts(max_work=1)


def test_integer_elimination_preserves_augmented_pivots_and_contradictions() -> None:
    space = MatrixSpace(3, 3, QQ())
    a = space.element((((1, 3), 0, (2, 7)), ((2, 3), 0, (4, 7)), (0, 0, 0)))
    reduction = rref(a)
    assert reduction.pivot_columns == (0,) and reduction.free_columns == (1, 2)
    assert reduction.rref.entry(0, 2) == QQ().element((6, 7))
    b = MatrixSpace(3, 1, QQ()).element(((1,), (3,), (0,)))
    out = solve(a, b)
    assert type(out) is InconsistentSolution and out.contradictory_row == 1
    assert out.reduced_augmented_row.entry(0, 3) == QQ().element(1)


def test_sparse_jacobi_certificate_preserves_first_failure_and_direct_counts() -> None:
    n = 8
    table: list[list[list[tuple[int, F]]]] = [[[] for _ in range(n)] for _ in range(n)]

    def bracket(i: int, j: int, k: int) -> None:
        table[i][j] = [(k, F(2, 3)), (k, F(1, 3)), (0, F(1)), (0, F(-1))]
        table[j][i] = [(k, F(-1))]

    bracket(0, 1, 2)
    bracket(1, 2, 0)
    bracket(2, 0, 1)
    cert = jacobi_certificate(table)
    assert cert.direct_triples < cert.certified_triples == comb(n, 3)
    assert (cert.certified_triples, cert.failure) == jacobi_basis_triples(table)
    bracket(5, 6, 6)
    bracket(6, 7, 7)
    failure = jacobi_certificate(table)
    assert (
        (failure.certified_triples, failure.failure)
        == jacobi_basis_triples(table)
        == (55, (5, 6, 7))
    )
    table[0][0] = [(1, F(1))]
    with pytest.raises(ValueError, match="alternating"):
        jacobi_certificate(table)


def test_trace_gram_coprime_denominators() -> None:
    a, b = F(1, 2**100), F(1, 3**73)
    first = SparseRationalOperator.from_mapping(3, {(0, 1): a})
    second = SparseRationalOperator.from_mapping(3, {(1, 0): b})
    assert sparse_trace_gram((first, second)) == ((F(), a * b), (a * b, F()))


def test_fingerprint_recovers_the_first_rational_witness_and_all_ranks() -> None:
    # Only (a,a,a) associates incorrectly. The first noncommuting pair
    # has the opposite sign to the only nonzero mixed product.
    x = aa.algebra(
        ("a", "b", "c"),
        {("a", "a"): {"b": F(2, 3)}, ("b", "a"): {"c": F(3, 5)}},
        unit=None,
    )
    r = fingerprint.algebra_fingerprint(x.structure)
    assert r.commutativity_pairs_checked == 2
    assert r.commutativity_report.witness_indices == (0, 1)
    assert r.commutativity_report.witness_value == (
        Rational(0),
        Rational(0),
        Rational(-3, 5),
    )
    assert r.associativity_triples_checked == 1
    assert r.associativity_report.witness_indices == (0, 0, 0)
    assert r.associativity_report.witness_value == (
        Rational(0),
        Rational(0),
        Rational(2, 5),
    )
    assert (
        r.left_nucleus_dimension,
        r.middle_nucleus_dimension,
        r.right_nucleus_dimension,
    ) == (2, 2, 2)
    assert (
        r.left_annihilator_dimension,
        r.right_annihilator_dimension,
        r.two_sided_annihilator_dimension,
    ) == (1, 2, 1)
    assert (r.nucleus_dimension, r.center_dimension) == (2, 1)
    assert r.product_span_dimension == r.product_span_ideal_dimension == 2
    assert (
        r.derivation_dimension == fingerprint.derivation_algebra(x.structure).dimension
    )
    assert dict(x.facts())["center dimension"] == 1
    q = fingerprint.algebra_fingerprint(aa.quaternions().structure)
    assert q.associativity_triples_checked == 4**3 and q.associative
    assert q.nucleus_dimension == 4 and q.center_dimension == 1


def test_sparse_powers_beyond_the_discovery_limit_and_wide_table() -> None:
    names = tuple(f"v{i}" for i in range(66))
    a = aa.algebra(
        names,
        {(v, names[0]): names[(i + 1) % 66] for i, v in enumerate(names)},
        unit=None,
    )
    assert a[0] ** 68 == a[1]
    assert a.zero ** (10**18) == a.zero
    b = aa.algebra(
        ("a", "b"), {("a", "a"): {"a": F(1, 2**97), "b": F(1, 3**75)}}, unit=None
    )
    x = b[0]
    expected = x
    for _ in range(10):
        expected = expected * x
    assert x**11 == expected
    assert ca.is_alternative(aa.algebra(names[:32], {}, unit=None))
    late = aa.algebra(
        names[:32], {("v29", "v29"): "v30", ("v30", "v29"): "v28"}, unit=None
    )
    assert not ca.is_alternative(late)


@pytest.mark.parametrize("scale", [1, 1 << 10000], ids=["packed", "unpacked"])
def test_jacobi_does_not_infer_individual_terms_of_a_proved_sum(scale: int) -> None:
    # [0,1] is central but neither summand individually acts by derivations.
    # With 20 coordinates the larger example also exceeds the packing budget.
    n = 20
    table: list[list[list[tuple[int, F]]]] = [[[] for _ in range(n)] for _ in range(n)]
    for i, j, terms in (
        (0, 1, ((2, scale), (3, scale))),
        (2, 4, ((4, 1),)),
        (3, 4, ((4, -1),)),
        (2, 5, ((5, 1),)),
        (3, 5, ((5, -1),)),
        (4, 5, ((5, 1),)),
    ):
        table[i][j] = [(k, F(c)) for k, c in terms]
        table[j][i] = [(k, F(-c)) for k, c in terms]
    proof = jacobi_certificate(table)
    assert proof.seeds == (0, 1, 2)
    assert proof.failure == (2, 4, 5)
    assert (proof.certified_triples, proof.failure) == jacobi_basis_triples(table)


def test_branch_with_coprime_projection_rows() -> None:
    source = lie_type("A2")
    projection = Embedding(source, lie_type("U1"), ((F(1, 2**97), F(-1, 3**75)),))
    direct = {projection.project(w): m for w, m in source.character((1, 0)).items()}
    assert len(direct) == 3 and projection.branch((1, 0)) == direct
