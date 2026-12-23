"""Compare the fast paths to definitions with different inputs and counterexamples."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import prod
from random import Random

import pytest

import anyalgebra.composition as ca
import anyalgebra.easy as aa
import anyalgebra.jordan as aj
import anyalgebra.matrices as am
from anyalgebra._bilinear import IntCells
from anyalgebra._constraints import alternative, paths
from anyalgebra._contraction import coordinates
from anyalgebra._powers import _residue
from anyalgebra.algebra.multilinear import (
    FiniteMultilinearStructure,
    StructureConstants,
    _evaluate_terms,
    evaluate_multilinear,
)
from anyalgebra.core.domains import QQ, ZZ, Domain
from anyalgebra.census.spec import CensusSpecCore
from anyalgebra.census.subobjects import analyze_finite_subobjects
from anyalgebra.core.modules import Basis, FreeModule
from anyalgebra.experimental import exceptional as ex
from anyalgebra.lie import RationalVector
from anyalgebra.weights import Character, Weight, lie_type


@pytest.mark.parametrize("domain", [ZZ(), QQ()])
def test_ternary_table_scales_and_order_follow_each_call(
    domain: Domain[object],
) -> None:
    module = FreeModule(domain, Basis(("x", "y", "z"), coefficient_domain=domain))
    rows = []
    for i, j, k in product(range(3), repeat=3):
        for h, sign in ((0, 1), (2, -1)):
            value = sign * (1 + 3 * i + 5 * j + 2 * k)
            rows.append(
                (
                    (i, j, k, h),
                    domain.element(value if domain is ZZ() else (value, k + 4)),
                )
            )
    constants = StructureConstants.from_sparse((module.basis,) * 3, module.basis, rows)
    a = FiniteMultilinearStructure.from_structure_constants(module, constants)
    x = module.element({0: 2, 1: -4, 2: 3})
    y = module.element({0: -3, 1: 1, 2: 2})
    sparse = module.element({1: 1})
    assert evaluate_multilinear(a, x, y, x) != evaluate_multilinear(a, y, x, x)
    for third in (x, y, sparse, module.zero(), x):
        args = x, y, third
        got = evaluate_multilinear(a, *args)
        assert got == _evaluate_terms(a, args)
        assert got.parent is module
    if domain is QQ():
        wide = module.element({0: (1, 2**91), 1: (1, 3**65), 2: (1, 5)})
        assert evaluate_multilinear(a, x, wide, x) == _evaluate_terms(a, (x, wide, x))
    assert a.operation._ternary is not None


def test_repeated_matrix_dots_do_not_commute_or_share_mutable_outputs() -> None:
    s = ca.sedenions()
    ref = s.multiplication("reference")
    u = s(*(F(2**310 + i, 3) for i in range(16)))
    v = s(*(F(3 * i - 18, 5) if i != 6 else F(1, 5) for i in range(16)))
    assert ref(u, v) != ref(v, u)
    left = am.Mat(s, [[u, v], [v, u], [u, v], [u / 2, v / 2]])
    right = am.Mat(s, [[v, u, u], [u, v, u]])
    for _ in range(3):
        got = left @ right
        for i, j in product(range(4), range(3)):
            assert got[i, j] == ref(left[i, 0], right[0, j]) + ref(
                left[i, 1], right[1, j]
            )
        saved = got[2, 0].raw
        got[0, 0].raw = s.zero.raw
        assert got[2, 0].raw is saved
    u.raw = (-u).raw
    assert (left @ right)[0, 0] == ref(u, v) + ref(v, u)


@pytest.mark.parametrize("distinct", [31, 32, 33, 64])
def test_indexing_keeps_every_coefficient_across_the_reuse_limit(distinct: int) -> None:
    labels = ("a", "b", "c", "d")
    values = [F(1 + i % distinct, 32) for i in range(64)]
    a = aa.algebra(
        labels,
        {
            (x, y): {z: values[16 * i + 4 * j + k] for k, z in enumerate(labels)}
            for i, x in enumerate(labels)
            for j, y in enumerate(labels)
        },
        unit=None,
    )
    left, right = a(2, 3, -5, 7), a(-1, 2, -3, 4)
    assert left * right == a.multiplication("reference")(left, right)
    table = a._product_table
    scale, integral = table.integral
    for i, j in product(range(4), repeat=2):
        expected = tuple(enumerate(values[16 * i + 4 * j : 16 * i + 4 * j + 4]))
        assert table.cells[i, j] == expected
        assert tuple((k, F(v, scale)) for k, v in integral[i, j]) == expected


def test_square_commutator_allows_cancellation_across_distinct_cells() -> None:
    # In M2 use x = E12 + E21, E11, E22, E12 as the ordered basis.
    # Neither summand of x² = E11 + E22 commutes with x by itself.
    basis = ((0, 1, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0))
    cells: IntCells = {}
    for i, j in product(range(4), repeat=2):
        a, b, c, d = basis[i]
        e, f, g, h = basis[j]
        u, v = a * e + b * g, a * f + b * h
        w, z = c * e + d * g, c * f + d * h
        cell = tuple((k, q) for k, q in enumerate((w, u, z, v - w)) if q)
        if cell:
            cells[i, j] = cell
    assert cells[0, 0] == ((1, 1), (2, 1))
    assert cells[1, 0] != cells[0, 1]
    assert alternative(4, cells, 0)
    del cells[1, 0]
    assert not alternative(4, cells, 0)


@pytest.mark.parametrize(
    ("denominators", "bounded"),
    [
        ((2**97, 3**60, 7), True),
        ((2**241, 3**155, 5**108), False),
        ((2**769, 3**512, 11), False),
    ],
)
def test_indexed_fractions_keep_denominators_local(
    denominators: tuple[int, int, int], bounded: bool
) -> None:
    o = aa.octonions()
    a, b, c = denominators
    x = o(F(1, a), F(1, b), F(-1, c), 1, 2, 3, -4, 5)
    y = o(*[F(i + 1, 3) for i in range(8)])
    automatic = o.multiplication()
    indexed = o.multiplication("indexed")
    ref = o.multiplication("reference")
    for left, right in ((x, y), (y, x), (x, x)):
        assert automatic.method_for(left, right) == "indexed"
        assert left * right == indexed(left, right) == ref(left, right)
        value = o._product_table._local_sums(
            coordinates(left.raw), coordinates(right.raw)
        )
        assert (value is not None) == bounded


def test_indexed_products_skip_denominators_of_unrelated_outputs() -> None:
    labels = ("x", "y", "z", "w")
    scales = (2**158, 3**114, 5**71, 7**59)
    alg = aa.algebra(
        labels,
        {
            (u, v): {
                name: F((-1) ** (i + j + k), scales[k]) for k, name in enumerate(labels)
            }
            for i, u in enumerate(labels)
            for j, v in enumerate(labels)
        },
        unit=None,
    )
    x, y = alg(2, -1, 4, 5), alg(3, -4, 1, -6)
    assert alg._product_table.denominator is None
    assert alg.multiplication().method_for(x, y) == "indexed"
    ref = alg.multiplication("reference")
    assert x * y == ref(x, y)
    assert alg(1, 1, 1, 1) * y == alg.zero
    assert (
        alg._product_table._local_sums(coordinates(x.raw), coordinates(y.raw))
        is not None
    )


def test_projected_inner_uses_the_actual_conjugated_form() -> None:
    s = aa.split_octonions()
    ref = s.multiplication("reference")
    x, y = s(*range(1, 9)), s(*(F(3 - i, i + 1) for i in range(8)))
    m = am.Mat(s, [[x, y], [s.zero, -x]])
    assert am.inner(m, m) == 2 * ref(x, x.conj()).vector[0] + ref(y, y.conj()).vector[0]
    assert am.inner(m, m) == am.inner(m, am.Mat(s, m.entries))


@pytest.mark.parametrize("degree", [1, 2, 3, 5])
def test_recurrence_reduction_matches_successive_shifts(degree: int) -> None:
    for c in ([-3] * degree, [0] * degree, list(range(-1, degree - 1))):
        row = [1] + [0] * (degree - 1)
        for exponent in range(66):
            assert _residue(exponent, c) == row
            row = [a + b * row[-1] for a, b in zip([0, *row[:-1]], c, strict=True)]


def test_left_powers_require_the_quadratic_identity_in_every_cell() -> None:
    labels = ("a", "b", "c", "d")
    table: dict[tuple[str, str], dict[str, int]] = {}
    for name in labels:
        table["a", name] = table[name, "a"] = {name: 1}
    for i, name in enumerate(labels[1:]):
        table[name, name] = {"a": i - 2}
    table["b", "c"], table["c", "b"] = {"b": 1, "d": 2}, {"b": -1, "d": -2}
    for mutation in (None, ("c", "b"), ("d", "d"), ("a", "d"), ("d", "a")):
        cells = table.copy()
        if mutation is not None:
            cells[mutation] = {"c": -2}
        a = aa.algebra(labels, cells, unit=None)
        x = a(F(1, 2), F(-2, 3), F(1, 5), F(-4, 7))
        ref = a.multiplication("reference")
        power = x
        for degree in range(2, 24):
            power = ref(power, x)
            if degree in (10, 15, 23):
                assert x**degree == power
        assert (a._product_table.quadratic is not None) == (mutation is None)


def test_xor_coefficients_are_checked_even_with_the_same_support() -> None:
    _, cells = aa.octonions()._product_table.integral

    def by_paths(data: IntCells) -> bool:
        assoc = paths(data)
        return all(
            assoc.get((j, i, k, r), 0) == -v == assoc.get((i, k, j, r), 0)
            for (i, j, k, r), v in assoc.items()
        )

    for key, changed in (
        ((2, 3), ((1, 2),)),
        ((3, 4), ((7, -3),)),
        ((5, 7), ((4, 1),)),
        ((1, 6), ()),
    ):
        candidate = cells.copy()
        if changed:
            candidate[key] = changed
        else:
            del candidate[key]
        assert not by_paths(candidate)
        assert not alternative(8, candidate, 1)
    assert by_paths(cells) and alternative(8, cells, 1)


def test_packed_commutators_agree_with_unpacked_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Include repeated columns, two-output cells, and a commutative algebra
    # that fails the identity. Noncommutative cells require both operators.
    samples = [
        aj.hermitian(ca.complexes(), 3),
        aa.algebra(("a", "b"), {("a", "a"): "b", ("b", "b"): "a"}, unit=None),
        aa.algebra(("a", "b"), {("a", "a"): "b", ("b", "a"): "a"}, unit=None),
    ]
    packed = [aj.satisfies_jordan_identity(a) for a in samples]
    assert packed[:2] == [True, False]
    monkeypatch.setattr(aj, "_packed_identity", lambda n, cells: None)
    assert packed == [aj.satisfies_jordan_identity(a) for a in samples]


@pytest.mark.parametrize("name", ["A2", "B2", "C3", "G2", "F4", "A1+A2"])
def test_ray_dimensions_use_each_roots_own_height(name: str) -> None:
    t = lie_type(name)
    for index in range(t.rank):
        for multiple in (1, 4, 0, 2):
            w = RationalVector(multiple * (i == index) for i in range(t.rank))
            shifted = tuple(q + v for q, v in zip(t.rho, w, strict=True))
            expected = prod(
                t._pair(shifted, root) / t._pair(t.rho, root)
                for root, _ in t.positive_roots
            )
            assert t.dimension(w) == expected


@pytest.mark.parametrize(
    ("name", "h"), [("C3", (1, 0, 0)), ("G2", (1, 0)), ("A2+U1", (1, 1, F(-1, 3)))]
)
def test_shifted_walls_reconstruct_power_characters(
    name: str, h: tuple[int | F, ...]
) -> None:
    system = lie_type(name)
    base = [w for w, m in system.character(h).items() for _ in range(m)]
    for exterior in (True, False):
        choose = combinations if exterior else combinations_with_replacement
        power = system.exterior_power if exterior else system.symmetric_power
        expected: Counter[Weight] = Counter(
            tuple(a + b + c for a, b, c in zip(u, v, w, strict=True))
            for u, v, w in choose(base, 3)
        )
        actual: Counter[Weight] = Counter()
        for highest, m in power(h, 3).items():
            for weight, n in system.character(highest).items():
                actual[weight] += m * n
        assert actual == expected


def test_rank_one_strings_preserve_parities_charges_and_error_checks() -> None:
    t = lie_type("A1+U1+U1")
    expected = {
        RationalVector((n, F(c, 3), F(1, 7))): m
        for n, c, m in ((6, 1, 2), (5, 1, 3), (5, -2, 4), (1, -2, 1), (0, 1, 3))
    }
    full: Character = {}
    for highest, m in expected.items():
        for w, n in t.character(highest).items():
            full[w] = full.get(w, 0) + n * m
    assert list(t.decompose(full).items()) == list(expected.items())
    for v in (0, 1, -1):
        bad = dict(full)
        bad[RationalVector((4, F(1, 3), F(1, 7)))] = v
        with pytest.raises(aa.EasyError, match="character"):
            t.decompose(bad)


def test_signed_wide_tower_coordinates_are_exact_fractions() -> None:
    rng = Random(20261220)
    n = 64
    a, b = (
        tuple(rng.randint(-(1 << 1024), 1 << 1024) for _ in range(n)) for _ in range(2)
    )
    expected = [0] * n
    for i, j in product(range(n), repeat=2):
        expected[i ^ j] += ca._basis_sign(i, j) * a[i] * b[j]
    value = ca.cayley_dickson_product(a, b)
    assert value == tuple(expected)
    assert all(type(x) is F and x.denominator == 1 for x in value)


def test_short_monomial_path_handles_scales_zero_and_branching() -> None:
    for stop in (None, {"x": F(2, 5)}, {"x": F(-1, 3), "y": F(2, 7)}):
        cells = {("x", "x"): {"y": F(-2, 3)}}
        if stop is not None:
            cells["y", "x"] = stop
        a = aa.algebra(("x", "y"), cells, unit=None)
        x = a(F(-3, 7), 0)
        ref = a.multiplication("reference")
        expected = x
        for degree in range(2, 11):
            expected = ref(expected, x)
            assert x**degree == expected


def test_same_carrier_shape_does_not_share_congruence_results() -> None:
    core = CensusSpecCore.create(carrier_size=4, arity=3, corpus_name="two-tables")
    triples = tuple(product(range(4), repeat=3))
    addition = tuple(sum(t) % 4 for t in triples)
    projection = tuple(t[0] for t in triples)
    first = analyze_finite_subobjects(core, addition)
    second = analyze_finite_subobjects(core, projection)
    assert len(first.congruences) == 3
    assert len(second.congruences) == len(second.substructures) == 15
    assert first.semantic_hash != second.semantic_hash
    assert first.compatibility_pairs_checked == second.compatibility_pairs_checked
    assert analyze_finite_subobjects(core, addition) == first
    # This larger layout is streamed. All partitions preserve a projection.
    larger = CensusSpecCore.create(carrier_size=7, arity=2, corpus_name="streamed")
    result = analyze_finite_subobjects(larger, tuple(i // 7 for i in range(49)))
    assert len(result.congruences) == result.partition_candidates_examined == 877


@pytest.mark.parametrize("changed", [None, 0, 1])
def test_albert_operator_commutator_checks_both_trace_adjoints(
    changed: int | None,
) -> None:
    weights = tuple(1 if i in (0, 17, 26) else 2 for i in range(27))
    # Symmetric matrices divided by D on the left are self-adjoint for D.
    matrices = [
        [
            [F((i + j + k) ** 2 + (i * j) % 7, (k + 1) * weights[i]) for j in range(27)]
            for i in range(27)
        ]
        for k in (1, 2)
    ]
    if changed is not None:
        matrices[changed][26][25] += F(1, 7)
    a, b = matrices
    direct = tuple(
        tuple(
            sum((a[i][k] * b[k][j] - b[i][k] * a[k][j] for k in range(27)), F())
            for j in range(27)
        )
        for i in range(27)
    )
    got = ex.matrix_commutator(a, b)
    assert got == direct
    assert all(type(value) is F for row in got for value in row)
    assert any(value for row in got for value in row)
    assert all(
        weights[i] * got[i][j] == -weights[j] * got[j][i]
        for i, j in product(range(27), repeat=2)
    ) == (changed is None)
