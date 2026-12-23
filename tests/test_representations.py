"""Explicit matrices, invariant tensors and Chevalley bases."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

import anyalgebra.lie_structure as ls
import anyalgebra.representations as ar
from anyalgebra.easy import EasyError
from anyalgebra.weights import lie_type


@pytest.mark.parametrize(
    ("name", "highest", "dimension"),
    [
        ("A1", (3,), 4),
        ("A2", (1, 1), 8),
        ("B3", (0, 0, 1), 8),
        ("C3", (0, 1, 0), 14),
        ("G2", (1, 0), 7),
        ("G2", (1, 1), 64),
        ("F4", (0, 0, 0, 1), 26),
        ("D5", (0, 0, 0, 0, 1), 16),
        ("E6", (1, 0, 0, 0, 0, 0), 27),
        ("E6", (0, 1, 0, 0, 0, 0), 78),
        ("E7", (0, 0, 0, 0, 0, 0, 1), 56),
        ("A2+A1", (1, 1, 2), 24),
    ],
)
def test_the_matrices_satisfy_the_relations(
    name: str, highest: tuple[int, ...], dimension: int
) -> None:
    module = ar.irrep(name, highest)
    assert module.dimension == dimension == module.type.dimension(highest)
    assert module.relations_hold()
    assert all(not h.trace() for h in module.h)
    counts: dict[tuple[Fraction, ...], int] = {}
    for weight in module.weights:
        key = tuple(Fraction(value) for value in weight)
        counts[key] = counts.get(key, 0) + 1
    assert counts == {tuple(w): m for w, m in module.type.character(highest).items()}


def act(operator: ar.Operator, vector: list[Fraction]) -> list[Fraction]:
    image = operator({k: v for k, v in enumerate(vector) if v})
    return [image.get(k, Fraction(0)) for k in range(operator.size)]


def random_vector(size: int, seed: int) -> list[Fraction]:
    rng = random.Random(seed)
    return [Fraction(rng.randint(-3, 3)) for _ in range(size)]


def test_the_cubic_of_the_27_is_invariant() -> None:
    module = ar.irrep("E6", (1, 0, 0, 0, 0, 0))
    (cubic,) = module.symmetric_invariants(3)
    assert len(cubic.terms) == 45
    assert set(cubic.terms.values()) == {1, -1}
    assert module.form is None
    assert module.symmetric_invariants(2) == ()
    # exp(e) of a nilpotent root vector is a group element: it preserves the
    # cubic exactly, for every vector.
    x = random_vector(27, 1)
    value = cubic(x)
    assert value
    for operator in (*module.e, *module.f):
        step, moved, factor = x, list(x), 1
        for power in range(1, 4):
            step = act(operator, step)
            factor *= power
            moved = [a + b / factor for a, b in zip(moved, step, strict=True)]
        assert moved != x
        assert cubic(moved) == value


def test_the_symplectic_form_and_the_quartic_of_the_56() -> None:
    module = ar.irrep("E7", (0, 0, 0, 0, 0, 0, 1))
    assert module.form is not None
    assert (module.form.kind, len(module.form.terms)) == ("antisymmetric", 28)
    x, y = random_vector(56, 2), random_vector(56, 3)
    assert module.form(x, y) == -module.form(y, x)
    for operator in (*module.e, *module.f):
        assert module.form(act(operator, x), y) == -module.form(x, act(operator, y))


@pytest.mark.slow
def test_the_quartic_of_the_56() -> None:
    module = ar.irrep("E7", (0, 0, 0, 0, 0, 0, 1))
    (quartic,) = module.symmetric_invariants(4)
    assert len(quartic.terms) == 1036


def test_the_forms_of_g2() -> None:
    module = ar.irrep("G2", (1, 0))
    assert module.form is not None and module.form.kind == "symmetric"
    assert len(module.antisymmetric_invariants(3)) == 1
    assert len(module.antisymmetric_invariants(4)) == 1
    assert module.antisymmetric_invariants(2) == ()
    three = module.antisymmetric_invariants(3)[0]
    x, y, z = (random_vector(7, seed) for seed in (4, 5, 6))
    assert three(x, y, z) == -three(y, x, z) == three(y, z, x)


def test_the_couplings_of_su5() -> None:
    five = ar.irrep("A4", (1, 0, 0, 0))
    dual = ar.irrep("A4", (0, 0, 0, 1))
    ten = ar.irrep("A4", (0, 1, 0, 0))
    (up,) = ar.invariant_tensors(ten, ten, five)
    (down,) = ar.invariant_tensors(ten, dual, dual)
    assert (len(up.terms), len(down.terms)) == (30, 20)
    assert ar.invariant_tensors(five, five, five) == ()
    x, y, z = random_vector(10, 7), random_vector(10, 8), random_vector(5, 9)
    assert up(x, y, z) == up(y, x, z) != 0
    e, g = ten.e[1], five.e[1]
    assert up(act(e, x), y, z) + up(x, act(e, y), z) + up(x, y, act(g, z)) == 0


def test_charges_must_cancel() -> None:
    first, second = ar.irrep("A1+U1", (1, 1)), ar.irrep("A1+U1", (1, -1))
    assert ar.invariant_tensors(first, first) == ()
    assert len(ar.invariant_tensors(first, second)) == 1
    assert first.symmetric_invariants(2) == ()


def test_invariants_print_and_check_their_arguments() -> None:
    module = ar.irrep("A1", (1,))
    form = module.form
    assert form is not None
    assert form.show() == "x0^x1"
    assert repr(form) == "Invariant(antisymmetric, degree=2, terms=1)"
    assert repr(module) == "Module(A1, (1), dimension=2)"
    with pytest.raises(EasyError, match="right length"):
        form([1, 0])
    with pytest.raises(EasyError, match="positive integer"):
        module.symmetric_invariants(0)
    with pytest.raises(EasyError, match="at least one"):
        ar.invariant_tensors()
    with pytest.raises(EasyError, match="different algebras"):
        ar.invariant_tensors(module, ar.irrep("A2", (1, 0)))
    cubic = ar.irrep("E6", (1, 0, 0, 0, 0, 0)).symmetric_invariants(3)[0]
    assert cubic.show(2).endswith("(43 more terms)")


def test_diagram_automorphisms() -> None:
    module = ar.irrep("A3", (0, 1, 0))
    twist = module.twist((2, 1, 0))
    for i, image in enumerate((2, 1, 0)):
        assert twist @ module.f[i] == module.f[image] @ twist
        assert twist @ module.e[i] == module.e[image] @ twist
    # The sum of the twisted trace and the trace is twice the fixed space.
    assert twist.trace() == 4
    with pytest.raises(EasyError, match="moves the highest weight"):
        ar.irrep("A3", (1, 0, 0)).twist((2, 1, 0))
    with pytest.raises(EasyError, match="not a diagram automorphism"):
        module.twist((1, 0, 2))


@pytest.mark.parametrize(
    ("name", "form"),
    [
        ("A3", "sl(4,R)"),
        ("B3", "so(4,3)"),
        ("C4", "sp(8,R)"),
        ("D4", "so(4,4)"),
        ("G2", "g2(2)"),
        ("F4", "f4(4)"),
        ("E6", "e6(6)"),
    ],
)
def test_split_algebras(name: str, form: str) -> None:
    g = ar.split_algebra(name)
    assert ls.identify(g) == f"{name}, real form {form}"
    size = g.dimension
    values = {
        value for i in range(size) for j in range(i) for value in g.basis_bracket(i, j)
    }
    assert all(value.denominator == 1 for value in values)
    if size < 60:
        assert g.jacobi_holds()


@pytest.mark.slow
@pytest.mark.parametrize(("name", "form"), [("E7", "e7(7)"), ("E8", "e8(8)")])
def test_large_split_algebras(name: str, form: str) -> None:
    assert ls.identify(ar.split_algebra(name)) == f"{name}, real form {form}"


def test_chevalley_constants() -> None:
    basis = ar.chevalley_basis("G", 2)
    # |N| is p + 1, where p counts the steps down the root string.
    for a in basis.roots:
        for b in basis.roots:
            total = tuple(x + y for x, y in zip(a, b, strict=True))
            if total not in basis.index:
                assert basis.constant(a, b) == 0
                continue
            steps = 0
            while (
                tuple(y - (steps + 1) * x for x, y in zip(a, b, strict=True))
                in basis.index
            ):
                steps += 1
            assert abs(basis.constant(a, b)) == steps + 1
    assert ar.chevalley_basis("G", 2) is basis


def test_sums_have_no_split_algebra_here() -> None:
    with pytest.raises(EasyError, match="one simple type"):
        ar.split_algebra("A1+A1")
    assert lie_type("A1+A1").rank == 2
