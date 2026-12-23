"""Exact polynomials with rational coefficients."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import pytest

from anyalgebra.polynomials import Polynomial, symbols


def test_arithmetic_and_printing() -> None:
    a, b = symbols("a, b")
    assert str((a + b) ** 2 - (a - b) ** 2) == "4*a*b"
    assert str((a + b) ** 2) == "a^2 + 2*a*b + b^2"
    assert str(a * a / 2 - b + 1) == "1/2*a^2 - b + 1"
    assert str(-a + Fraction(3, 2)) == "-a + 3/2" and str(Polynomial()) == "0"
    assert str(1 - a) == "-a + 1" and str(2 * a) == "2*a" and a + 0 == a
    assert repr(a * b) == "Polynomial(a*b)" and a**0 == 1
    assert (a - a) == 0 and not (a - a) and bool(a)
    assert a * b == b * a and hash(a * b) == hash(b * a) and a != b
    assert (a == "a") is False


def test_facts_and_substitution() -> None:
    a, b = symbols("a b")
    p = a**2 * b + 3 * a - 5
    assert p.variables == ("a", "b") and p.degree == 3
    assert Polynomial().degree == -1 and Polynomial.constant(7).is_constant
    assert p.subs(a=2) == 4 * b + 1 and p.subs({"a": 2}, b=1).as_fraction() == 5
    assert p.subs(a=b) == b**3 + 3 * b - 5
    assert Polynomial().as_fraction() == 0


def test_rejections() -> None:
    (a,) = symbols("a")
    with pytest.raises(ValueError, match="not a constant"):
        a.as_fraction()
    with pytest.raises(ValueError, match="valid symbol"):
        Polynomial.symbol("2a")
    with pytest.raises(TypeError, match="cannot substitute"):
        a.subs(a="x")
    wrong: tuple[Callable[[], object], ...] = (
        lambda: a + "x",
        lambda: a - 1.5,
        lambda: "x" - a,
        lambda: a * 0.5,
        lambda: a / 0,
        lambda: a / a,
        lambda: a**-1,
        lambda: a**0.5,
    )
    for call in wrong:
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("width", (1, 2, 3, 4, 5, 8, 17))
def test_signed_digits_straddling_zero_and_both_bounds(width: int) -> None:
    from anyalgebra._packed import pack, unpack

    base = 256**width
    limit = base // 2 - 1
    for digits in ((-1, 0, limit, -limit), (-limit, -limit, 0, 1, limit)):
        expected = sum(v * base**i for i, v in enumerate(digits))
        assert pack(digits, width) == expected
        assert tuple(unpack(expected, len(digits), width)) == digits
        # Shifting by one slot rotates a cyclic product.
        assert tuple(unpack(base * expected, len(digits), width, cyclic=True)) == (
            digits[-1],
            *digits[:-1],
        )


def test_signed_packing_matches_an_independent_convolution() -> None:
    def poly(a: list[Fraction]) -> Polynomial:
        return Polynomial({(("x", i),) if i else (): t for i, t in enumerate(a)})

    for n in (8, 9, 15, 16, 31):
        # Includes negative leading digits, coefficients close to byte
        # boundaries, holes, zeros from cancellation and different degrees.
        x = [Fraction((-1) ** i * 255, 3) for i in range(n)]
        y = [Fraction(-255, 7) for _ in range(n + 1)]
        limit = [Fraction(1023)] * n
        for a, b in (
            (limit, limit),
            ([-t for t in limit], limit),
            (x, y),
            (y, y),
            (x, x),
            ([-t for t in y], y),
            ([Fraction(), *x], y),
            (x, [Fraction(1, 2**101), Fraction(1, 3**71), *y]),
        ):
            z = [Fraction()] * (len(a) + len(b) - 1)
            for i, u in enumerate(a):
                for j, v in enumerate(b):
                    z[i + j] += u * v
            assert poly(a) * poly(b) == poly(z)


def test_sparse_and_multivariate_products_do_not_pack() -> None:
    a, b = symbols("a b")
    x = (a + 1) ** 8
    y = (b + 1) ** 8
    assert (x * y).subs(a=1, b=2) == 6**8
    sparse = Polynomial({(("a", 10**8),): Fraction(1)})
    assert (x * (x + sparse)).degree == 10**8 + 8
    assert ((a * b + 1) ** 8 * x).subs(a=2, b=4) == 27**8


def test_an_isolated_large_coefficient_does_not_require_giant_slots() -> None:
    (a,) = symbols("a")
    f = (1 + a) ** 8
    spike = 2**38000
    assert (f + spike) * f == f**2 + f * spike
