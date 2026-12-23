"""Exact polynomials in named symbols with rational coefficients.

A polynomial identity that holds here holds for every value of the symbols
in any commutative ring containing the rationals, so one symbolic calculation
replaces a check over all numerical coefficients::

    from anyalgebra.polynomials import symbols

    a, b = symbols("a b")
    print((a + b) ** 2 - (a - b) ** 2)  # 4*a*b

The class is deliberately small: addition, multiplication, powers,
substitution and printing.  It does not factor or divide.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from itertools import pairwise
from math import comb, prod
from typing import Final

from anyalgebra._denominators import clear, denominator, scaled
from anyalgebra._packed import pack, unpack

Monomial = tuple[tuple[str, int], ...]
Number = int | Fraction


def _dense_product(
    left: Mapping[Monomial, Fraction], right: Mapping[Monomial, Fraction]
) -> dict[Monomial, Fraction] | None:
    """Exact Kronecker substitution for dense univariate inputs.

    With B = 256**width, every signed convolution coefficient is strictly
    between -B/2 and B/2. Adding B/2 in each output slot therefore unpacks
    negative and positive coefficients without carries between slots.
    """
    name = None
    vectors = []
    for terms in (left, right):
        # The density guard below gives a hard upper bound on the degree.
        # Fill the slots directly, including any interior zero coefficients.
        values = [Fraction()] * (2 * len(terms))
        degree = 0
        for monomial, q in terms.items():
            if not monomial:
                values[0] = q
                continue
            if len(monomial) != 1:
                return None
            ((var, k),) = monomial
            if name is None:
                name = var
            if var != name or type(k) is not int or not 0 < k < len(values):
                return None
            values[k] = q
            if k > degree:
                degree = k
        vectors.append(values[: degree + 1])
    if name is None:
        return None
    pair = clear(vectors[0], vectors[1])
    if pair is None:
        return None
    x, y, divisor = pair
    bits = max(map(int.bit_length, x)) + max(map(int.bit_length, y))
    # At most L terms of magnitude < 2**bits. Reserve the sign bit even
    # when L is just below a power of two and the bound fills a byte.
    signed_bits = bits + (min(len(x), len(y)) - 1).bit_length() + 1
    width = (signed_bits + 7) // 8
    size = len(x) + len(y) - 1
    # A lone huge coefficient should not dictate thousands of padded slots.
    if width * size > 65536 and width * size > sum(t.bit_length() for t in x + y):
        return None

    coefficients = unpack(pack(x, width) * pack(y, width), size, width)
    return {
        (((name, k),) if k else ()): Fraction(v, divisor)
        for k, v in enumerate(coefficients)
        if v
    }


def _box(
    factors: tuple[tuple[Mapping[Monomial, Fraction], int], ...],
) -> dict[Monomial, Fraction] | None:
    """Return None for thin boxes, noncanonical monomials or excessive bit growth."""
    degrees: dict[str, int] = {}
    terms = []
    divisor = bound = 1
    for poly, e in factors:
        if type(e) is not int or not 1 <= e <= 256:
            return None
        if not poly:
            return {}
        d = denominator(poly.values())
        if d is None:
            return None
        maxima: dict[str, int] = {}
        current = []
        for monomial, q in poly.items():
            last = None
            for name, k in monomial:
                if (
                    type(name) is not str
                    or type(k) is not int
                    or k <= 0
                    or (last is not None and name <= last)
                ):
                    return None
                maxima[name] = max(maxima.get(name, 0), k)
                last = name
            current.append((monomial, scaled(q, d)))
        for name, k in maxima.items():
            degrees[name] = degrees.get(name, 0) + e * k
        norm = sum(abs(t) for _, t in current)
        if not norm or e * max(norm.bit_length(), d.bit_length()) > 8192:
            return None
        divisor *= d**e
        bound *= norm**e
        terms.append((current, e))
    # radices cover even the extreme degree of the full product. Only
    # perform box arithmetic when there is a reasonable chance of reuse.
    names = sorted(degrees)
    stride: dict[str, int] = {}
    size = 1
    for name in names:
        stride[name] = size
        size *= degrees[name] + 1
        if size > 32768:
            return None
    width = (bound.bit_length() + 1 + 7) // 8
    available = prod(comb(len(t) + e - 1, e) for t, e in terms)
    if width * size > 65536 or size > 8 * available:
        return None
    product = 1
    for current, e in terms:
        by_index = {sum(k * stride[name] for name, k in mon): v for mon, v in current}
        data = [0] * (max(by_index) + 1)
        for i, v in by_index.items():
            data[i] = v
        product *= pack(data, width) ** e
    result = {}
    for i, v in enumerate(unpack(product, size, width)):
        if v:
            key = tuple(
                (name, index)
                for name in names
                if (index := i // stride[name] % (degrees[name] + 1))
            )
            result[key] = Fraction(v, divisor)
    return result


def _times(left: Monomial, right: Monomial) -> Monomial:
    if len(left) <= 1 and len(right) <= 1:
        if not left or not right:
            return left or right
        (x, a), (y, b) = left[0], right[0]
        if x == y:
            return ((x, a + b),)
        return left + right if x < y else right + left
    powers = dict(left)
    for name, power in right:
        powers[name] = powers.get(name, 0) + power
    return tuple(sorted(powers.items()))


def _order(monomial: Monomial) -> tuple[int, tuple[tuple[str, int], ...]]:
    # Higher degree first, then alphabetical with higher powers first.
    return (
        -sum(power for _, power in monomial),
        tuple((name, -power) for name, power in monomial),
    )


class Polynomial:
    """An immutable polynomial with rational coefficients."""

    __slots__ = ("terms",)

    def __init__(self, terms: Mapping[Monomial, Fraction] | None = None) -> None:
        kept = {
            monomial: value if type(value) is Fraction else Fraction(value)
            for monomial, value in (terms or {}).items()
            if (value.numerator if type(value) is Fraction else value != 0)
        }
        self.terms: Final[dict[Monomial, Fraction]] = kept

    @classmethod
    def constant(cls, value: Number) -> Polynomial:
        """Return a number as a polynomial of degree zero."""
        return cls({(): Fraction(value)})

    @classmethod
    def symbol(cls, name: str) -> Polynomial:
        """Return one symbol as a polynomial."""
        if not name.isidentifier():
            raise ValueError(f"{name!r} is not a valid symbol name")
        return cls({((name, 1),): Fraction(1)})

    @classmethod
    def _coerce(cls, value: object) -> Polynomial | None:
        if isinstance(value, Polynomial):
            return value
        if type(value) is int or isinstance(value, Fraction):
            return cls.constant(value)
        return None

    # facts

    @property
    def variables(self) -> tuple[str, ...]:
        """Return the symbols that occur, in alphabetical order."""
        return tuple(sorted({name for monomial in self.terms for name, _ in monomial}))

    @property
    def degree(self) -> int:
        """Return the total degree; the zero polynomial has degree -1."""
        return max(
            (sum(power for _, power in monomial) for monomial in self.terms),
            default=-1,
        )

    @property
    def is_constant(self) -> bool:
        """Say whether no symbol occurs."""
        return all(monomial == () for monomial in self.terms)

    def as_fraction(self) -> Fraction:
        """Return a constant polynomial as a number."""
        if not self.is_constant:
            raise ValueError(f"{self} is not a constant")
        return self.terms.get((), Fraction(0))

    # arithmetic

    def __add__(self, other: object) -> Polynomial:
        right = self._coerce(other)
        if right is None:
            return NotImplemented
        total = dict(self.terms)
        for monomial, value in right.terms.items():
            total[monomial] = total[monomial] + value if monomial in total else value
        return Polynomial(total)

    __radd__ = __add__

    def __neg__(self) -> Polynomial:
        return Polynomial({monomial: -value for monomial, value in self.terms.items()})

    def __sub__(self, other: object) -> Polynomial:
        right = self._coerce(other)
        if right is None:
            return NotImplemented
        return self + (-right)

    def __rsub__(self, other: object) -> Polynomial:
        left = self._coerce(other)
        if left is None:
            return NotImplemented
        return left + (-self)

    def __mul__(self, other: object) -> Polynomial:
        right = self._coerce(other)
        if right is None:
            return NotImplemented
        return Polynomial(self._product_terms(right))

    def _product_terms(self, right: Polynomial) -> dict[Monomial, Fraction]:
        """Return a fresh accumulator, including possible cancelling terms."""
        if min(len(self.terms), len(right.terms)) >= 8:
            dense = _dense_product(self.terms, right.terms)
            if dense is not None:
                return dense
            if len(self.terms) * len(right.terms) >= 96:
                box = _box(((self.terms, 1), (right.terms, 1)))
                if box is not None:
                    return box
        total: dict[Monomial, Fraction] = {}
        for first, a in self.terms.items():
            for second, b in right.terms.items():
                monomial = _times(first, second)
                if a.numerator == a.denominator:
                    value = b
                elif b.numerator == b.denominator:
                    value = a
                else:
                    value = a * b
                total[monomial] = (
                    total[monomial] + value if monomial in total else value
                )
        return total

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Polynomial:
        if not (type(other) is int or isinstance(other, Fraction)) or other == 0:
            return NotImplemented
        return self * (Fraction(1) / other)

    def __pow__(self, exponent: object) -> Polynomial:
        if type(exponent) is not int or exponent < 0:
            return NotImplemented
        if not exponent:
            return Polynomial.constant(1)
        if not self.terms or exponent == 1:
            return Polynomial(self.terms)
        if len(self.terms) == 1:
            monomial, q = next(iter(self.terms.items()))
            if all(type(k) is int and k > 0 for _, k in monomial) and all(
                a[0] < b[0] for a, b in pairwise(monomial)
            ):
                return Polynomial(
                    {tuple((name, k * exponent) for name, k in monomial): q**exponent}
                )
        if exponent >= 4:
            packed = _box(((self.terms, exponent),))
            if packed is not None:
                return Polynomial(packed)
        # Commutative polynomials can be squared. On thin multivariate
        # supports, multiplying by a short base avoids two dense intermediates.
        result = self
        if exponent >= 4 and len(self.variables) == 1:
            for bit in bin(exponent)[3:]:
                result = result * result
                if bit == "1":
                    result = result * self
        else:
            for _ in range(exponent - 1):
                result = result * self
        return result

    def subs(
        self, values: Mapping[str, object] | None = None, **named: object
    ) -> Polynomial:
        """Replace symbols by numbers or polynomials."""
        chosen = {**(values or {}), **named}
        total = Polynomial()
        for monomial, value in self.terms.items():
            term = Polynomial.constant(value)
            for name, power in monomial:
                if name in chosen:
                    factor = self._coerce(chosen[name])
                    if factor is None:
                        raise TypeError(
                            f"cannot substitute {chosen[name]!r} for {name}"
                        )
                else:
                    factor = Polynomial.symbol(name)
                term = term * factor**power
            total = total + term
        return total

    # comparison and printing

    def __eq__(self, other: object) -> bool:
        right = self._coerce(other)
        if right is None:
            return NotImplemented
        return self.terms == right.terms

    def __hash__(self) -> int:
        return hash(frozenset(self.terms.items()))

    def __bool__(self) -> bool:
        return bool(self.terms)

    def _parts(self) -> list[tuple[bool, str]]:
        parts: list[tuple[bool, str]] = []
        for monomial in sorted(self.terms, key=_order):
            value = self.terms[monomial]
            size = abs(value)
            number = (
                str(size.numerator)
                if size.denominator == 1
                else f"{size.numerator}/{size.denominator}"
            )
            names = "*".join(
                name if power == 1 else f"{name}^{power}" for name, power in monomial
            )
            if not names:
                body = number
            elif size == 1:
                body = names
            else:
                body = f"{number}*{names}"
            parts.append((value < 0, body))
        return parts

    def __str__(self) -> str:
        parts = self._parts()
        if not parts:
            return "0"
        text = ("-" if parts[0][0] else "") + parts[0][1]
        return text + "".join(
            (" - " if negative else " + ") + body for negative, body in parts[1:]
        )

    def __repr__(self) -> str:
        return f"Polynomial({self})"


def symbols(names: str) -> tuple[Polynomial, ...]:
    """Return one polynomial per name in a space- or comma-separated list."""
    return tuple(Polynomial.symbol(name) for name in names.replace(",", " ").split())
