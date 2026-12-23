"""Exact univariate polynomials, over a prime field and over the rationals.

A polynomial is a list of coefficients, constant term first, without trailing
zeros; the zero polynomial is the empty list.  The rational functions use a
prime field only to find candidates.  Every root and every factor they return
has been checked by exact division over the rationals.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import combinations, count, pairwise
from math import comb, gcd, isqrt, lcm

Poly = list[int]

# Mersenne primes, then primes just below 2**61.
PRIMES = (2**61 - 1, 2**89 - 1, 2**107 - 1, 2**127 - 1, 2**521 - 1)


# --- a prime field -----------------------------------------------------------


def trim(a: Poly) -> Poly:
    """Drop trailing zeros in place."""
    while a and not a[-1]:
        a.pop()
    return a


def multiply(a: Sequence[int], b: Sequence[int], p: int) -> Poly:
    """Return the product modulo ``p``."""
    if not a or not b:
        return []
    total = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b, i):
                total[j] += x * y
    return trim([value % p for value in total])


def divide(a: Sequence[int], b: Sequence[int], p: int) -> tuple[Poly, Poly]:
    """Return quotient and remainder modulo ``p``; ``b`` has a unit leading term."""
    rest = [value % p for value in a]
    size = len(b) - 1
    if len(rest) <= size:
        return [], trim(rest)
    inverse = pow(b[-1], -1, p)
    quotient = [0] * (len(rest) - size)
    for shift in range(len(rest) - size - 1, -1, -1):
        factor = rest[shift + size] * inverse % p
        if factor:
            quotient[shift] = factor
            for k, value in enumerate(b, shift):
                rest[k] = (rest[k] - factor * value) % p
    return trim(quotient), trim(rest[:size])


def subtract(a: Sequence[int], b: Sequence[int], p: int) -> Poly:
    """Return the difference modulo ``p``."""
    size = max(len(a), len(b))
    return trim(
        [
            ((a[k] if k < len(a) else 0) - (b[k] if k < len(b) else 0)) % p
            for k in range(size)
        ]
    )


def monic(a: Sequence[int], p: int) -> Poly:
    """Return the monic multiple modulo ``p``."""
    if not a:
        return []
    inverse = pow(a[-1], -1, p)
    return [value * inverse % p for value in a]


def common_divisor(a: Sequence[int], b: Sequence[int], p: int) -> Poly:
    """Return the monic greatest common divisor modulo ``p``."""
    first, second = trim([v % p for v in a]), trim([v % p for v in b])
    while second:
        first, second = second, divide(first, second, p)[1]
    return monic(first, p)


def invert(a: Sequence[int], modulus: Sequence[int], p: int) -> Poly | None:
    """Return the inverse of ``a`` modulo a polynomial, or None if there is none."""
    r0, r1 = list(modulus), divide(a, modulus, p)[1]
    s0: Poly = []
    s1: Poly = [1]
    while r1:
        q, rest = divide(r0, r1, p)
        r0, r1 = r1, rest
        s0, s1 = s1, subtract(s0, multiply(q, s1, p), p)
    if len(r0) != 1:
        return None
    scale = pow(r0[0], -1, p)
    return divide([value * scale % p for value in s0], modulus, p)[1]


def derivative(a: Sequence[int], p: int) -> Poly:
    """Return the derivative modulo ``p``."""
    return trim([k * value % p for k, value in enumerate(a)][1:])


def power(a: Sequence[int], exponent: int, modulus: Sequence[int], p: int) -> Poly:
    """Return ``a ** exponent`` modulo a polynomial."""
    result: Poly = divide([1], modulus, p)[1]
    base = divide(a, modulus, p)[1]
    while exponent:
        if exponent & 1:
            result = divide(multiply(result, base, p), modulus, p)[1]
        exponent >>= 1
        if exponent:
            base = divide(multiply(base, base, p), modulus, p)[1]
    return result


def power_sums(a: Sequence[int], length: int, p: int) -> list[int]:
    """Return the sums of the ``k``-th powers of the roots, for ``k < length``."""
    size = len(a) - 1
    sums = [size % p]
    for k in range(1, length):
        total = -k * a[size - k] if k <= size else 0
        for i in range(1, min(k, size + 1)):
            total -= a[size - i] * sums[k - i]
        sums.append(total % p)
    return sums


def recurrence(sequence: Sequence[int], p: int) -> Poly:
    """Return the monic minimal polynomial of a linear recurrence (Berlekamp-Massey).

    The sequence must be at least twice as long as the degree of the answer.
    """
    current: Poly = [1]
    previous: Poly = [1]
    length, gap, last = 0, 1, 1
    for n, value in enumerate(sequence):
        error = value
        for i in range(1, min(length, len(current) - 1) + 1):
            error += current[i] * sequence[n - i]
        error %= p
        if not error:
            gap += 1
            continue
        factor = error * pow(last, -1, p) % p
        kept = current
        updated = current + [0] * max(0, len(previous) + gap - len(current))
        for i, entry in enumerate(previous, gap):
            updated[i] = (updated[i] - factor * entry) % p
        current = updated
        if 2 * length <= n:
            length, previous, last, gap = n + 1 - length, kept, error, 1
        else:
            gap += 1
    current += [0] * (length + 1 - len(current))
    return list(reversed(current[: length + 1]))


def _split(a: Poly, degree: int, p: int, rng: random.Random) -> list[Poly]:
    """Split a product of distinct irreducible factors of one degree."""
    size = len(a) - 1
    if size == degree:
        return [a]
    while True:
        trial = trim([rng.randrange(p) for _ in range(size)])
        found = common_divisor(a, trial, p)
        if len(found) < 2:
            raised = power(trial, (p**degree - 1) // 2, a, p)
            found = common_divisor(a, subtract(raised, [1], p), p)
        if 1 < len(found) <= size:
            other = divide(a, found, p)[0]
            return [
                *_split(found, degree, p, rng),
                *_split(monic(other, p), degree, p, rng),
            ]


def factor_modulo(a: Sequence[int], p: int, *, only_roots: bool = False) -> list[Poly]:
    """Return the monic irreducible factors of a squarefree polynomial modulo ``p``."""
    rng = random.Random(len(a))
    rest = monic(trim([v % p for v in a]), p)
    found: list[Poly] = []
    raised: Poly = [0, 1]
    for degree in count(1):
        if len(rest) - 1 < 2 * degree:
            if len(rest) > 1 and (len(rest) == 2 or not only_roots):
                found.append(rest)
            return found
        raised = power(raised, p, rest, p)
        part = common_divisor(rest, subtract(raised, [0, 1], p), p)
        if len(part) > 1:
            found += _split(part, degree, p, rng)
            rest = divide(rest, part, p)[0]
            if len(rest) > 1:
                raised = divide(raised, rest, p)[1]
        if only_roots:
            return found
    raise AssertionError  # pragma: no cover - the loop above always returns


# --- the rationals -----------------------------------------------------------


def primitive(a: Sequence[int | Fraction]) -> Poly:
    """Return the primitive integer multiple with a positive leading term."""
    scale = lcm(*(Fraction(value).denominator for value in a)) if a else 1
    values = trim([int(value * scale) for value in a])
    if not values:
        return []
    content = gcd(*values) * (1 if values[-1] > 0 else -1)
    return [value // content for value in values]


def _exact_quotient(a: Poly, b: Poly) -> Poly | None:
    """Return ``a / b`` over the integers, or None if ``b`` does not divide ``a``."""
    rest = list(a)
    size = len(b) - 1
    if len(rest) <= size:
        return None
    quotient = [0] * (len(rest) - size)
    for shift in range(len(quotient) - 1, -1, -1):
        factor, remainder = divmod(rest[shift + size], b[-1])
        if remainder:
            return None
        quotient[shift] = factor
        if factor:
            for k, value in enumerate(b, shift):
                rest[k] -= factor * value
    return None if any(rest) else quotient


def _rational_remainder(a: Sequence[Fraction], b: Sequence[Fraction]) -> list[Fraction]:
    rest = list(a)
    while len(rest) >= len(b):
        factor = rest[-1] / b[-1]
        shift = len(rest) - len(b)
        for k, value in enumerate(b, shift):
            rest[k] -= factor * value
        rest.pop()
        while rest and not rest[-1]:
            rest.pop()
    return rest


def squarefree_part(a: Sequence[int | Fraction]) -> Poly:
    """Return the primitive polynomial with the same roots, each of them simple."""
    poly = primitive(a)
    if len(poly) < 3:
        return poly
    first = [Fraction(v) for v in poly]
    second = [k * value for k, value in enumerate(first)][1:]
    while second:
        first, second = second, _rational_remainder(first, second)
        if second:
            second = [Fraction(v) for v in primitive(second)]
    found = _exact_quotient(poly, primitive(first))
    assert found is not None
    return found


def _good_prime(poly: Poly) -> int:
    for p in PRIMES:
        if poly[-1] % p and len(common_divisor(poly, derivative(poly, p), p)) == 1:
            return p
    raise ArithmeticError("no prime keeps the polynomial squarefree")


def rational_roots(a: Sequence[int | Fraction]) -> list[Fraction]:
    """Return the distinct rational roots, in increasing order.

    A root modulo a large prime is lifted by Newton's method until its
    numerator and denominator, which divide the outer coefficients, are
    determined.  It is kept only if the polynomial vanishes there exactly.
    """
    poly = squarefree_part(a)
    if len(poly) < 2:
        return []
    p = _good_prime(poly)
    slope = [k * value for k, value in enumerate(poly)][1:]
    bound = max(abs(poly[-1]), max(abs(v) for v in poly))
    found = []
    for factor in factor_modulo(poly, p, only_roots=True):
        root, modulus = -factor[0] % p, p
        while modulus <= 2 * bound * bound:
            modulus *= modulus
            value = _evaluate(poly, root, modulus)
            root = (
                root - value * pow(_evaluate(slope, root, modulus), -1, modulus)
            ) % (modulus)
        # poly[-1] * root is an integer no larger than the bound.
        numerator = root * poly[-1] % modulus
        if numerator > modulus // 2:
            numerator -= modulus
        candidate = Fraction(numerator, poly[-1])
        if not evaluate(poly, candidate):
            found.append(candidate)
    return sorted(found)


def _evaluate(a: Sequence[int], x: int, modulus: int) -> int:
    total = 0
    for value in reversed(a):
        total = (total * x + value) % modulus
    return total


def evaluate(a: Sequence[int | Fraction], x: int | Fraction) -> Fraction:
    """Return the value at a rational point."""
    total = Fraction(0)
    for value in reversed(a):
        total = total * x + value
    return total


def _lift(
    poly: Poly, factors: list[Poly], p: int, target: int
) -> tuple[list[Poly], int]:
    """Lift monic coprime factors of ``poly / lead`` from ``p`` to a higher power."""
    # One factor against the product of the others, then linear lifting.
    cofactors = []
    for index in range(len(factors)):
        product: Poly = [1]
        for other, factor in enumerate(factors):
            if other != index:
                product = multiply(product, factor, p)
        inverse = invert(product, factors[index], p)
        assert inverse is not None
        cofactors.append(inverse)
    lifted = [list(factor) for factor in factors]
    modulus = p
    while modulus < target:
        following = modulus * p
        product = [poly[-1] % following]
        for factor in lifted:
            product = multiply(product, factor, following)
        error = subtract(poly, product, following)
        scale = pow(poly[-1], -1, p)
        part = trim([value // modulus * scale % p for value in error])
        for index, factor in enumerate(factors):
            step = divide(multiply(part, cofactors[index], p), factor, p)[1]
            for k, value in enumerate(step):
                lifted[index][k] += modulus * value
        modulus = following
    return lifted, modulus


def factor_rational(a: Sequence[int | Fraction]) -> list[Poly]:
    """Return the primitive irreducible factors over ``Q`` of a squarefree polynomial.

    This is Zassenhaus' method.  The subset search is exponential in the
    number of factors modulo a prime, so it is meant for small degrees.
    """
    rest = primitive(a)
    if len(rest) < 3:
        return [rest] if len(rest) == 2 else []
    p = _good_prime(rest)
    factors = factor_modulo(rest, p)
    if len(factors) == 1:
        return [rest]
    size = len(rest) - 1
    norm = isqrt(sum(value * value for value in rest)) + 1
    bound = 2 * abs(rest[-1]) * comb(size, size // 2) * norm + 1
    lifted, modulus = _lift(rest, factors, p, bound)
    found = []
    amount = 1
    while 2 * amount <= len(lifted):
        for chosen in combinations(range(len(lifted)), amount):
            product: Poly = [rest[-1] % modulus]
            for index in chosen:
                product = multiply(product, lifted[index], modulus)
            candidate = primitive(
                [v - modulus if v > modulus // 2 else v for v in product]
            )
            quotient = _exact_quotient(rest, candidate)
            if quotient is not None:
                found.append(candidate)
                rest = quotient
                lifted = [f for k, f in enumerate(lifted) if k not in chosen]
                break
        else:
            amount += 1
    if len(rest) > 1:
        found.append(primitive(rest))
    return sorted(found, key=lambda poly: (len(poly), poly))


# --- real roots --------------------------------------------------------------


def _sturm(poly: Sequence[int | Fraction]) -> list[list[Fraction]]:
    first = [Fraction(value) for value in poly]
    chain = [first, [k * value for k, value in enumerate(first)][1:]]
    while len(chain[-1]) > 1:
        rest = _rational_remainder(chain[-2], chain[-1])
        if not rest:
            break
        size = abs(rest[-1])
        chain.append([-value / size for value in rest])
    return chain


def _variations(chain: Sequence[Sequence[Fraction]], x: Fraction) -> int:
    signs = [value > 0 for value in (evaluate(poly, x) for poly in chain) if value]
    return sum(a != b for a, b in pairwise(signs))


def real_root_intervals(
    a: Sequence[int | Fraction],
) -> Iterator[tuple[Fraction, Fraction]]:
    """Yield disjoint rational intervals, one around each real root, in order.

    The polynomial must be squarefree.  No interval endpoint is a root.
    """
    if len(a) < 2:
        return
    chain = _sturm(a)
    size = 2 + max(abs(Fraction(value) / a[-1]) for value in a[:-1])
    pending = [(-size, size)]
    while pending:
        low, high = pending.pop()
        inside = _variations(chain, low) - _variations(chain, high)
        if inside == 1:
            yield low, high
        elif inside > 1:
            middle = next(
                point
                for k in count(2)
                if evaluate(a, point := low + (high - low) * Fraction(k // 2, k))
            )
            pending += [(middle, high), (low, middle)]
