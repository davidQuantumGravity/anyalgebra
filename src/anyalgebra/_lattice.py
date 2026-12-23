"""Integer Dynkin labels, rational charges and power operations on highest weights."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from functools import cached_property
from math import lcm, prod
from operator import add
from typing import TYPE_CHECKING

from anyalgebra._denominators import denominator, scaled
from anyalgebra.lie import RationalVector

if TYPE_CHECKING:
    from anyalgebra.weights import Character, LieType, Number, Weight

Labels = tuple[int, ...]
Form = tuple[tuple[int, int], ...]
Multiplicities = dict[Labels, int]


def terms(row: Sequence[Number]) -> Form:
    if any(v.denominator != 1 for v in row):
        raise ArithmeticError("projection or root scaling was not exact")
    return tuple((i, int(v)) for i, v in enumerate(row) if v)


def dot(weights: Sequence[int], form: Form) -> int:
    total = 0
    for i, c in form:
        total += weights[i] * c
    return total


def exact_div(a: int, b: int) -> int:
    c, r = divmod(a, b)
    if r:
        raise ArithmeticError("unexpected nonintegral multiplicity")
    return c


class Lattice:
    """Separate integral Dynkin labels from invariant, possibly rational charges."""

    def __init__(self, system: LieType) -> None:
        self.system = system
        self.r = system.semisimple_rank
        self.reflections = tuple(terms(row) for row in system.cartan)
        self.cache: dict[Labels, Multiplicities] = {}
        self._orbits: dict[Labels, tuple[Labels, ...]] = {}
        self._ray_factors: dict[int, tuple[Form, int]] = {}

    @cached_property
    def lengths(self) -> Labels:
        # Scale the inner product globally. In Weyl's dimension formula the
        # scale cancels, so dimension calls never need the inverse Cartan matrix.
        lengths = self.system.lengths
        d = lcm(*(q.denominator for q in lengths))
        return tuple(scaled(q, d) for q in lengths)

    @cached_property
    def roots(self) -> tuple[tuple[Form, Labels], ...]:
        return tuple(
            (
                tuple((i, c * self.lengths[i]) for i, c in enumerate(coeff) if c),
                tuple(map(int, root[: self.r])),
            )
            for coeff, root in self.system.positive_roots
        )

    @cached_property
    def divisor(self) -> int:
        return prod(sum(v for _, v in form) for form, _ in self.roots)

    @cached_property
    def scale(self) -> int:
        return lcm(*(x.denominator for row in self.system.inverse_cartan for x in row))

    @cached_property
    def metric(self) -> tuple[Form, ...]:
        # Freudenthal needs a further common scale on the metric AND numerator.
        return tuple(
            terms([scaled(c, self.scale) * self.lengths[j] for j, c in enumerate(row)])
            for row in self.system.inverse_cartan
        )

    @cached_property
    def height(self) -> Form:
        return terms(
            [
                sum(scaled(c, self.scale) for c in row)
                for row in self.system.inverse_cartan
            ]
        )

    def split(self, highest: Sequence[Number]) -> tuple[Labels, Weight]:
        h = self.system._highest(highest)
        return tuple(map(int, h[: self.r])), tuple(h[self.r :])

    def dim(self, w: Labels) -> int:
        # On a fundamental ray only roots containing its node contribute.
        # Store the linear factors of the polynomial, independent of the
        # requested multiple and of all abelian charges.
        support = [j for j, v in enumerate(w) if v]
        if not support:
            return 1
        if len(support) == 1:
            j = support[0]
            if j not in self._ray_factors:
                factors = tuple(
                    (sum(v for _, v in form), c)
                    for form, _ in self.roots
                    for i, c in form
                    if i == j
                )
                self._ray_factors[j] = factors, prod(a for a, _ in factors)
            factors, divisor = self._ray_factors[j]
            m = w[j]
            return exact_div(prod(a + m * c for a, c in factors), divisor)
        shifted = [v + 1 for v in w]
        return exact_div(
            prod(dot(shifted, form) for form, _ in self.roots), self.divisor
        )

    def dimension(self, highest: Sequence[Number]) -> int:
        return self.dim(self.split(highest)[0])

    def norm(self, w: Labels) -> int:
        u = tuple(a + 1 for a in w)
        return sum(a * dot(u, self.metric[i]) for i, a in enumerate(u) if a)

    def fold(self, w: Sequence[int]) -> tuple[Labels, int]:
        """Fold into the dominant chamber."""
        x, sign = list(w), 1
        while True:
            for i, factor in enumerate(x):
                if factor < 0:
                    for j, c in self.reflections[i]:
                        x[j] -= factor * c
                    sign = -sign
                    break
            else:
                return tuple(x), sign

    def dominant(self, top: Labels) -> Multiplicities:
        if top in self.cache:
            return self.cache[top]
        lower = {top}
        pending = [top]
        while pending:
            w = pending.pop()
            for _, labels in self.roots:
                u = tuple(a - b for a, b in zip(w, labels, strict=True))
                if min(u, default=0) >= 0 and u not in lower:
                    lower.add(u)
                    pending.append(u)
        found = {top: 1}
        if len(lower) == 1:
            self.cache[top] = found
            return found
        norm = self.norm(top)
        for w in sorted(lower, key=lambda v: (dot(v, self.height), v), reverse=True):
            if w == top:
                continue
            total = 0
            for form, root in self.roots:
                u = w
                while True:
                    u = tuple(a + b for a, b in zip(u, root, strict=True))
                    m = found.get(self.fold(u)[0])
                    if not m:
                        break
                    total += 2 * m * dot(u, form)
            m = exact_div(total * self.scale, norm - self.norm(w))
            if m:
                found[w] = m
        self.cache[top] = found
        return found

    def orbit(self, weight: Labels) -> tuple[Labels, ...]:
        cached = self._orbits.get(weight)
        if cached is not None:
            return cached
        found = {weight}
        pending = [weight]
        while pending:
            w = pending.pop()
            # Starting at the dominant member, downward reflections suffice.
            for i, c in enumerate(w):
                if c > 0:
                    other = list(w)
                    for j, v in self.reflections[i]:
                        other[j] -= c * v
                    u = tuple(other)
                    if u not in found:
                        found.add(u)
                        pending.append(u)
        orbit = tuple(sorted(found, reverse=True))
        # Reuse small orbits across characters without retaining a large
        # expansion or any mutable dictionary returned to a caller.
        if (
            len(orbit) * self.r <= 4096
            and len(self._orbits) < 16
            and all(v.bit_length() <= 256 for v in weight)
        ):
            self._orbits[weight] = orbit
        return orbit

    def weights(self, highest: Labels) -> Multiplicities:
        return {u: m for w, m in self.dominant(highest).items() for u in self.orbit(w)}

    def character(
        self, highest: Sequence[Number], *, dominant: bool = False
    ) -> Character:
        top, charge = self.split(highest)
        values = self.dominant(top) if dominant else self.weights(top)
        return {RationalVector(u + charge): m for u, m in values.items()}

    def contribute(
        self,
        result: Multiplicities,
        top: Labels,
        character: Multiplicities,
        i: int,
        factor: int,
    ) -> None:
        """Klimyk's shifted Weyl sum for V_top times the i-th Adams character."""
        for weight, m in character.items():
            u = (
                list(map(add, top, weight))
                if i == 1
                else [x + i * y for x, y in zip(top, weight, strict=True)]
            )
            # Apply the shifted action directly to unshifted labels.
            # A simple wall is -1, and the reflection subtracts (u_j+1)
            # times row j. No conversion of a surviving weight is needed.
            term = factor * m
            while -1 not in u:
                for j, value in enumerate(u):
                    if value < 0:
                        for k, c in self.reflections[j]:
                            u[k] -= (value + 1) * c
                        term = -term
                        break
                else:
                    key = tuple(u)
                    result[key] = result.get(key, 0) + term
                    break

    def tensor(self, first: Sequence[Number], second: Sequence[Number]) -> Character:
        a, qa = self.split(first)
        b, qb = self.split(second)
        if a != b and self.dim(a) < self.dim(b):
            a, b = b, a
        out: Multiplicities = {}
        self.contribute(out, a, self.weights(b), 1, 1)
        charges = tuple(x + y for x, y in zip(qa, qb, strict=True))
        return {RationalVector(w + charges): m for w, m in out.items() if m}

    def power(self, highest: Sequence[Number], degree: int, sign: int) -> Character:
        """Apply Newton identities inside the representation ring.

        A shifted Weyl sum works for every Weyl-invariant integer weight
        combination, including an Adams operation. Only the base character
        is expanded. Intermediate powers stay in the irreducible basis.
        """
        top, charge = self.split(highest)
        charges = tuple(q * degree for q in charge)
        if sign < 0 and degree > 1:
            size = self.dim(top)
            if degree > size:
                return {}
            if degree > size // 2:
                # Exterior duality. The determinant is trivial on the
                # semisimple part, and the original charges still add.
                degree = size - degree
                top = self.fold(tuple(-v for v in top))[0]
        if not degree or not any(top):
            return {RationalVector((0,) * self.r + charges): 1}
        if degree == 1:
            return {RationalVector(top + charges): 1}
        powers: list[Multiplicities] = [{(0,) * self.r: 1}, {top: 1}]
        base = self.weights(top)
        for k in range(2, degree + 1):
            total: Multiplicities = {}
            for i in range(1, k + 1):
                for u, m in powers[k - i].items():
                    self.contribute(total, u, base, i, sign ** (i - 1) * m)
            powers.append({u: exact_div(c, k) for u, c in total.items() if c})
            if any(m < 0 for m in powers[-1].values()):
                raise ArithmeticError("negative irreducible multiplicity")
        ordered = sorted(
            powers[degree], key=lambda w: (dot(w, self.height), w), reverse=True
        )
        return {RationalVector(w + charges): powers[degree][w] for w in ordered}

    def project(
        self, highest: Sequence[Number], projection: Sequence[Weight], rank: int
    ) -> Character | None:
        """Filter on signs first. Leave character validation to decompose."""
        top, charge = self.split(highest)
        rows = []
        for row in projection:
            bias = sum(
                (a * b for a, b in zip(row[self.r :], charge, strict=True)), Fraction()
            )
            d = denominator((*row[: self.r], bias))
            if d is None:
                return None
            form = terms([scaled(v, d) for v in row[: self.r]])
            rows.append((form, scaled(bias, d), d))
        projected: Character = {}
        for w, multiplicity in self.weights(top).items():
            image = []
            for j, (form, const, d) in enumerate(rows):
                num = dot(w, form) + const
                if j < rank and num < 0:
                    break
                image.append((num, d))
            else:
                key = tuple(Fraction(v, divisor) for v, divisor in image)
                projected[key] = projected.get(key, 0) + multiplicity
        return projected
