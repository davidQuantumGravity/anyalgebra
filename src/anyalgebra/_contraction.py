"""Sparse multilinear evaluation for the canonical integer and rational domains.

A binary operation shares one lazily constructed index between raw module
evaluation, algebra elements, symbolic products and matrix contractions.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from fractions import Fraction
from functools import cached_property
from itertools import product
from math import isqrt, lcm, prod
from operator import mul
from typing import TYPE_CHECKING, cast

from anyalgebra._packed import cyclic
from anyalgebra._alternating import Cell
from anyalgebra._bilinear import Formula, IntCells, Vector, discover
from anyalgebra._denominators import denominator as _denominator, scaled as _scaled
from anyalgebra.core.domains import ZZ
from anyalgebra.core.elements import SparseElement
from anyalgebra.core.rational import Rational

if TYPE_CHECKING:
    from anyalgebra.algebra.multilinear import FiniteMultilinearStructure
    from anyalgebra.core.modules import FreeModule

Pair = tuple[int, int]
_Coefficient = int | Rational | Fraction
Coordinates = Mapping[int, _Coefficient]
ScaledOutput = tuple[dict[int, int], int]
_Ternary = tuple[int, tuple[tuple[int, int, int, int, int], ...]]


def _wide_operands(x: Coordinates, y: Coordinates) -> bool:
    """Both operands must have a wide numerator to repay polarization."""
    return all(any(q.numerator.bit_length() >= 256 for q in v.values()) for v in (x, y))


class _Projection:
    """A scalar bilinear form obtained by summing selected product outputs."""

    def __init__(self, terms: list[tuple[int, int, Fraction]]) -> None:
        self.terms = terms
        self.d = d = _denominator(q for _, _, q in terms)
        self.weights = (
            [(i, j, _scaled(q, d)) for i, j, q in terms] if d is not None else []
        )

    def __call__(
        self,
        left: SparseElement,
        right: SparseElement,
        signs: tuple[int, ...] | None = None,
    ) -> Fraction:
        x = coordinates(left)
        y = x if left is right else coordinates(right)
        if not x or not y:
            return Fraction()
        dx = _denominator(x.values())
        dy = dx if x is y else _denominator(y.values())
        if dx is not None and dy is not None and self.d is not None:
            a = {i: _scaled(v, dx) for i, v in x.items()}
            if x is y:
                total = 0
                for i, j, c in self.weights:
                    if i in a and j in a:
                        total += c * a[i] * a[j] * (signs[j] if signs else 1)
                return Fraction(total, self.d * dx * dx)
            b = {j: _scaled(v, dy) * (signs[j] if signs else 1) for j, v in y.items()}
            total = sum(
                c * a[i] * b[j] for i, j, c in self.weights if i in a and j in b
            )
            return Fraction(total, self.d * dx * dy)
        return sum(
            (
                fraction(x[i]) * fraction(y[j]) * q * (signs[j] if signs else 1)
                for i, j, q in self.terms
                if i in x and j in y
            ),
            Fraction(),
        )


def fraction(value: object) -> Fraction:
    if type(value) is Fraction:
        return value
    q = cast(Rational | int, value)
    return Fraction(q.numerator, q.denominator)


def coordinates(x: SparseElement) -> Coordinates:
    return cast(Coordinates, {i: c.value for i, c in x._coordinate_pairs})


def _quotient(v: int, d: int) -> int:
    """A scaled integer formula must reconstruct an integer in ZZ."""
    if d == 1:
        return v
    value, remainder = divmod(v, d)
    if remainder:
        raise ArithmeticError(
            "nonintegral result from an integer multiplication formula"
        )
    return value


def from_scaled(module: FreeModule, values: Mapping[int, int], d: int) -> SparseElement:
    """Build sorted nonzero coordinates with one normalization per output."""
    return _from_ordered(module, sorted(values.items()), d)


def _from_ordered(
    module: FreeModule, values: Iterable[tuple[int, int]], d: int
) -> SparseElement:
    """Dense formula outputs arrive in coordinate order already."""
    domain = module.domain
    if domain is ZZ():
        return SparseElement._from_canonical(
            module,
            tuple([(i, domain.element(_quotient(v, d))) for i, v in values if v]),
        )
    return SparseElement._from_canonical(
        module,
        tuple([(i, domain.element((v, d))) for i, v in values if v]),
    )


def _from_values(
    module: FreeModule, values: Mapping[int, int | Fraction]
) -> SparseElement:
    if module.domain is ZZ():
        return from_scaled(module, cast(Mapping[int, int], values), 1)
    return SparseElement._from_canonical(
        module,
        tuple(
            (i, module.domain.element((v.numerator, v.denominator)))
            for i, v in sorted(values.items())
            if v
        ),
    )


class _Table:
    """One index per algebra. Empty cells and rank-cubed arrays are absent."""

    def __init__(self, dimension: int, cells: dict[Pair, Cell]) -> None:
        self.dimension = dimension
        self.cells = cells
        self._projection: tuple[int, _Projection] | None = None
        self._paired: dict[int, _Table] = {}

    def paired(self, sign: int) -> _Table:
        """Collect the coefficients of xy ± yx before multiplying inputs."""
        if sign in self._paired:
            return self._paired[sign]
        cells: dict[Pair, Cell] = {}
        for i, j in self.cells:
            if i > j and (j, i) in self.cells:
                continue
            combined = dict(self.cells[i, j])
            for k, q in self.cells.get((j, i), ()):
                combined[k] = combined.get(k, 0) + sign * q
            cell = tuple((k, q) for k, q in sorted(combined.items()) if q)
            if cell:
                cells[i, j] = cell
                cells[j, i] = cell if sign == 1 else tuple((k, -q) for k, q in cell)
        result = _Table(self.dimension, cells)
        self._paired[sign] = result
        return result

    def product(
        self, module: FreeModule, x: Coordinates, y: Coordinates
    ) -> SparseElement:
        """Evaluate an already indexed rational product with bounded scaling."""
        dx, dy = _denominator(x.values()), _denominator(y.values())
        if dx is None or dy is None or self.denominator is None:
            return _from_values(module, self.indexed(x, y))
        values, d = self.integer(x, y, dx, dy)
        return from_scaled(module, values, d)

    def summed_outputs(self, count: int) -> _Projection:
        """Contract the first count outputs into a single bilinear form."""
        if self._projection is not None and self._projection[0] == count:
            return self._projection[1]
        terms = []
        for (i, j), cell in self.cells.items():
            weight = sum((q for k, q in cell if k < count), Fraction())
            if weight:
                terms.append((i, j, weight))
        projection = _Projection(terms)
        self._projection = count, projection
        return projection

    @cached_property
    def denominator(self) -> int | None:
        return _denominator(c for cell in self.cells.values() for _, c in cell)

    @cached_property
    def integral(self) -> tuple[int, IntCells]:
        d = self.denominator or _denominator(
            (c for cell in self.cells.values() for _, c in cell), force=True
        )
        assert d is not None
        if d == 1:
            return d, {
                pair: tuple([(k, c.numerator) for k, c in cell])
                for pair, cell in self.cells.items()
            }
        return d, {
            pair: tuple([(k, c.numerator * (d // c.denominator)) for k, c in cell])
            for pair, cell in self.cells.items()
        }

    @cached_property
    def formula(self) -> Formula:
        return discover(self.dimension, *self.integral)

    @cached_property
    def quadratic(self) -> Vector | None:
        """Certify X² = 2 X₀ X + sum(qᵢ Xᵢ²) e₀ directly on the table."""
        d, cells = self.integral
        if d != 1:
            return None
        q = [-1]
        for i in range(self.dimension):
            if cells.get((i, 0)) != ((i, 1),) or cells.get((0, i)) != ((i, 1),):
                return None
            if i:
                square = cells.get((i, i), ())
                if square and (len(square) != 1 or square[0][0] != 0):
                    return None
                q.append(square[0][1] if square else 0)
                for j in range(1, i):
                    if cells.get((i, j), ()) != tuple(
                        (k, -c) for k, c in cells.get((j, i), ())
                    ):
                        return None
        return tuple(q)

    @cached_property
    def _cyclic(self) -> bool:
        # Check every cell, including its sign and output position. No names
        # or assumed power-of-two ordering are used to recognize this table.
        n = self.dimension
        return (
            len(self.cells) == n * n
            and self.denominator == 1
            and all(
                terms == (((i + j) % n, 1),)
                for (i, j), terms in self.integral[1].items()
            )
        )

    @cached_property
    def _odd_prime_dimension(self) -> bool:
        n = self.dimension
        return n > 2 and n % 2 == 1 and all(n % k for k in range(3, isqrt(n) + 1, 2))

    def use_formula(self, pairs: int, x: Coordinates, y: Coordinates) -> bool:
        """Decide whether to pay for the dense linear transforms."""
        if (
            4 * pairs < 3 * self.dimension**2
            or not self.cells
            or (self.dimension & (self.dimension - 1) and self._cyclic)
        ):
            return False
        # At odd prime rank, no tensor factorization or other specialized
        # formula is possible. Avoid constructing the polarization on a
        # first call that would immediately decline it.
        if self.dimension % 2 and self._odd_prime_dimension:
            return (
                _wide_operands(x, y)
                and min(pairs, len(self.cells)) > self.formula.products
            )
        if min(pairs, len(self.cells)) <= self.formula.products:
            return False
        if self.formula.name in ("polarization", "cyclic-karatsuba"):
            return _wide_operands(x, y)
        return True

    def bilinear(
        self, x: Coordinates, y: Coordinates, dx: int, dy: int
    ) -> tuple[Vector, int]:
        def vector(z: Coordinates, d: int) -> tuple[int, ...]:
            result = [0] * self.dimension
            for i, q in z.items():
                result[i] = q.numerator * (d // q.denominator)
            return tuple(result)

        rule = self.formula
        values = rule.apply(vector(x, dx), vector(y, dy))
        divisor = dx * dy * rule.divisor
        return values, divisor

    def active(
        self, x: Mapping[int, object], y: Mapping[int, object]
    ) -> Iterator[Pair]:
        if len(x) == len(y) == self.dimension:
            return iter(self.cells)
        # A sparse table can have fewer entries than the input support grid.
        if len(self.cells) < len(x) * len(y):
            return ((i, j) for i, j in self.cells if i in x and j in y)
        return ((i, j) for i in x for j in y if (i, j) in self.cells)

    def _local_sums(self, x: Coordinates, y: Coordinates) -> dict[int, Fraction] | None:
        """Accumulate at a separate rational scale for each active output.

        Unrelated denominators can make clearing a whole input expensive.
        Here each sum is n/h, and only terms reaching that output affect h.
        Limit unreduced products and defer to Fraction for wider inputs.
        """
        if any(
            q.denominator.bit_length() > 256 or q.numerator.bit_length() > 1024
            for row in (x, y)
            for q in row.values()
        ):
            return None
        sums: dict[int, tuple[int, int]] = {}
        for i, j in self.active(x, y):
            a, b = x[i], y[j]
            p = a.numerator * b.numerator
            d = a.denominator * b.denominator
            for k, c in self.cells[i, j]:
                divisor = d * c.denominator
                if divisor.bit_length() > 512:
                    return None
                term = p * c.numerator
                n, h = sums.get(k, (0, 1))
                if not n:
                    n, h = term, divisor
                elif h == divisor:
                    n += term
                elif h % divisor == 0:
                    n += term * (h // divisor)
                else:
                    common = lcm(h, divisor)
                    if common.bit_length() > 512:
                        return None
                    n = n * (common // h) + term * (common // divisor)
                    h = common
                sums[k] = n, h
        return {k: Fraction(n, h) for k, (n, h) in sums.items()}

    def indexed(self, x: Coordinates, y: Coordinates) -> dict[int, Fraction]:
        if len(x) * len(y) >= 4:
            short = self._local_sums(x, y)
            if short is not None:
                return short
        a = {i: fraction(t) for i, t in x.items()}
        b = {j: fraction(t) for j, t in y.items()}
        out: dict[int, Fraction] = {}
        for i, j in self.active(x, y):
            p = a[i] * b[j]
            for k, c in self.cells[i, j]:
                v = p if c == 1 else -p if c == -1 else c * p
                out[k] = out[k] + v if k in out else v
        return out

    def integer(self, x: Coordinates, y: Coordinates, dx: int, dy: int) -> ScaledOutput:
        a = {i: q.numerator * (dx // q.denominator) for i, q in x.items()}
        b = {j: q.numerator * (dy // q.denominator) for j, q in y.items()}
        total: dict[int, int] = {}
        self.accumulate(total, a, b)
        return total, self.integral[0] * dx * dy

    def accumulate(
        self, total: dict[int, int], a: dict[int, int], b: dict[int, int]
    ) -> None:
        """Add a product to a dot product in the table's integral scale."""
        n = self.dimension
        if 4 <= n < 12 and 2 * len(a) * len(b) >= n * n and self._cyclic:
            # For a short convolution a rotation is cheaper than packing.
            # At output k, y[i] is the coefficient b[(k-i) mod n].
            x = [a.get(i, 0) for i in range(n)]
            y = [b.get(i, 0) for i in range(n - 1, -1, -1)]
            for k in range(n):
                y.insert(0, y.pop())
                total[k] = total.get(k, 0) + sum(map(mul, x, y))
            return
        if 12 <= n <= 1024 and len(a) * len(b) >= 6 * n and self._cyclic:
            packed = cyclic(n, a, b)
            if packed is not None:
                for k, value in enumerate(packed):
                    if value:
                        total[k] = total.get(k, 0) + value
                return
        cells = self.integral[1]
        for i, j in self.active(a, b):
            p = a[i] * b[j]
            for k, c in cells[i, j]:
                total[k] = total.get(k, 0) + c * p

    def dense(self) -> tuple[tuple[tuple[Fraction, ...], ...], ...]:
        """Materialize the dense API only on an explicit constants() request."""
        zero = (Fraction(0),) * self.dimension
        rows = [[zero] * self.dimension for _ in zero]
        for (i, j), cell in self.cells.items():
            v = list(zero)
            for k, c in cell:
                v[k] = c
            rows[i][j] = tuple(v)
        return tuple(tuple(row) for row in rows)


def table_for(structure: FiniteMultilinearStructure) -> _Table:
    operation = structure.operation
    table = operation._index
    if table is None:
        entries: dict[Pair, list[tuple[int, Fraction]]] = {}
        # Most structure tables repeat a small set of coefficients.
        # Share the immutable Fractions within this index only. Stop
        # looking them up if the table has many distinct coefficients.
        fractions: dict[tuple[int, int], Fraction] = {}
        constants = iter(operation.constants.entries)
        for (i, j, k), c in constants:
            raw = cast(_Coefficient, c.value)
            key = raw.numerator, raw.denominator
            q = fractions.get(key)
            if q is None:
                q = Fraction(*key)
                fractions[key] = q
            entries.setdefault((i, j), []).append((k, q))
            if len(fractions) == 32:
                break
        for (i, j, k), c in constants:
            raw = cast(_Coefficient, c.value)
            q = Fraction(raw.numerator, raw.denominator)
            entries.setdefault((i, j), []).append((k, q))
        table = _Table(
            structure.module.rank,
            {key: tuple(cell) for key, cell in entries.items()},
        )
        object.__setattr__(operation, "_index", table)
    return table


def use_paired(dimension: int, pairs: int) -> bool:
    """Amortize a second index only when both operands have enough support."""
    return pairs >= 4 and (dimension < 16 or 4 * pairs >= dimension**2)


def route(
    structure: FiniteMultilinearStructure, x: Coordinates, y: Coordinates, method: str
) -> tuple[str, int, int]:
    if method in ("indexed", "reference"):
        return method, 1, 1
    auto = method == "auto"
    pairs = len(x) * len(y)
    if auto and (pairs < 4 or (pairs <= 16 and structure.module.rank >= 16)):
        return "indexed", 1, 1
    table = table_for(structure)
    if auto and table.denominator is None:
        return "indexed", 1, 1
    dx: int | None
    dy: int | None
    if structure.module.domain is ZZ():
        dx = dy = 1
    else:
        dx = _denominator(x.values(), force=not auto)
        dy = _denominator(y.values(), force=not auto)
        if dx is None or dy is None:
            return "indexed", 1, 1
    if method == "bilinear" or (auto and table.use_formula(pairs, x, y)):
        return "bilinear", dx, dy
    return "integer", dx, dy


def _ternary(
    structure: FiniteMultilinearStructure, operands: tuple[Coordinates, ...]
) -> SparseElement | None:
    """Full input support lets us read every ordered nonzero without lookups
    for missing coordinates. Only the sparse coefficient list is retained.
    """
    operation = structure.operation
    index = operation._ternary
    scales = []
    vectors = []
    for row in operands:
        d = _denominator(row.values())
        if d is None:
            return None
        scales.append(d)
        vectors.append({i: q.numerator * (d // q.denominator) for i, q in row.items()})
    if index is None:
        entries = operation.constants.entries
        dc = _denominator(cast(Rational | int, c.value) for _, c in entries)
        if dc is None or dc.bit_length() * len(entries) > 4_000_000:
            return None
        terms = tuple(
            (i, j, k, h, _scaled(cast(Rational | int, c.value), dc))
            for (i, j, k, h), c in entries
        )
        index = dc, terms
        if sum(term[4].bit_length() for term in terms) <= 4_000_000:
            object.__setattr__(operation, "_ternary", index)
    scale, terms = index
    a, b, z = vectors
    result = [0] * structure.module.rank
    # Constants are sorted by their complete key. Adjacent output
    # coordinates for one input triple share even a very wide product.
    last_i = last_j = last_k = -1
    weight = 0
    for i, j, k, h, v in terms:
        if i != last_i or j != last_j or k != last_k:
            last_i, last_j, last_k = i, j, k
            weight = a[i] * b[j] * z[k]
        result[h] += weight * v
    return _from_ordered(structure.module, enumerate(result), scale * prod(scales))


def _direct(
    structure: FiniteMultilinearStructure, operands: tuple[Coordinates, ...]
) -> SparseElement:
    """Contract a sparse grid or walk the ordered source once, at any arity."""
    module = structure.module
    constants = structure.operation.constants
    if not constants.entries or any(not row for row in operands):
        return module.zero()
    if all(len(row) == 1 for row in operands):
        indices = tuple(next(iter(row)) for row in operands)
        if all(q.numerator == q.denominator for row in operands for q in row.values()):
            return SparseElement._from_canonical(
                module, constants.coefficients_for_basis(*indices)
            )

    if (
        len(operands) == 3
        and 8 <= len(constants.entries) <= 65_536
        and all(len(row) == module.rank for row in operands)
    ):
        answer = _ternary(structure, operands)
        if answer is not None:
            return answer
    integer = module.domain is ZZ()

    small_grid = prod(map(len, operands)) * 4 <= len(constants.entries)
    # A tiny support grid should not scan the table to discover a scale.
    scales: list[int] = []
    dc = None
    if not integer and not small_grid:
        for row in operands:
            d = _denominator(row.values())
            if d is None:
                break
            scales.append(d)
        else:
            dc = _denominator(cast(Rational, c.value) for _, c in constants.entries)

    def number(t: object, divisor: int | None) -> int | Fraction:
        if integer:
            return cast(int, t)
        return fraction(t) if divisor is None else _scaled(cast(Rational, t), divisor)

    vectors = tuple(
        {i: number(t, scales[k] if dc is not None else None) for i, t in row.items()}
        for k, row in enumerate(operands)
    )
    total: dict[int, int | Fraction] = {}
    weight: int | Fraction
    if small_grid:
        for key in product(*vectors):
            cell = constants._cell(key)
            if cell:
                weight = prod(v[i] for i, v in zip(key, vectors, strict=True))
                for k, coefficient in cell:
                    total[k] = total.get(k, 0) + weight * number(
                        coefficient.value, None
                    )
    else:
        # Adjacent outputs of the same input tuple reuse the coordinate product.
        previous = None
        weight = 0
        for indices, coefficient in constants.entries:
            inputs = indices[:-1]
            if inputs != previous:
                previous = inputs
                weight = 1
                for i, v in zip(inputs, vectors, strict=True):
                    if i not in v:
                        weight = 0
                        break
                    weight *= v[i]
            if weight:
                k = indices[-1]
                total[k] = total.get(k, 0) + weight * number(coefficient.value, dc)
    if dc is not None:
        return from_scaled(module, cast(dict[int, int], total), dc * prod(scales))
    return _from_values(module, total)


def _grid(
    structure: FiniteMultilinearStructure, x: Coordinates, y: Coordinates
) -> SparseElement:
    """Look up a handful of ordered cells without building a full index."""
    module = structure.module
    integer = module.domain is ZZ()
    lookup = structure.operation.constants._cell
    total: dict[int, int | Fraction] = {}
    for i, a in x.items():
        for j, b in y.items():
            cell = lookup((i, j))
            if not cell:
                continue
            p = a.numerator * b.numerator
            d = a.denominator * b.denominator
            for k, coefficient in cell:
                c = cast(int | Rational, coefficient.value)
                v = p * c.numerator
                term = v if integer else Fraction(v, d * c.denominator)
                total[k] = total[k] + term if k in total else term
    return _from_values(module, total)


def binary(
    structure: FiniteMultilinearStructure,
    x: Coordinates,
    y: Coordinates,
    method: str = "auto",
) -> SparseElement:
    selected, dx, dy = route(structure, x, y, method)
    if selected == "indexed":
        if not x or not y:
            return structure.module.zero()
        if len(x) == len(y) == 1:
            i, a = next(iter(x.items()))
            j, b = next(iter(y.items()))
            cell = structure.operation.constants._cell((i, j))
            if a.numerator == a.denominator and b.numerator == b.denominator:
                return SparseElement._from_canonical(structure.module, cell)
            if structure.module.domain is ZZ():
                p = a.numerator * b.numerator
                return from_scaled(
                    structure.module, {k: p * cast(int, c.value) for k, c in cell}, 1
                )
            q = fraction(a) * fraction(b)
            return _from_values(
                structure.module, {k: q * fraction(c.value) for k, c in cell}
            )
        if len(x) * len(y) <= 16 and structure.operation._index is None:
            return _grid(structure, x, y)
        if structure.module.domain is not ZZ():
            return _from_values(structure.module, table_for(structure).indexed(x, y))
    table = table_for(structure)
    if selected == "bilinear":
        vector, d = table.bilinear(x, y, dx, dy)
        return _from_ordered(structure.module, enumerate(vector), d)
    values, d = table.integer(x, y, dx, dy)
    return from_scaled(structure.module, values, d)


def contract(
    structure: FiniteMultilinearStructure, operands: tuple[SparseElement, ...]
) -> SparseElement:
    """Inputs have already passed domain, parent and coercion checks."""
    if len(operands) == 2:
        return binary(structure, coordinates(operands[0]), coordinates(operands[1]))
    return _direct(structure, tuple(map(coordinates, operands)))
