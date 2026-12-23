"""Explicit matrices and invariant tensors of irreducible representations.

:mod:`anyalgebra.weights` counts weights; this module writes the matrices::

    import anyalgebra.representations as ar

    V = ar.irrep("E6", (1, 0, 0, 0, 0, 0))
    print(V.dimension, V.relations_hold())  # 27 True
    cubic = V.symmetric_invariants(3)[0]
    print(len(cubic.terms))  # 45

A module is built downwards from its highest weight vector.  In an
irreducible module a vector of lower weight is determined by its images
under the raising operators, and those lie in weight spaces that are already
known.  So each new vector ``f_i b`` is a vector of known coordinates, the
relations between them are found by exact elimination, and nothing has to be
guessed or divided out afterwards.  All matrix entries are rational.

:func:`split_algebra` returns the split real form of any simple type, up to
``E8``, with integer structure constants in a Chevalley basis.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from functools import cached_property
from itertools import combinations, combinations_with_replacement, product
from math import gcd, lcm, prod

from anyalgebra._elimination import eliminate, kernel
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra, RootSystem
from anyalgebra.weights import LieType, Number, Weight, lie_type

Sparse = dict[int, Fraction]
Labels = tuple[int, ...]
Matrix = tuple[tuple[Fraction, ...], ...]

_LARGEST = 4000


def _add(total: Sparse, other: Mapping[int, Fraction], factor: int | Fraction) -> None:
    for key, value in other.items():
        entry = total.get(key, 0) + factor * value
        if entry:
            total[key] = Fraction(entry)
        else:
            total.pop(key, None)


class Operator:
    """A square matrix stored by its nonzero columns."""

    __slots__ = ("columns", "size")

    def __init__(self, size: int, columns: Mapping[int, Sparse]) -> None:
        self.size = size
        self.columns = {k: dict(column) for k, column in columns.items() if column}

    def __call__(self, vector: Mapping[int, Fraction]) -> Sparse:
        """Return the image of a sparse vector."""
        total: Sparse = {}
        for k, value in vector.items():
            column = self.columns.get(k)
            if column:
                _add(total, column, value)
        return total

    def __matmul__(self, other: Operator) -> Operator:
        return Operator(self.size, {k: self(c) for k, c in other.columns.items()})

    def __add__(self, other: Operator) -> Operator:
        return self._sum(other, 1)

    def __sub__(self, other: Operator) -> Operator:
        return self._sum(other, -1)

    def _sum(self, other: Operator, sign: int) -> Operator:
        columns = {k: dict(column) for k, column in self.columns.items()}
        for k, column in other.columns.items():
            _add(columns.setdefault(k, {}), column, sign)
        return Operator(self.size, columns)

    def scaled(self, factor: int | Fraction) -> Operator:
        """Return a multiple."""
        return Operator(
            self.size,
            {
                k: {j: Fraction(factor * v) for j, v in column.items() if factor}
                for k, column in self.columns.items()
            },
        )

    def commutator(self, other: Operator) -> Operator:
        """Return ``self @ other - other @ self``."""
        return self @ other - other @ self

    def trace(self) -> Fraction:
        """Return the trace."""
        return sum(
            (c.get(k, Fraction(0)) for k, c in self.columns.items()), Fraction(0)
        )

    def rows(self) -> Matrix:
        """Return the matrix as rows of fractions."""
        return tuple(
            tuple(self.columns.get(j, {}).get(i, Fraction(0)) for j in range(self.size))
            for i in range(self.size)
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Operator):
            return NotImplemented
        return self.size == other.size and self.columns == other.columns

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        return bool(self.columns)

    def __repr__(self) -> str:
        count = sum(len(column) for column in self.columns.values())
        return f"Operator({self.size}x{self.size}, {count} nonzero entries)"


# --- modules -----------------------------------------------------------------


class Module:
    """An irreducible module with explicit matrices, from :func:`irrep`.

    ``weights[k]`` is the weight of basis vector ``k``; vector 0 has the
    highest weight.  ``e[i]``, ``f[i]`` and ``h[i]`` are the matrices of the
    Chevalley generators of simple root ``i``, and ``charge[k]`` is the
    scalar by which ``U1`` factor ``k`` acts.
    """

    def __init__(self, source: LieType, highest: Sequence[Number]) -> None:
        self.type = source
        self.highest: Weight = source._highest(highest)
        size = source.semisimple_rank
        top = tuple(int(value) for value in self.highest[:size])
        self.charge: Weight = self.highest[size:]
        self.dimension = source.dimension(highest)
        if self.dimension > _LARGEST:
            raise EasyError(
                "bound",
                f"matrices of size {self.dimension} are not written out; "
                f"the limit is {_LARGEST}",
            )
        self.weights: list[Labels] = [top]
        # Basis vector k > 0 is f_i applied to an earlier basis vector.
        self._origin: list[tuple[int, int]] = [(-1, -1)]
        e: list[dict[int, Sparse]] = [{} for _ in range(size)]
        f: list[dict[int, Sparse]] = [{} for _ in range(size)]
        self._build(e, f)
        if len(self.weights) != self.dimension:  # pragma: no cover - Weyl's formula
            raise EasyError("module", "the construction missed Weyl's dimension")
        self.e = tuple(Operator(self.dimension, columns) for columns in e)
        self.f = tuple(Operator(self.dimension, columns) for columns in f)
        self.h = tuple(
            Operator(
                self.dimension,
                {k: {k: Fraction(w[i])} for k, w in enumerate(self.weights) if w[i]},
            )
            for i in range(size)
        )

    def _build(self, e: list[dict[int, Sparse]], f: list[dict[int, Sparse]]) -> None:
        cartan = self.type.cartan
        size = len(cartan)
        layer: dict[Labels, list[int]] = {self.weights[0]: [0]}
        while layer:
            following: dict[Labels, list[tuple[int, int]]] = {}
            for weight, members in layer.items():
                for i in range(size):
                    lower = tuple(a - b for a, b in zip(weight, cartan[i], strict=True))
                    following.setdefault(lower, []).extend((i, b) for b in members)
            layer = {}
            for weight, candidates in following.items():
                # pivot -> (images under the raising operators, combination)
                echelon: dict[int, tuple[Sparse, Sparse]] = {}
                fresh: list[int] = []
                for i, b in candidates:
                    images: list[Sparse] = []
                    joined: Sparse = {}
                    for j in range(size):
                        image: Sparse = {}
                        for k, value in e[j].get(b, {}).items():
                            _add(image, f[i].get(k, {}), value)
                        if i == j:
                            _add(image, {b: Fraction(1)}, self.weights[b][i])
                        images.append(image)
                        # Different j give vectors of different weights.
                        joined.update(image)
                    rest = dict(joined)
                    used: Sparse = {}
                    for pivot, (row, combination) in echelon.items():
                        factor = rest.get(pivot)
                        if factor:
                            _add(rest, row, -factor)
                            _add(used, combination, factor)
                    if not rest:
                        if used:
                            f[i][b] = used
                        continue
                    index = len(self.weights)
                    self.weights.append(weight)
                    self._origin.append((i, b))
                    fresh.append(index)
                    f[i][b] = {index: Fraction(1)}
                    for j, image in enumerate(images):
                        if image:
                            e[j][index] = image
                    pivot = min(rest)
                    scale = 1 / rest[pivot]
                    combination = {index: scale}
                    _add(combination, used, -scale)
                    row = {k: v * scale for k, v in rest.items()}
                    for key, (other, mixed) in echelon.items():
                        factor = other.get(pivot)
                        if factor:
                            _add(other, row, -factor)
                            _add(mixed, combination, -factor)
                        echelon[key] = (other, mixed)
                    echelon[pivot] = (row, combination)
                if fresh:
                    layer[weight] = fresh

    # checks

    def relations_hold(self) -> bool:
        """Check the Chevalley and Serre relations on the matrices."""
        cartan = self.type.cartan
        size = len(cartan)
        for i in range(size):
            for j in range(size):
                found = self.e[i].commutator(self.f[j])
                if found != (self.h[i] if i == j else Operator(self.dimension, {})):
                    return False
                if self.h[i].commutator(self.e[j]) != self.e[j].scaled(cartan[j][i]):
                    return False
                if i != j:
                    for x in (self.e, self.f):
                        image = x[j]
                        for _ in range(1 - cartan[j][i]):
                            image = x[i].commutator(image)
                        if image:
                            return False
        return True

    # root vectors

    @cached_property
    def root_vectors(self) -> dict[Labels, Operator]:
        """Return the matrix of a Chevalley basis vector for every root.

        A root is a tuple of coefficients in the simple roots.  The vectors
        of ``b`` and ``-b`` bracket to the coroot of ``b``, and all other
        structure constants are integers.
        """
        found: dict[Labels, Operator] = {}
        for root, (i, rest, factor) in _root_steps(self.type).items():
            minus = tuple(-value for value in root)
            if factor == 0:
                found[root], found[minus] = self.e[i], self.f[i]
                continue
            lower = tuple(-value for value in rest)
            found[root] = self.e[i].commutator(found[rest]).scaled(Fraction(1, factor))
            found[minus] = (
                found[lower].commutator(self.f[i]).scaled(Fraction(1, factor))
            )
        return found

    # diagram automorphisms

    def twist(self, permutation: Sequence[int]) -> Operator:
        """Return the matrix of a diagram automorphism that fixes the module.

        The matrix ``t`` keeps the highest weight vector and satisfies
        ``t f_i = f_p(i) t`` for the permutation ``p`` of the simple roots.
        """
        cartan = self.type.cartan
        size = len(cartan)
        if sorted(permutation) != list(range(size)) or any(
            cartan[i][j] != cartan[permutation[i]][permutation[j]]
            for i in range(size)
            for j in range(size)
        ):
            raise EasyError("twist", "the permutation is not a diagram automorphism")
        top = self.weights[0]
        if any(top[permutation[i]] != top[i] for i in range(size)):
            raise EasyError("twist", "the automorphism moves the highest weight")
        columns: dict[int, Sparse] = {0: {0: Fraction(1)}}
        for k in range(1, self.dimension):
            i, b = self._origin[k]
            columns[k] = self.f[permutation[i]](columns[b])
        return Operator(self.dimension, columns)

    # invariants

    def symmetric_invariants(self, degree: int) -> tuple[Invariant, ...]:
        """Return a basis of the invariant homogeneous polynomials of a degree.

        The polynomials are functions of the coordinates ``x0, x1, ...`` of a
        vector of the module: the cubic form of the 27 of ``E6``, or the
        quartic form of the 56 of ``E7``.
        """
        return self._powers(degree, combinations_with_replacement, 1)

    def antisymmetric_invariants(self, degree: int) -> tuple[Invariant, ...]:
        """Return a basis of the invariant alternating forms of a degree."""
        return self._powers(degree, combinations, -1)

    def _powers(self, degree: int, choose: object, sign: int) -> tuple[Invariant, ...]:
        if type(degree) is not int or degree < 1:
            raise EasyError("invariant", "the degree must be a positive integer")
        if any(degree * charge for charge in self.charge):
            return ()
        total: tuple[Labels, ...] = tuple(self.weights)
        keys = list(_zero_weight([total] * degree, ordered=True, strict=sign < 0))
        equations: dict[tuple[int, Labels], dict[int, int | Fraction]] = {}
        transposed = [_rows(operator) for operator in self.e]
        for column, key in enumerate(keys):
            for i, rows in enumerate(transposed):
                for position, index in enumerate(key):
                    if sign > 0 and position and key[position - 1] == index:
                        continue
                    factor = key.count(index) if sign > 0 else 1
                    rest = key[:position] + key[position + 1 :]
                    for other, value in rows.get(index, {}).items():
                        if sign > 0:
                            target = tuple(sorted((*rest, other)))
                            entry = factor * value
                        else:
                            if other in rest:
                                continue
                            place = sum(k < other for k in rest)
                            target = (*rest[:place], other, *rest[place:])
                            entry = value * (-1) ** (position - place)
                        row = equations.setdefault((i, target), {})
                        row[column] = row.get(column, 0) + entry
        kind = "symmetric" if sign > 0 else "antisymmetric"
        return tuple(
            Invariant((self,) * degree, terms, kind)
            for terms in _solutions(equations.values(), keys)
        )

    @cached_property
    def form(self) -> Invariant | None:
        """Return the invariant bilinear form, or None for a complex module."""
        for found in (self.symmetric_invariants(2), self.antisymmetric_invariants(2)):
            if found:
                return found[0]
        return None

    def __repr__(self) -> str:
        labels = ",".join(str(value) for value in self.highest)
        return f"Module({self.type.name}, ({labels}), dimension={self.dimension})"


def _rows(operator: Operator) -> dict[int, Sparse]:
    rows: dict[int, Sparse] = {}
    for column, entries in operator.columns.items():
        for row, value in entries.items():
            rows.setdefault(row, {})[column] = value
    return rows


def _root_steps(source: LieType) -> dict[Labels, tuple[int, Labels, int]]:
    """Write each positive root as a simple root plus a smaller one.

    The value is ``(i, rest, factor)`` with ``root = alpha_i + rest``, and
    ``factor - 1`` is how often ``alpha_i`` can be subtracted from ``rest``.
    A simple root has factor 0.
    """
    roots = [coefficients for coefficients, _ in source.positive_roots]
    known = set(roots)
    steps: dict[Labels, tuple[int, Labels, int]] = {}
    for root in sorted(roots, key=lambda r: (sum(r), r)):
        if sum(root) == 1:
            steps[root] = (root.index(1), (), 0)
            continue
        for i in range(len(root)):
            rest = tuple(v - (k == i) for k, v in enumerate(root))
            if rest in known:
                factor = 1
                lower = tuple(v - (k == i) for k, v in enumerate(rest))
                while lower in known:
                    factor += 1
                    lower = tuple(v - (k == i) for k, v in enumerate(lower))
                steps[root] = (i, rest, factor)
                break
    return steps


_MODULES: dict[tuple[object, ...], Module] = {}


def irrep(source: str | LieType, highest: Sequence[Number]) -> Module:
    """Return the irreducible module with a highest weight, as matrices.

    ``source`` is a type such as ``"E6"`` or ``"A4+U1"``, and ``highest`` has
    its Dynkin labels in the Bourbaki numbering, then the ``U1`` charges.
    """
    kind = lie_type(source) if isinstance(source, str) else source
    key = (kind, tuple(Fraction(value) for value in highest))
    if key not in _MODULES:
        if len(_MODULES) >= 32:
            _MODULES.pop(next(iter(_MODULES)))
        _MODULES[key] = Module(kind, highest)
    return _MODULES[key]


# --- invariant tensors -------------------------------------------------------


def _zero_weight(
    spaces: Sequence[Sequence[Labels]], *, ordered: bool = False, strict: bool = False
) -> Iterator[Labels]:
    """Yield the index tuples whose weights add up to zero."""
    size = len(spaces[0][0])
    last: dict[Labels, list[int]] = {}
    for k, weight in enumerate(spaces[-1]):
        last.setdefault(weight, []).append(k)

    def extend(chosen: Labels, total: Labels) -> Iterator[Labels]:
        start = (chosen[-1] + strict) if ordered and chosen else 0
        if len(chosen) == len(spaces) - 1:
            for k in last.get(tuple(-v for v in total), ()):
                if k >= start:
                    yield (*chosen, k)
            return
        space = spaces[len(chosen)]
        for k in range(start, len(space)):
            yield from extend(
                (*chosen, k), tuple(a + b for a, b in zip(total, space[k], strict=True))
            )

    yield from extend((), (0,) * size)


def _solutions(
    equations: Iterable[Mapping[int, int | Fraction]], keys: Sequence[Labels]
) -> Iterator[dict[Labels, int]]:
    """Yield primitive integer solutions of a homogeneous sparse system."""
    rows = []
    for equation in equations:
        scale = lcm(*(Fraction(v).denominator for v in equation.values()))
        row = {k: int(v * scale) for k, v in equation.items() if v}
        if row:
            rows.append(row)
    rows.sort(key=len)
    for vector in kernel(eliminate(rows), len(keys)):
        scale = lcm(*(value.denominator for value in vector))
        values = [int(value * scale) for value in vector]
        content = gcd(*values)
        if next(value for value in values if value) < 0:
            content = -content
        yield {
            key: value // content
            for key, value in zip(keys, values, strict=True)
            if value
        }


class Invariant:
    """An invariant multilinear form, symmetric form or alternating form.

    ``terms`` maps index tuples to integers.  For a ``symmetric`` invariant a
    key is a monomial in the coordinates and has increasing indices; for an
    ``antisymmetric`` one it is a wedge product; for a ``tensor`` it has one
    index for each module.
    """

    def __init__(
        self, modules: tuple[Module, ...], terms: dict[Labels, int], kind: str
    ) -> None:
        self.modules, self.terms, self.kind = modules, terms, kind
        self.degree = len(modules)

    def __call__(self, *vectors: Sequence[Number]) -> Fraction:
        """Evaluate the form.

        A symmetric invariant takes one vector and is evaluated as a
        polynomial; the other kinds take one vector for each argument.
        """
        expected = 1 if self.kind == "symmetric" else self.degree
        if len(vectors) != expected or any(
            len(v) != m.dimension for v, m in zip(vectors, self.modules, strict=False)
        ):
            raise EasyError(
                "invariant", f"{expected} vector(s) of the right length are required"
            )
        if self.kind == "symmetric":
            x = vectors[0]
            return sum(
                (
                    Fraction(c * prod(x[k] for k in key))
                    for key, c in self.terms.items()
                ),
                Fraction(0),
            )
        total = Fraction(0)
        for key, c in self.terms.items():
            if self.kind == "tensor":
                total += c * prod(v[k] for v, k in zip(vectors, key, strict=True))
            else:
                total += c * _determinant([[v[k] for k in key] for v in vectors])
        return total

    def show(self, limit: int = 12) -> str:
        """Return the first terms as text."""
        joiner = "^" if self.kind == "antisymmetric" else "*"
        letters = (
            ["x"] * self.degree
            if self.kind != "tensor"
            else [chr(ord("x") + k) if k < 3 else f"v{k}_" for k in range(self.degree)]
        )
        parts = []
        for key, c in list(self.terms.items())[:limit]:
            sign = "-" if c < 0 else "+"
            size = "" if abs(c) == 1 else f"{abs(c)}*"
            factors = joiner.join(f"{a}{k}" for a, k in zip(letters, key, strict=True))
            parts.append(f"{sign} {size}{factors}")
        text = " ".join(parts).removeprefix("+ ")
        hidden = len(self.terms) - limit
        return text + (f" + ... ({hidden} more terms)" if hidden > 0 else "")

    def __repr__(self) -> str:
        return f"Invariant({self.kind}, degree={self.degree}, terms={len(self.terms)})"


def _determinant(rows: list[list[Number]]) -> Fraction:
    if len(rows) == 1:
        return Fraction(rows[0][0])
    return sum(
        (
            (-1) ** k
            * value
            * _determinant([row[:k] + row[k + 1 :] for row in rows[1:]])
            for k, value in enumerate(rows[0])
            if value
        ),
        Fraction(0),
    )


def invariant_tensors(*modules: Module) -> tuple[Invariant, ...]:
    """Return a basis of the invariant multilinear forms on several modules.

    ``invariant_tensors(ten, ten, five)`` gives the coupling ``10 10 5`` of
    ``SU(5)``.  A map from ``U`` to ``V`` is a form on ``V`` dual and ``U``.
    """
    if not modules:
        raise EasyError("invariant", "at least one module is required")
    source = modules[0].type
    if any(module.type != source for module in modules):
        raise EasyError("invariant", "the modules belong to different algebras")
    if any(sum(charges) for charges in zip(*(m.charge for m in modules), strict=True)):
        return ()
    keys = list(_zero_weight([module.weights for module in modules]))
    equations: dict[tuple[int, Labels], dict[int, int | Fraction]] = {}
    transposed = [[_rows(operator) for operator in module.e] for module in modules]
    for column, key in enumerate(keys):
        for position, index in enumerate(key):
            for i, rows in enumerate(transposed[position]):
                for other, value in rows.get(index, {}).items():
                    target = (*key[:position], other, *key[position + 1 :])
                    row = equations.setdefault((i, target), {})
                    row[column] = row.get(column, 0) + value
    return tuple(
        Invariant(modules, terms, "tensor")
        for terms in _solutions(equations.values(), keys)
    )


# --- Chevalley bases ---------------------------------------------------------


def _smallest(family: str, rank: int) -> Labels:
    """Return the highest weight of the smallest faithful module."""
    last = {("E", 7), ("E", 8), ("F", 4)}
    node = rank - 1 if (family, rank) in last else 0
    return tuple(int(k == node) for k in range(rank))


def smallest_module(family: str, rank: int) -> Module:
    """Return the smallest faithful module of a simple type."""
    RootSystem(family, rank)  # validates the type
    return irrep(LieType([(family, rank)]), _smallest(family, rank))


class ChevalleyBasis:
    """A simple type with integer structure constants.

    ``roots`` lists the positive roots, then the negative ones in the same
    order, as coefficients in the simple roots.  ``constant(a, b)`` is the
    integer ``N`` with ``[x_a, x_b] = N x_(a+b)``.
    """

    def __init__(self, family: str, rank: int) -> None:
        self.family, self.rank = family, rank
        self.type = LieType([(family, rank)])
        positive = [coefficients for coefficients, _ in self.type.positive_roots]
        self.roots: tuple[Labels, ...] = tuple(
            positive + [tuple(-v for v in root) for root in positive]
        )
        self.index = {root: k for k, root in enumerate(self.roots)}
        self._vectors = smallest_module(family, rank).root_vectors
        self._rows: dict[Labels, dict[int, Sparse]] = {}
        self._constants: dict[tuple[Labels, Labels], int] = {}

    def pairing(self, root: Labels, i: int) -> int:
        """Return ``<root, alpha_i^vee>``."""
        return sum(c * self.type.cartan[j][i] for j, c in enumerate(root) if c)

    def coroot(self, root: Labels) -> Labels:
        """Return the coroot as integer coefficients in the simple coroots."""
        lengths = self.type.lengths
        squared = sum(
            (
                Fraction(a * b * self.type.cartan[i][j]) * lengths[j] / 2
                for i, a in enumerate(root)
                for j, b in enumerate(root)
                if a and b
            ),
            Fraction(0),
        )
        return tuple(
            int(c * length / squared) for c, length in zip(root, lengths, strict=True)
        )

    def constant(self, a: Labels, b: Labels) -> int:
        """Return ``N`` in ``[x_a, x_b] = N x_(a+b)``, or 0 if there is no such root."""
        found = self._constants.get((a, b))
        if found is None:
            total = tuple(x + y for x, y in zip(a, b, strict=True))
            if total not in self.index:
                return 0
            # One matrix entry of the commutator decides the constant.
            target = self._vectors[total]
            column, entries = next(iter(target.columns.items()))
            row, value = next(iter(entries.items()))
            image = self._entry(a, b, row, column) - self._entry(b, a, row, column)
            found = int(image / value)
            self._constants[a, b] = found
            self._constants[b, a] = -found
        return found

    def _entry(self, a: Labels, b: Labels, row: int, column: int) -> Fraction:
        if a not in self._rows:
            self._rows[a] = _rows(self._vectors[a])
        left = self._rows[a].get(row, {})
        right = self._vectors[b].columns.get(column, {})
        return sum((v * right[k] for k, v in left.items() if k in right), Fraction(0))

    def bracket(self, first: Sparse, second: Sparse) -> Sparse:
        """Return a bracket; index ``k < rank`` is ``h_k``, then come the roots."""
        r = self.rank
        total: Sparse = {}
        for (i, a), (j, b) in product(first.items(), second.items()):
            if i < r and j < r:
                continue
            if i < r or j < r:
                h, x, sign = (i, j, 1) if i < r else (j, i, -1)
                value = sign * self.pairing(self.roots[x - r], h)
                _add(total, {x: Fraction(1)}, a * b * value)
                continue
            alpha, beta = self.roots[i - r], self.roots[j - r]
            if all(x == -y for x, y in zip(alpha, beta, strict=True)):
                coroot = self.coroot(alpha)
                _add(total, {k: Fraction(c) for k, c in enumerate(coroot) if c}, a * b)
                continue
            constant = self.constant(alpha, beta)
            if constant:
                k = self.index[tuple(x + y for x, y in zip(alpha, beta, strict=True))]
                _add(total, {r + k: Fraction(1)}, a * b * constant)
        return total


_BASES: dict[tuple[str, int], ChevalleyBasis] = {}


def chevalley_basis(family: str, rank: int) -> ChevalleyBasis:
    """Return the Chevalley basis of a simple type; it is computed once."""
    if (family, rank) not in _BASES:
        _BASES[family, rank] = ChevalleyBasis(family, rank)
    return _BASES[family, rank]


def _root_label(root: Labels) -> str:
    letter = "e" if sum(root) > 0 else "f"
    return letter + "".join(str(abs(c)) if abs(c) < 10 else f"({abs(c)})" for c in root)


def split_algebra(name: str) -> LieAlgebra:
    """Return the split real form of a simple type, with integer constants.

    The basis is ``h1, ..., hr``, then a vector for each positive root and
    one for each negative root.  A label lists the coefficients of the root
    in the simple roots, as in ``e1121`` and ``f1121``.
    """
    source = lie_type(name)
    if not source.is_simple:
        raise EasyError("type", "split_algebra needs one simple type")
    basis = chevalley_basis(*source.factors[0])
    size = source.algebra_dimension
    brackets: dict[tuple[int, int], tuple[Fraction, ...]] = {}
    one = Fraction(1)
    for i, j in combinations(range(size), 2):
        found = basis.bracket({i: one}, {j: one})
        if found:
            value = tuple(found.get(k, Fraction(0)) for k in range(size))
            brackets[i, j] = value
            brackets[j, i] = tuple(-entry for entry in value)
    labels = [f"h{k + 1}" for k in range(basis.rank)]
    labels += [_root_label(root) for root in basis.roots]
    return LieAlgebra(brackets, size, name=source.name, labels=labels)
