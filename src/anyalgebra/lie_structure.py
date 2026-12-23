"""Structure theory of a Lie algebra: Cartan subalgebras, roots, type, real form.

Given structure constants and nothing else, this module answers "which Lie
algebra is this?"::

    import anyalgebra.composition as ca
    import anyalgebra.lie_structure as ls
    import anyalgebra.matrix_lie as ml

    g = ml.sl(2, ca.octonions())
    print(ls.identify(g))  # D5, real form so(9,1)

Everything is exact.  :func:`identify` and :func:`simple_ideals` work in any
basis: they read the type from traces over all roots at once and the real form
from exact signatures, so they never need the roots themselves.

:func:`root_decomposition` does return roots, over the Gaussian rationals
``Q(i)``: a compact direction of a real form has imaginary eigenvalues and a
noncompact one real eigenvalues.  It builds the Cartan subalgebra from basis
elements, and sums of two of them, whose adjoint maps are diagonalizable with
eigenvalues that are all rational or all rational multiples of ``i``.  A basis
in which no such elements span a Cartan subalgebra is reported as an error,
not guessed around; :func:`cartan_subalgebra` works for every Lie algebra but
does not give roots.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import combinations, product
from math import isqrt

from anyalgebra import _lie_type
from anyalgebra._lie_type import GaussTest, Ideal
from anyalgebra._polynomials import rational_roots
from anyalgebra.easy import EasyError
from anyalgebra._elimination import eliminate, integral, kernel as _integer_kernel
from anyalgebra.lie import (
    LieAlgebra,
    Vector,
    _readable,
    _Span,
    cartan_matrix,
    inertia,
)

Root = tuple[Fraction, ...]
Square = tuple[tuple[Fraction, ...], ...]


# --- Gaussian rationals ------------------------------------------------------


class Gauss:
    """A complex number with rational real and imaginary parts."""

    __slots__ = ("im", "re")

    def __init__(self, re: int | Fraction = 0, im: int | Fraction = 0) -> None:
        self.re, self.im = Fraction(re), Fraction(im)

    @staticmethod
    def _of(value: object) -> Gauss | None:
        if isinstance(value, Gauss):
            return value
        if type(value) is int or isinstance(value, Fraction):
            return Gauss(value)
        return None

    def __add__(self, other: object) -> Gauss:
        right = self._of(other)
        if right is None:
            return NotImplemented
        return Gauss(self.re + right.re, self.im + right.im)

    __radd__ = __add__

    def __neg__(self) -> Gauss:
        return Gauss(-self.re, -self.im)

    def __sub__(self, other: object) -> Gauss:
        right = self._of(other)
        if right is None:
            return NotImplemented
        return Gauss(self.re - right.re, self.im - right.im)

    def __rsub__(self, other: object) -> Gauss:
        left = self._of(other)
        if left is None:
            return NotImplemented
        return left - self

    def __mul__(self, other: object) -> Gauss:
        right = self._of(other)
        if right is None:
            return NotImplemented
        return Gauss(
            self.re * right.re - self.im * right.im,
            self.re * right.im + self.im * right.re,
        )

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Gauss:
        right = self._of(other)
        if right is None or not right:
            return NotImplemented
        norm = right.re * right.re + right.im * right.im
        return self * Gauss(right.re / norm, -right.im / norm)

    def conjugate(self) -> Gauss:
        """Return the complex conjugate."""
        return Gauss(self.re, -self.im)

    def __eq__(self, other: object) -> bool:
        right = self._of(other)
        if right is None:
            return NotImplemented
        return self.re == right.re and self.im == right.im

    def __hash__(self) -> int:
        return hash((self.re, self.im))

    def __bool__(self) -> bool:
        return bool(self.re or self.im)

    def __str__(self) -> str:
        if not self.im:
            return str(self.re)
        size = abs(self.im)
        imaginary = "i" if size == 1 else f"{size}*i"
        if not self.re:
            return ("-" if self.im < 0 else "") + imaginary
        return f"{self.re} {'-' if self.im < 0 else '+'} {imaginary}"

    def __repr__(self) -> str:
        return f"Gauss({self})"


GaussVector = tuple[Gauss, ...]


# --- rational linear algebra -------------------------------------------------


def _kernel(rows: Sequence[Sequence[Fraction]], width: int) -> list[Vector]:
    """Return a basis of the vectors ``x`` with ``rows @ x == 0``."""
    raw = integral(rows)
    if raw is not None:
        return list(_integer_kernel(eliminate(raw), width))
    reduced: list[list[Fraction]] = []
    pivots: list[int] = []
    for source in rows:
        row = list(source)
        for pivot, other in zip(pivots, reduced, strict=True):
            factor = row[pivot]
            if factor:
                row = [a - factor * b for a, b in zip(row, other, strict=True)]
        pivot = next((index for index, value in enumerate(row) if value), -1)
        if pivot < 0:
            continue
        scale = row[pivot]
        row = [value / scale for value in row]
        for index, other in enumerate(reduced):
            factor = other[pivot]
            if factor:
                reduced[index] = [
                    a - factor * b for a, b in zip(other, row, strict=True)
                ]
        reduced.append(row)
        pivots.append(pivot)
    free = [column for column in range(width) if column not in pivots]
    basis = []
    for column in free:
        vector = [Fraction(0)] * width
        vector[column] = Fraction(1)
        for pivot, row in zip(pivots, reduced, strict=True):
            vector[pivot] = -row[column]
        basis.append(tuple(vector))
    return basis


def _times(a: Square, b: Square) -> Square:
    columns = list(zip(*b, strict=True))
    return tuple(
        tuple(
            sum(
                (x * y for x, y in zip(row, column, strict=True) if x and y),
                Fraction(0),
            )
            for column in columns
        )
        for row in a
    )


def _combine(coefficients: Sequence[Fraction], vectors: Sequence[Vector]) -> Vector:
    total = [Fraction(0)] * len(vectors[0])
    for coefficient, vector in zip(coefficients, vectors, strict=True):
        if coefficient:
            for index, value in enumerate(vector):
                if value:
                    total[index] += coefficient * value
    return tuple(total)


def _restricted(algebra: LieAlgebra, x: Vector, space: Sequence[Vector]) -> Square:
    """Return the matrix of ``ad x`` on an invariant subspace, in its basis."""
    span = _Span(algebra.dimension)
    for vector in space:
        span.add(vector)
    columns = []
    for vector in space:
        found = span.coordinates(algebra.bracket(x, vector))
        if found is None:
            raise EasyError("closure", "the subspace is not invariant")
        columns.append(found)
    return tuple(zip(*columns, strict=True)) if columns else ()


def _rational_sqrt(value: Fraction) -> Fraction | None:
    top, bottom = isqrt(value.numerator), isqrt(value.denominator)
    if top * top == value.numerator and bottom * bottom == value.denominator:
        return Fraction(top, bottom)
    return None


def _eigenspaces(matrix: Square) -> dict[Fraction, list[Vector]] | None:
    """Return the eigenspaces of a matrix that is diagonalizable over Q.

    ``None`` means that the rational eigenspaces do not fill the space.
    """
    size = len(matrix)
    if size == 0:
        return {}
    candidates: set[Fraction] = set()
    for attempt in range(3):
        vector = tuple(Fraction((k + 1) ** (attempt + 1)) for k in range(size))
        span = _Span(size)
        powers = []
        while span.add(vector):
            powers.append(vector)
            vector = tuple(
                sum(
                    (x * y for x, y in zip(row, vector, strict=True) if x and y),
                    Fraction(0),
                )
                for row in matrix
            )
        relation = span.coordinates(vector)
        assert relation is not None
        polynomial = [-value for value in relation] + [Fraction(1)]
        candidates |= set(rational_roots(polynomial))
        found = {}
        total = 0
        for value in sorted(candidates):
            shifted = [
                [entry - (value if r == c else 0) for c, entry in enumerate(row)]
                for r, row in enumerate(matrix)
            ]
            kernel = _kernel(shifted, size)
            if kernel:
                found[value] = kernel
                total += len(kernel)
        if total == size:
            return found
    return None


# --- Cartan subalgebras of any Lie algebra -----------------------------------


def _fitting_null(
    algebra: LieAlgebra, x: Vector, space: Sequence[Vector]
) -> list[Vector]:
    """Return the Fitting null component of ``ad x`` on an invariant subspace."""
    matrix = _restricted(algebra, x, space)
    size = len(space)
    power, reached = matrix, 1
    while reached < size:
        power, reached = _times(power, power), reached * 2
    return [_combine(vector, space) for vector in _kernel(power, size)]


def _is_nilpotent_on(algebra: LieAlgebra, x: Vector, space: Sequence[Vector]) -> bool:
    return len(_fitting_null(algebra, x, space)) == len(space)


def _non_nilpotent(algebra: LieAlgebra, space: Sequence[Vector]) -> Vector | None:
    """Return an element of a subalgebra whose adjoint map there is not nilpotent.

    If every basis element and every sum of two is nilpotent, the subalgebra
    is nilpotent (de Graaf, "Lie Algebras: Theory and Algorithms", 2.4).
    """
    for vector in space:
        if not _is_nilpotent_on(algebra, vector, space):
            return vector
    for first, second in combinations(space, 2):
        total = tuple(a + b for a, b in zip(first, second, strict=True))
        if not _is_nilpotent_on(algebra, total, space):
            return total
    return None


def cartan_subalgebra(algebra: LieAlgebra) -> tuple[Vector, ...]:
    """Return a basis of a Cartan subalgebra of any Lie algebra.

    This is de Graaf's algorithm: descend through Fitting null components
    until the component is nilpotent.  The result is nilpotent and equal to
    its own normalizer.  Its dimension is the rank.
    """
    size = algebra.dimension
    whole = [tuple(Fraction(int(i == j)) for j in range(size)) for i in range(size)]
    x = _non_nilpotent(algebra, whole)
    if x is None:
        return tuple(whole)
    current = _fitting_null(algebra, x, whole)
    while True:
        y = _non_nilpotent(algebra, current)
        if y is None:
            return tuple(current)
        inside = _Span(size)
        for vector in current:
            inside.add(vector)
        for c in range(1, 4 * size + 8):
            candidate = tuple(a + c * (b - a) for a, b in zip(x, y, strict=True))
            smaller = _fitting_null(algebra, candidate, whole)
            if len(smaller) < len(current) and all(
                inside.coordinates(vector) is not None for vector in smaller
            ):
                x, current = candidate, smaller
                break
        else:  # pragma: no cover - only finitely many values of c can fail
            raise EasyError("bound", "no descending element was found")


def rank(algebra: LieAlgebra) -> int:
    """Return the rank: the dimension of a Cartan subalgebra."""
    return len(cartan_subalgebra(algebra))


def radical(algebra: LieAlgebra) -> tuple[Vector, ...]:
    """Return a basis of the solvable radical.

    The radical is the set of ``x`` with ``K(x, y) = 0`` for every ``y`` in
    ``[g, g]``, where ``K`` is the Killing form.
    """
    size = algebra.dimension
    form = algebra.killing_form()
    derived = _Span(size)
    kept = []
    for i, j in combinations(range(size), 2):
        vector = algebra.basis_bracket(i, j)
        if derived.add(vector):
            kept.append(vector)
    rows = [
        [
            sum((form[i][j] * y[j] for j in range(size) if y[j]), Fraction(0))
            for i in range(size)
        ]
        for y in kept
    ]
    return tuple(_kernel(rows, size))


# --- roots -------------------------------------------------------------------


class RootDecomposition:
    """A Cartan subalgebra that splits over ``Q(i)``, with roots and root vectors.

    ``torus`` is the basis ``h_1, ..., h_r`` of the Cartan subalgebra and
    ``kinds[k]`` says whether ``ad h_k`` has ``real`` or ``imaginary``
    eigenvalues.  A root is the tuple of rational numbers ``c_k`` with
    ``alpha(h_k) = c_k`` for a real direction and ``i * c_k`` for an
    imaginary one.  ``vectors[root]`` spans the root space.
    """

    def __init__(
        self,
        algebra: LieAlgebra,
        torus: Sequence[Vector],
        kinds: Sequence[str],
        vectors: dict[Root, GaussVector],
    ) -> None:
        self.algebra = algebra
        self.torus = tuple(torus)
        self.kinds = tuple(kinds)
        self.vectors: dict[Root, GaussVector] = {
            _readable(root): vector for root, vector in vectors.items()
        }
        self.roots: tuple[Root, ...] = tuple(sorted(self.vectors, reverse=True))
        self._set = set(self.roots)
        self.positive: tuple[Root, ...] = tuple(
            root for root in self.roots if next(v for v in root if v) > 0
        )
        positive = set(self.positive)
        sums = {
            tuple(a + b for a, b in zip(first, second, strict=True))
            for first, second in combinations(self.positive, 2)
        } | {tuple(2 * a for a in root) for root in self.positive}
        self.simple: tuple[Root, ...] = tuple(
            root for root in self.positive if root not in sums and root in positive
        )

    @property
    def rank(self) -> int:
        """Return the dimension of the Cartan subalgebra."""
        return len(self.torus)

    @property
    def is_split(self) -> bool:
        """Say whether every root is real, so the algebra is split over Q."""
        return all(
            kind == "real" or all(not root[k] for root in self.roots)
            for k, kind in enumerate(self.kinds)
        )

    def cartan_integer(self, beta: Root, alpha: Root) -> int:
        """Return ``<beta, alpha^vee>`` from the ``alpha``-string through ``beta``."""
        if beta == alpha:
            return 2
        if beta == tuple(-value for value in alpha):
            return -2

        def reach(sign: int) -> int:
            steps = 0
            while (
                tuple(
                    b + sign * (steps + 1) * a for a, b in zip(alpha, beta, strict=True)
                )
                in self._set
            ):
                steps += 1
            return steps

        return reach(-1) - reach(1)

    def cartan_matrix(self) -> tuple[tuple[int, ...], ...]:
        """Return ``a_ij = <alpha_i, alpha_j^vee>`` for the simple roots."""
        return tuple(
            tuple(self.cartan_integer(first, second) for second in self.simple)
            for first in self.simple
        )

    def components(self) -> tuple[tuple[str, int], ...]:
        """Return the simple types of the complexification, as ``(family, rank)``."""
        return classify(self.cartan_matrix())

    @property
    def type(self) -> str:
        """Return the Cartan type of the complexification, such as ``A1+A1``."""
        parts = [f"{family}{size}" for family, size in self.components()]
        central = self.rank - len(self.simple)
        if central:
            parts.append(f"T{central}")
        return "+".join(parts) if parts else "0"

    def summands(self) -> tuple[str, ...]:
        """Return the simple real ideals by name, such as ``("su(2)", "su(2)")``.

        Complex conjugation permutes the simple components of the
        complexification.  A component it preserves is a real form, named
        from the Killing signature of its ideal.  Two components it swaps
        form one complex simple algebra regarded as real, named like
        ``sl(2,C)``.  Larger ranks come first, then the names in order, so
        the answer does not depend on the basis.
        """
        matrix = self.cartan_matrix()
        parts = _components(matrix)
        form = self.algebra.killing_form()
        size = self.algebra.dimension

        def home(root: Root) -> int:
            return next(
                index
                for index, (_, nodes) in enumerate(parts)
                if any(self.cartan_integer(root, self.simple[n]) for n in nodes)
            )

        def conjugate(root: Root) -> Root:
            return tuple(
                -value if kind == "imaginary" else value
                for value, kind in zip(root, self.kinds, strict=True)
            )

        members: dict[int, list[Root]] = {index: [] for index in range(len(parts))}
        for root in self.roots:
            members[home(root)].append(root)
        names: list[tuple[tuple[str, int], str]] = []
        done: set[int] = set()
        for index, ((family, rank_), _) in enumerate(parts):
            if index in done:
                continue
            partner = home(conjugate(members[index][0]))
            done |= {index, partner}
            if partner != index:
                names.append(((family, rank_), _complex_name(family, rank_)))
                continue
            span = _Span(size)
            basis = []
            for root in members[index]:
                e = self.vectors[root]
                h = bracket(self.algebra, e, self.vectors[tuple(-v for v in root)])
                for vector in (e, h):
                    for part in (
                        tuple(value.re for value in vector),
                        tuple(value.im for value in vector),
                    ):
                        if span.add(part):
                            basis.append(part)
            images = [
                [
                    sum((form[i][j] * v[j] for j in range(size) if v[j]), Fraction(0))
                    for i in range(size)
                ]
                for v in basis
            ]
            restricted = [
                [
                    sum((u[i] * image[i] for i in range(size) if u[i]), Fraction(0))
                    for image in images
                ]
                for u in basis
            ]
            positive, negative, _ = inertia(restricted)
            found = real_forms(family, rank_, positive - negative)
            name = " or ".join(found) if found else f"{family}{rank_}"
            names.append(((family, rank_), name))
        return _in_order(names)

    def chevalley_generators(
        self,
    ) -> tuple[tuple[GaussVector, GaussVector, GaussVector], ...]:
        """Return ``(e_i, f_i, h_i)`` for each simple root.

        They satisfy ``[e_i, f_i] = h_i``, ``[h_i, e_j] = a_ji e_j`` and
        ``[h_i, f_j] = -a_ji f_j`` with the matrix of :meth:`cartan_matrix`.
        Coordinates are Gaussian rationals; they are rational when the
        decomposition is split.
        """
        found = []
        for root in self.simple:
            e = self.vectors[root]
            f = self.vectors[tuple(-value for value in root)]
            h = bracket(self.algebra, e, f)
            image = bracket(self.algebra, h, e)
            index = next(k for k, value in enumerate(e) if value)
            factor = Gauss(2) / (image[index] / e[index])
            found.append(
                (e, tuple(value * factor for value in f), tuple(v * factor for v in h))
            )
        return tuple(found)

    def __repr__(self) -> str:
        return (
            f"RootDecomposition({self.algebra.name}, type={self.type}, "
            f"roots={len(self.roots)})"
        )


def bracket(algebra: LieAlgebra, u: Sequence[Gauss], v: Sequence[Gauss]) -> GaussVector:
    """Return the bracket of two vectors with Gaussian rational coordinates."""
    total = [Gauss() for _ in range(algebra.dimension)]
    for i, a in enumerate(u):
        if a:
            for j, b in enumerate(v):
                if b:
                    scale = a * b
                    for k, c in enumerate(algebra.basis_bracket(i, j)):
                        if c:
                            total[k] = total[k] + scale * c
    return tuple(total)


def _split_step(
    algebra: LieAlgebra, x: Vector, spaces: dict[Root, list[Vector]]
) -> tuple[str, dict[Root, list[Vector]]] | None:
    """Refine joint eigenspaces by ``(ad x)^2``; ``None`` if ``x`` does not qualify."""
    refined: dict[Root, list[Vector]] = {}
    signs = set()
    for key, space in spaces.items():
        matrix = _restricted(algebra, x, space)
        found = _eigenspaces(_times(matrix, matrix))
        if found is None:
            return None
        for value, kernel in found.items():
            if value == 0:
                # ad x must vanish, not merely square to zero.
                if any(
                    any(
                        sum(
                            (m * v for m, v in zip(row, vector, strict=True)),
                            Fraction(0),
                        )
                        for row in matrix
                    )
                    for vector in kernel
                ):
                    return None
            else:
                if _rational_sqrt(abs(value)) is None:
                    return None
                signs.add(value > 0)
            refined[(*key, value)] = [_combine(vector, space) for vector in kernel]
    if len(signs) > 1:
        return None
    return ("imaginary" if signs == {False} else "real"), refined


def subalgebra(
    algebra: LieAlgebra, vectors: Iterable[Sequence[int | Fraction]], *, name: str = ""
) -> tuple[LieAlgebra, tuple[Vector, ...]]:
    """Return the subalgebra generated by some elements, with its basis.

    The basis vectors are coordinate vectors in ``algebra``; the structure
    constants of the result refer to that basis.
    """
    span = _Span(algebra.dimension)
    basis: list[Vector] = []
    queue = [tuple(Fraction(value) for value in vector) for vector in vectors]
    while queue:
        candidate = queue.pop(0)
        if len(candidate) != algebra.dimension:
            raise EasyError("shape", "a vector has the wrong number of coordinates")
        if span.add(candidate):
            queue.extend(algebra.bracket(candidate, other) for other in basis)
            basis.append(candidate)
    if not basis:
        raise EasyError("shape", "at least one nonzero element is required")
    brackets = {}
    for i, j in combinations(range(len(basis)), 2):
        found = span.coordinates(algebra.bracket(basis[i], basis[j]))
        assert found is not None
        brackets[(i, j)] = found
        brackets[(j, i)] = tuple(-value for value in found)
    label = name or f"sub({algebra.name})"
    return LieAlgebra(brackets, len(basis), name=label), tuple(basis)


def root_decomposition(
    algebra: LieAlgebra, *, torus: Sequence[Vector] = (), kind: str = ""
) -> RootDecomposition:
    """Return a Cartan subalgebra with its roots and root vectors.

    The algebra must be reductive.  See the module description for the
    elements the search considers and the error it raises otherwise.
    ``torus`` lists commuting elements that the Cartan subalgebra must
    contain, such as a Cartan subalgebra of a subalgebra.  ``kind`` can ask
    for only ``"real"`` directions, which gives a split Cartan subalgebra, or
    only ``"imaginary"`` ones, which gives a compact one.
    """
    if kind not in ("", "real", "imaginary"):
        raise EasyError("split", "kind must be 'real' or 'imaginary' when given")
    size = algebra.dimension
    spaces: dict[Root, list[Vector]] = {
        (): [tuple(Fraction(int(i == j)) for j in range(size)) for i in range(size)]
    }
    required = [tuple(Fraction(value) for value in vector) for vector in torus]
    torus = []
    kinds: list[str] = []
    chosen = _Span(size)
    for vector in required:
        step = None
        if chosen.coordinates(vector) is None:
            step = _split_step(algebra, vector, spaces)
        if step is None:
            raise EasyError(
                "split", "a required element is dependent or not diagonalizable"
            )
        chosen.add(vector)
        torus.append(vector)
        kinds.append(step[0])
        spaces = step[1]
    test = GaussTest(algebra)
    while True:
        zero = (Fraction(0),) * len(torus)
        centralizer = spaces[zero]
        if len(centralizer) == len(torus):
            break
        candidates: Iterable[Vector] = (
            *centralizer,
            *(
                tuple(a + b for a, b in zip(first, second, strict=True))
                for first, second in combinations(centralizer, 2)
            ),
            *(
                tuple(a - b for a, b in zip(first, second, strict=True))
                for first, second in combinations(centralizer, 2)
            ),
        )
        for candidate in candidates:
            if chosen.coordinates(candidate) is not None or not test(candidate):
                continue
            step = _split_step(algebra, candidate, spaces)
            if step is not None and kind in ("", step[0]):
                chosen.add(candidate)
                torus.append(candidate)
                kinds.append(step[0])
                spaces = step[1]
                break
        else:
            raise EasyError(
                "split",
                f"no Cartan subalgebra of {algebra.name} that splits over Q(i) was "
                "found among the basis elements and sums of two of them",
            )
    vectors: dict[Root, GaussVector] = {}
    units = [Gauss(1) if kind == "real" else Gauss(0, 1) for kind in kinds]
    for key, space in spaces.items():
        if not any(key):
            continue
        lengths = [_rational_sqrt(abs(value)) for value in key]
        matrices = [_restricted(algebra, x, space) for x in torus]
        count = 0
        active = [k for k, value in enumerate(key) if value]
        for pattern in product((1, -1), repeat=len(active)):
            images = [
                tuple(Gauss(int(i == j)) for j in range(len(space)))
                for i in range(len(space))
            ]
            for sign, k in zip(pattern, active, strict=True):
                length = lengths[k]
                assert length is not None
                eigenvalue = units[k] * (sign * length)
                images = [
                    tuple(
                        (
                            sum(
                                (
                                    Gauss(m) * v
                                    for m, v in zip(row, vector, strict=True)
                                    if m
                                ),
                                Gauss(),
                            )
                            / eigenvalue
                            + vector[r]
                        )
                        for r, row in enumerate(matrices[k])
                    )
                    for vector in images
                ]
                images = [vector for vector in images if any(vector)]
            if not images:
                continue
            count += 1
            root = [Fraction(0)] * len(key)
            for sign, k in zip(pattern, active, strict=True):
                length = lengths[k]
                assert length is not None
                root[k] = sign * length
            local = images[0]
            vectors[tuple(root)] = tuple(
                sum((local[j] * Gauss(space[j][k]) for j in range(len(space))), Gauss())
                for k in range(size)
            )
        if count != len(space):
            raise EasyError(
                "reductive", f"{algebra.name} has a root space of dimension above one"
            )
    return RootDecomposition(algebra, torus, kinds, vectors)


# --- classification ----------------------------------------------------------


def classify(matrix: Sequence[Sequence[int]]) -> tuple[tuple[str, int], ...]:
    """Return the simple types of a Cartan matrix, largest component first.

    Each component is named from its Dynkin diagram.  ``B2`` is used for the
    type that is also ``C2``, and ``A1``, ``A3`` for ``B1`` and ``D3``.
    """
    found = [kind for kind, _ in _components(matrix)]
    return tuple(sorted(found, key=lambda item: (-item[1], item[0])))


def _components(
    matrix: Sequence[Sequence[int]],
) -> list[tuple[tuple[str, int], list[int]]]:
    size = len(matrix)
    seen: set[int] = set()
    found = []
    for start in range(size):
        if start in seen:
            continue
        component = [start]
        for node in component:
            component += [
                other
                for other in range(size)
                if other != node and matrix[node][other] and other not in component
            ]
        seen |= set(component)
        found.append((_component_type(matrix, component), component))
    return found


def _complex_name(family: str, size: int) -> str:
    classical = {
        "A": f"sl({size + 1},C)",
        "B": f"so({2 * size + 1},C)",
        "C": f"sp({2 * size},C)",
        "D": f"so({2 * size},C)",
    }
    return classical.get(family, f"{family.lower()}{size}(C)")


def _component_type(
    matrix: Sequence[Sequence[int]], nodes: Sequence[int]
) -> tuple[str, int]:
    size = len(nodes)
    neighbours = {i: [j for j in nodes if j != i and matrix[i][j]] for i in nodes}
    bonds = {(i, j): matrix[i][j] * matrix[j][i] for i in nodes for j in neighbours[i]}
    strongest = max(bonds.values(), default=1)
    if strongest == 3:
        return ("G", 2)
    if strongest == 2:
        i, j = next(pair for pair, value in bonds.items() if value == 2)
        if size == 2:
            return ("B", 2)
        if len(neighbours[i]) == 2 and len(neighbours[j]) == 2:
            return ("F", 4)
        end, inner = (i, j) if len(neighbours[i]) == 1 else (j, i)
        # |a_ij| = 2 says that root i is the long one of the pair.
        return ("C" if abs(matrix[end][inner]) == 2 else "B", size)
    branch = [i for i in nodes if len(neighbours[i]) == 3]
    if not branch:
        return ("A", size)
    arms = []
    for first in neighbours[branch[0]]:
        length, previous, node = 1, branch[0], first
        while len(neighbours[node]) == 2:
            previous, node = node, next(n for n in neighbours[node] if n != previous)
            length += 1
        arms.append(length)
    arms.sort()
    if arms[:2] == [1, 1]:
        return ("D", size)
    return ("E", size)


def _real_forms(family: str, size: int) -> dict[int, list[str]]:
    """Return the real forms of a simple type, keyed by character.

    The character is the number of noncompact minus the number of compact
    directions.  Two forms can share a character, such as ``so(12,6)`` and
    ``so*(18)``; then both names are listed.
    """
    forms: dict[int, list[str]] = {}

    def add(character: int, name: str) -> None:
        forms.setdefault(character, []).append(name)

    def orthogonal(total: int) -> None:
        for q in range(total // 2 + 1):
            p = total - q
            character = p * q - (p * (p - 1) + q * (q - 1)) // 2
            add(character, f"so({p})" if q == 0 else f"so({p},{q})")

    if family == "A":
        n = size + 1
        for q in range(n // 2 + 1):
            p = n - q
            if (p, q) != (1, 1):  # su(1,1) is sl(2,R), listed below
                add(1 - (p - q) ** 2, f"su({p})" if q == 0 else f"su({p},{q})")
        add(size, f"sl({n},R)")
        if n % 2 == 0 and n > 2:
            add(-n - 1, f"su*({n})")
    elif family == "B":
        orthogonal(2 * size + 1)
    elif family == "C":
        add(size, f"sp({2 * size},R)")
        for q in range(size // 2 + 1):
            p = size - q
            character = 4 * p * q - p * (2 * p + 1) - q * (2 * q + 1)
            add(character, f"sp({p})" if q == 0 else f"sp({p},{q})")
    elif family == "D":
        orthogonal(2 * size)
        add(-size, f"so*({2 * size})")
    else:
        table = {
            ("G", 2): (-14, 2),
            ("F", 4): (-52, -20, 4),
            ("E", 6): (-78, -26, -14, 2, 6),
            ("E", 7): (-133, -25, -5, 7),
            ("E", 8): (-248, -24, 8),
        }
        name = f"{family.lower()}{size}"
        for character in table[(family, size)]:
            compact = character == min(table[(family, size)])
            add(character, name if compact else f"{name}({character})")
    return forms


def real_forms(family: str, size: int, character: int) -> tuple[str, ...]:
    """Return the names of the real forms of a simple type with a character."""
    if (family, size) not in {("G", 2), ("F", 4), ("E", 6), ("E", 7), ("E", 8)}:
        cartan_matrix(family, size)
    return tuple(_real_forms(family, size).get(character, ()))


def _orthogonal_type(n: int) -> list[str]:
    small = {0: [], 1: [], 2: ["U1"], 3: ["A1"], 4: ["A1", "A1"], 5: ["B2"], 6: ["A3"]}
    if n in small:
        return small[n]
    return [f"B{n // 2}" if n % 2 else f"D{n // 2}"]


def _unitary_type(n: int) -> list[str]:
    return [f"A{n - 1}"] if n > 1 else []


def _symplectic_type(n: int) -> list[str]:
    return {0: [], 1: ["A1"], 2: ["B2"]}.get(n, [f"C{n}"])


_EXCEPTIONAL_COMPACT = {
    "g2(2)": "A1+A1",
    "f4(4)": "C3+A1",
    "f4(-20)": "B4",
    "e6(6)": "C4",
    "e6(2)": "A5+A1",
    "e6(-14)": "D5+U1",
    "e6(-26)": "F4",
    "e7(7)": "A7",
    "e7(-5)": "D6+A1",
    "e7(-25)": "E6+U1",
    "e8(8)": "D8",
    "e8(-24)": "E7+A1",
    "g2": "G2",
    "f4": "F4",
    "e6": "E6",
    "e7": "E7",
    "e8": "E8",
}


def maximal_compact(name: str) -> str:
    """Return the type of the maximal compact subalgebra of a named real form.

    ``name`` is a name as :func:`real_forms` and :func:`identify` give it,
    such as ``so(9,1)``, ``su*(6)`` or ``e6(-26)``.  The answer is a type
    such as ``B4`` or ``D5+U1``, from Helgason's table of symmetric spaces.
    """
    if name in _EXCEPTIONAL_COMPACT:
        return _EXCEPTIONAL_COMPACT[name]
    head, _, tail = name.rstrip(")").partition("(")
    arguments = tail.split(",")
    try:
        numbers = [int(value) for value in arguments if value != "R"]
    except ValueError:
        numbers = []
    real = arguments[-1] == "R"
    parts: list[str] | None = None
    if head == "su" and len(numbers) == 1:
        parts = _unitary_type(numbers[0])
    elif head == "su" and len(numbers) == 2:
        parts = [*_unitary_type(numbers[0]), *_unitary_type(numbers[1]), "U1"]
    elif head == "sl" and real and len(numbers) == 1:
        parts = _orthogonal_type(numbers[0])
    elif head == "su*" and len(numbers) == 1 and numbers[0] % 2 == 0:
        parts = _symplectic_type(numbers[0] // 2)
    elif head == "so" and len(numbers) in (1, 2):
        parts = [part for n in numbers for part in _orthogonal_type(n)]
    elif (head == "so*" and len(numbers) == 1 and numbers[0] % 2 == 0) or (
        head == "sp" and real and len(numbers) == 1 and numbers[0] % 2 == 0
    ):
        parts = [*_unitary_type(numbers[0] // 2), "U1"]
    elif head == "sp" and not real and len(numbers) in (1, 2):
        parts = [part for n in numbers for part in _symplectic_type(n)]
    if parts is None:
        raise EasyError("type", f"{name!r} is not a recognized real form")
    return "+".join(parts) if parts else "0"


def _in_order(names: Iterable[tuple[tuple[str, int], str]]) -> tuple[str, ...]:
    ordered = sorted(names, key=lambda item: (-item[0][1], item[0][0], item[1]))
    return tuple(name for _, name in ordered)


def _summands(ideals: Iterable[Ideal]) -> tuple[str, ...]:
    names = []
    for ideal in ideals:
        family, size = ideal.kind
        for character in ideal.characters:
            found = real_forms(family, size, character)
            names.append((ideal.kind, " or ".join(found)))
        names += [(ideal.kind, _complex_name(family, size))] * ideal.complex_pairs
    return _in_order(names)


def _type(ideals: Iterable[Ideal]) -> str:
    kinds = [ideal.kind for ideal in ideals for _ in range(ideal.copies)]
    kinds.sort(key=lambda kind: (-kind[1], kind[0]))
    return "+".join(f"{family}{size}" for family, size in kinds) or "0"


def simple_ideals(algebra: LieAlgebra) -> tuple[Ideal, ...]:
    """Return the ideals of a semisimple algebra that are simple over ``Q``.

    Each has its ``basis`` inside the algebra, its own structure constants as
    ``algebra``, the complex type ``kind`` with the number ``copies`` of such
    components, the Killing ``characters`` of its real forms, and the number
    ``complex_pairs`` of complex algebras regarded as real.
    """
    return _lie_type.simple_ideals(algebra)


def cartan_type(algebra: LieAlgebra) -> str:
    """Return the Cartan type of a semisimple algebra, such as ``E6`` or ``A1+A1``.

    The type is that of the complexification.  Any basis will do.
    """
    return _type(simple_ideals(algebra))


def identify(algebra: LieAlgebra) -> str:
    """Name a semisimple real Lie algebra from its structure constants.

    The answer gives the Cartan type of the complexification and the real
    form of each simple ideal, read off the Killing signature, as in
    ``E6, real form e6(-26)`` or ``A1+A1, real form sl(2,C)``.  It is the
    same in every basis of the algebra.
    """
    ideals = simple_ideals(algebra)
    return f"{_type(ideals)}, real form " + " + ".join(_summands(ideals))


# --- any Lie algebra: Levi decomposition -------------------------------------


def _basis_of(vectors: Iterable[Vector], size: int) -> tuple[Vector, ...]:
    span = _Span(size)
    return tuple(vector for vector in vectors if span.add(vector))


def _products(
    algebra: LieAlgebra, first: Sequence[Vector], second: Sequence[Vector]
) -> tuple[Vector, ...]:
    """Return a basis of the span of all brackets of two subspaces."""
    return _basis_of(
        (algebra.bracket(x, y) for x in first for y in second), algebra.dimension
    )


def _units(size: int) -> tuple[Vector, ...]:
    return tuple(tuple(Fraction(int(i == j)) for j in range(size)) for i in range(size))


def derived_series(algebra: LieAlgebra) -> tuple[int, ...]:
    """Return the dimensions of ``g, [g, g], ...`` until they stop falling."""
    current = _units(algebra.dimension)
    found = [len(current)]
    while current:
        current = _products(algebra, current, current)
        if len(current) == found[-1]:
            break
        found.append(len(current))
    return tuple(found)


def lower_central_series(algebra: LieAlgebra) -> tuple[int, ...]:
    """Return the dimensions of ``g, [g, g], [g, [g, g]], ...`` until they stay."""
    whole = current = _units(algebra.dimension)
    found = [len(current)]
    while current:
        current = _products(algebra, whole, current)
        if len(current) == found[-1]:
            break
        found.append(len(current))
    return tuple(found)


def nilradical(algebra: LieAlgebra) -> tuple[Vector, ...]:
    """Return a basis of the largest nilpotent ideal.

    By Lie's theorem the eigenvalues of ``ad x`` for ``x`` in the radical are
    linear in ``x``, and the nilradical is where all of them vanish.  For a
    generic ``y`` in the radical they are read off from the functionals
    ``x -> trace(ad x (ad y)^k)``.  The result always contains the
    nilradical; it is returned once every basis element of it is seen to act
    nilpotently, which proves equality.
    """
    size = algebra.dimension
    solvable = radical(algebra)
    if not solvable:
        return ()
    adjoints = [_restricted(algebra, x, _units(size)) for x in solvable]
    for attempt in range(1, 40):
        y = [Fraction((k + 1) ** attempt % 101 + 1) for k in range(len(solvable))]
        generic = tuple(
            tuple(
                sum((c * m[i][j] for c, m in zip(y, adjoints, strict=True)), _NOUGHT)
                for j in range(size)
            )
            for i in range(size)
        )
        power = _units(size)
        rows = []
        for _ in range(size + 1):
            columns = list(zip(*power, strict=True))
            rows.append(
                [
                    sum(
                        (
                            a * b
                            for row, column in zip(m, columns, strict=True)
                            for a, b in zip(row, column, strict=True)
                            if a and b
                        ),
                        _NOUGHT,
                    )
                    for m in adjoints
                ]
            )
            power = _times(power, generic)
        found = tuple(_combine(v, solvable) for v in _kernel(rows, len(solvable)))
        # The eigenvalues are linear, so a basis is enough.
        if all(_is_nilpotent_on(algebra, x, _units(size)) for x in found):
            return found
    raise EasyError(
        "bound", "no generic element of the radical was found"
    )  # pragma: no cover - only finitely many choices can fail


_NOUGHT = Fraction(0)


def _complement(space: Sequence[Vector], size: int) -> tuple[Vector, ...]:
    """Return unit vectors that extend a basis of a subspace to the whole space."""
    span = _Span(size)
    for vector in space:
        span.add(vector)
    return tuple(unit for unit in _units(size) if span.add(unit))


def _solve(
    rows: Sequence[Sequence[Fraction]], right: Sequence[Fraction], width: int
) -> list[Fraction]:
    """Return one solution of a consistent linear system."""
    raw = integral([(*row, value) for row, value in zip(rows, right, strict=True)])
    assert raw is not None
    pivots = eliminate(raw)
    if width in pivots:  # pragma: no cover - Levi's theorem forbids it
        raise EasyError("levi", "the lifting equations have no solution")
    found = [Fraction(0)] * width
    for column in sorted(pivots, reverse=True):
        row = pivots[column]
        total = Fraction(row.get(width, 0))
        for k, value in row.items():
            if column < k < width and found[k]:
                total -= value * found[k]
        found[column] = total / row[column]
    return found


def levi_subalgebra(algebra: LieAlgebra) -> tuple[Vector, ...]:
    """Return a basis of a semisimple subalgebra that complements the radical.

    Levi's theorem says that there is one, unique up to an inner
    automorphism.  A complement of the radical is corrected through the
    derived series of the radical, one abelian quotient and one linear system
    at a time (de Graaf, "Lie Algebras: Theory and Algorithms", 4.13).
    """
    size = algebra.dimension
    layer = radical(algebra)
    lifted = list(_complement(layer, size))
    count = len(lifted)
    if not layer or not lifted:
        return tuple(lifted)
    # The structure constants of the quotient by the radical.
    span = _Span(size)
    for vector in (*lifted, *layer):
        span.add(vector)
    constants: dict[tuple[int, int], Vector] = {}
    for i, j in combinations(range(count), 2):
        found = span.coordinates(algebra.bracket(lifted[i], lifted[j]))
        assert found is not None
        constants[i, j] = found[:count]
    while layer:
        below = _products(algebra, layer, layer)
        inner = _Span(size)
        for vector in below:
            inner.add(vector)
        fresh = tuple(vector for vector in layer if inner.add(vector))
        width = len(fresh)
        # Coordinates of a vector of ``layer`` modulo ``below``.
        frame = _Span(size)
        for vector in (*below, *fresh):
            frame.add(vector)

        def modulo(
            vector: Vector, frame: _Span = frame, skip: int = len(below)
        ) -> Vector:
            found = frame.coordinates(vector)
            assert found is not None
            return found[skip:]

        action = [[modulo(algebra.bracket(x, y)) for y in fresh] for x in lifted]
        rows: list[list[Fraction]] = []
        right: list[Fraction] = []
        for (i, j), c in constants.items():
            defect = algebra.bracket(lifted[i], lifted[j])
            expected = _combine(c, lifted)
            missing = modulo(
                tuple(b - a for a, b in zip(defect, expected, strict=True))
            )
            for k in range(width):
                row = [Fraction(0)] * (count * width)
                for s in range(width):
                    row[j * width + s] += action[i][s][k]
                    row[i * width + s] -= action[j][s][k]
                for m, value in enumerate(c):
                    row[m * width + k] -= value
                rows.append(row)
                right.append(missing[k])
        solution = _solve(rows, right, count * width)
        for i in range(count):
            shift = _combine(solution[i * width : (i + 1) * width], fresh)
            lifted[i] = tuple(a + b for a, b in zip(lifted[i], shift, strict=True))
        layer = below
    return tuple(lifted)


class Structure:
    """What :func:`structure` found: the semisimple and the solvable part.

    ``levi`` and ``radical`` are bases inside ``algebra`` whose spans add up
    to it; ``nilradical`` spans the largest nilpotent ideal.  ``semisimple``
    is the Levi subalgebra as a Lie algebra of its own, or ``None``.
    """

    def __init__(self, algebra: LieAlgebra) -> None:
        self.algebra = algebra
        self.radical = radical(algebra)
        self.levi = levi_subalgebra(algebra)
        self.nilradical = nilradical(algebra)
        self.semisimple: LieAlgebra | None = None
        self.levi_name = "0"
        if self.levi:
            self.semisimple = _lie_type._restrict(
                algebra, self.levi, f"levi({algebra.name})"
            )
            self.levi_name = identify(self.semisimple)

    @property
    def is_semisimple(self) -> bool:
        """Say whether the radical is zero."""
        return not self.radical

    @property
    def is_solvable(self) -> bool:
        """Say whether the Levi subalgebra is zero."""
        return not self.levi

    @property
    def is_nilpotent(self) -> bool:
        """Say whether the algebra is its own nilradical."""
        return len(self.nilradical) == self.algebra.dimension

    @property
    def is_reductive(self) -> bool:
        """Say whether the radical is the center."""
        return len(self.radical) == self.algebra.center_dimension()

    def show(self) -> str:
        """Describe the parts, one per line."""
        kind = (
            "abelian"
            if not self.algebra.derived_dimension()
            else "semisimple"
            if self.is_semisimple
            else "reductive"
            if self.is_reductive
            else "nilpotent"
            if self.is_nilpotent
            else "solvable"
            if self.is_solvable
            else "neither semisimple nor solvable"
        )
        return "\n".join(
            [
                f"{self.algebra.name}: dimension {self.algebra.dimension}, {kind}",
                f"  semisimple part: {self.levi_name}, dimension {len(self.levi)}",
                f"  radical: dimension {len(self.radical)}",
                f"  nilradical: dimension {len(self.nilradical)}",
            ]
        )

    def __repr__(self) -> str:
        return (
            f"Structure({self.algebra.name}, levi={self.levi_name}, "
            f"radical={len(self.radical)})"
        )


def structure(algebra: LieAlgebra) -> Structure:
    """Split any Lie algebra into a semisimple subalgebra and its radical."""
    return Structure(algebra)


# --- comparing two Lie algebras ----------------------------------------------


def derivation_dimension(algebra: LieAlgebra) -> int:
    """Return the dimension of the algebra of derivations."""
    size = algebra.dimension
    # D x_a = sum_b d[a, b] x_b, and D[x_i, x_j] = [D x_i, x_j] + [x_i, D x_j].
    rows = []
    for i, j in combinations(range(size), 2):
        for k in range(size):
            row: dict[int, Fraction] = {}
            for m, c in algebra._cells.get((i, j), ()):
                row[m * size + k] = row.get(m * size + k, _NOUGHT) + c
            for m in range(size):
                for a, b, sign in ((i, j, 1), (j, i, -1)):
                    c = algebra.basis_bracket(m, b)[k]
                    if c:
                        key = a * size + m
                        row[key] = row.get(key, _NOUGHT) - sign * c
            if any(row.values()):
                rows.append(row)
    dense = (
        [row.get(column, _NOUGHT) for column in range(size * size)] for row in rows
    )
    raw = integral(dense)
    assert raw is not None
    return size * size - len(eliminate(raw))


def invariants(algebra: LieAlgebra) -> dict[str, object]:
    """Return numbers and names that isomorphic real Lie algebras share.

    Two algebras with different invariants are not isomorphic.  Equal
    invariants prove an isomorphism only for reductive algebras.
    """
    found = Structure(algebra)
    return {
        "dimension": algebra.dimension,
        "center": algebra.center_dimension(),
        "derived series": derived_series(algebra),
        "lower central series": lower_central_series(algebra),
        "semisimple part": found.levi_name,
        "radical": len(found.radical),
        "nilradical": len(found.nilradical),
        "killing signature": algebra.killing_signature(),
        "derivations": derivation_dimension(algebra),
    }


def is_isomorphic(first: LieAlgebra, second: LieAlgebra) -> bool | None:
    """Decide whether two Lie algebras are isomorphic over the real numbers.

    The answer is ``True`` or ``False`` when it is proved and ``None`` when
    the invariants agree but do not decide, which can only happen if the
    algebras are not reductive or share a name with two real forms, such as
    ``so(12,6) or so*(18)``.
    """
    if first.dimension != second.dimension:
        return False
    cheap = [
        (g.killing_signature(), g.center_dimension(), g.derived_dimension())
        for g in (first, second)
    ]
    if cheap[0] != cheap[1]:
        return False
    if first.is_semisimple():
        names = (identify(first), identify(second))
        if names[0] != names[1]:
            return False
        ambiguous = {"so(12,6) or so*(18)", "su(9,5) or su*(14)"}
        return None if any(text in names[0] for text in ambiguous) else True
    if invariants(first) != invariants(second):
        return False
    parts = (Structure(first), Structure(second))
    return True if parts[0].is_reductive and parts[1].is_reductive else None


def isomorphism(first: LieAlgebra, second: LieAlgebra) -> Square:
    """Return an explicit isomorphism of two algebras that are split over ``Q``.

    Row ``i`` is the image of basis element ``i`` of ``first`` in the basis
    of ``second``.  Chevalley generators are sent to Chevalley generators
    along an isomorphism of the Dynkin diagrams, and every bracket is checked.
    """
    if first.dimension != second.dimension:
        raise EasyError("isomorphism", "the dimensions differ")
    parts = tuple(root_decomposition(g, kind="real") for g in (first, second))
    if not all(part.is_split and part.rank == len(part.simple) for part in parts):
        raise EasyError(
            "isomorphism", "an explicit map needs two semisimple algebras split over Q"
        )
    matrices = [part.cartan_matrix() for part in parts]
    order = _matching(*matrices)
    if order is None:
        raise EasyError(
            "isomorphism", f"the types {parts[0].type} and {parts[1].type} differ"
        )
    generators = [
        [
            [tuple(value.re for value in vector) for vector in triple]
            for triple in part.chevalley_generators()
        ]
        for part in parts
    ]
    size = first.dimension
    span = _Span(size)
    pairs: list[tuple[Vector, Vector]] = []
    queue = [
        (generators[0][i][k], generators[1][order[i]][k])
        for i in range(len(order))
        for k in range(2)
    ]
    seeds = list(queue)
    while queue:
        source, image = queue.pop(0)
        if span.add(source):
            pairs.append((source, image))
            queue += [
                (first.bracket(a, source), second.bracket(b, image)) for a, b in seeds
            ]
    rows = []
    for unit in _units(size):
        found = span.coordinates(unit)
        assert found is not None
        rows.append(_combine(found, [image for _, image in pairs]))
    images = tuple(rows)
    for i, j in combinations(range(size), 2):
        if second.bracket(images[i], images[j]) != _combine(
            first.basis_bracket(i, j), images
        ):  # pragma: no cover - contradicts the isomorphism theorem
            raise EasyError("isomorphism", "the map does not preserve the bracket")
    return images


def _matching(
    first: Sequence[Sequence[int]], second: Sequence[Sequence[int]]
) -> tuple[int, ...] | None:
    """Return a renumbering that turns one Cartan matrix into another."""
    size = len(first)
    if size != len(second) or classify(first) != classify(second):
        return None
    # Visit connected nodes in a row, so that wrong choices fail early.
    visit: list[int] = []
    for start in range(size):
        if start not in visit:
            visit.append(start)
            for node in visit:
                visit += [k for k in range(size) if first[node][k] and k not in visit]

    def extend(chosen: dict[int, int]) -> dict[int, int] | None:
        if len(chosen) == size:
            return chosen
        node = visit[len(chosen)]
        for candidate in range(size):
            if candidate not in chosen.values() and all(
                first[node][k] == second[candidate][image]
                and first[k][node] == second[image][candidate]
                for k, image in chosen.items()
            ):
                found = extend({**chosen, node: candidate})
                if found is not None:
                    return found
        return None

    found = extend({})
    return None if found is None else tuple(found[k] for k in range(size))
