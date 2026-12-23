"""Subalgebras, branching rules and chains for complex Lie algebras.

An :class:`Embedding` of ``h`` in ``g`` is a projection matrix that sends
weights of ``g`` to weights of ``h``.  Branching a representation projects
its weights and decomposes the result::

    import anyalgebra.branching as ab
    import anyalgebra.weights as aw

    E6 = aw.lie_type("E6")
    step = ab.regular(E6, 0, extended=False)  # D5+U1
    print(step.target.name, "|", step.show((1, 0, 0, 0, 0, 0)))

Projection matrices come from these constructions:

* regular subalgebras, from the Dynkin diagram or the extended diagram
  (Borel and de Siebenthal);
* a subalgebra of ``sl``, ``so`` or ``sp`` given by a representation;
* the principal ``A1`` and the two foldings ``E6 > F4`` and ``D4 > G2``;
* any subalgebra given by explicit elements of a Lie algebra, through
  :mod:`anyalgebra.lie_structure`.

The nonregular exceptional entries that those constructions do not generate
are a finite catalog of standard projection data, checked by exact character
restriction, dimensions, and embedding indices. :func:`explore` displays the
catalog, finds one or all bounded paths, and states its completeness boundary.

Nodes of a diagram count from zero in the Bourbaki numbering; the extra node
of an extended diagram has the number ``rank``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import pairwise, permutations
from math import gcd, isqrt, lcm

import anyalgebra.lie_structure as ls
import anyalgebra.real_forms as rf
from anyalgebra._chambers import Chambers
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra, _readable, _Span, cartan_matrix, inverse
from anyalgebra.weights import Character, LieType, Number, Weight, lie_type

Row = tuple[Fraction, ...]

PRIMES = (2, 3, 5)


# --- diagrams ----------------------------------------------------------------


def canonical_order(
    matrix: Sequence[Sequence[int]],
) -> list[tuple[tuple[str, int], list[int]]]:
    """Return the simple types of a Cartan matrix with their nodes renumbered.

    Each component comes with its nodes listed in the Bourbaki order of its
    type, so that the submatrix in that order is the standard Cartan matrix.
    """
    found = []
    for (family, size), nodes in ls._components(matrix):
        standard = cartan_matrix(family, size)
        for order in permutations(nodes):
            if all(
                matrix[order[i]][order[j]] == standard[i][j]
                for i in range(size)
                for j in range(size)
            ):
                found.append(((family, size), list(order)))
                break
        else:  # pragma: no cover - classify and cartan_matrix agree
            raise EasyError("type", "the diagram does not match its type")
    return found


class Embedding:
    """A subalgebra ``target`` of ``source``, as a projection of weights."""

    def __init__(
        self,
        source: LieType,
        target: LieType,
        projection: Sequence[Sequence[Number]],
        label: str = "",
        *,
        identifier: str | None = None,
        kind: str = "custom",
        conjugacy_class: str | None = None,
    ) -> None:
        rows = tuple(tuple(Fraction(v) for v in row) for row in projection)
        if len(rows) != target.rank or any(len(row) != source.rank for row in rows):
            raise EasyError("shape", "the projection does not fit the two types")
        self.source, self.target, self.projection = source, target, rows
        self.label = label or f"{source.name} > {target.name}"
        self.identifier = identifier or self.label
        self.kind = kind
        self.conjugacy_class = conjugacy_class
        self._types: tuple[str, ...] = ()

    def project(self, weight: Sequence[Number]) -> Weight:
        """Return the weight of the subalgebra that a weight restricts to."""
        return _readable(
            sum((p * w for p, w in zip(row, weight, strict=True) if p), Fraction(0))
            for row in self.projection
        )

    @cached_property
    def _chambers(self) -> Chambers | None:
        return Chambers.of(self.source, self.target, self.projection)

    def _project(self, weight: Sequence[Number]) -> Weight:
        return tuple(
            sum((p * w for p, w in zip(row, weight, strict=True) if p), Fraction(0))
            for row in self.projection
        )

    def branch(self, highest: Sequence[Number]) -> Character:
        """Return the content of a representation restricted to the subalgebra.

        For a subalgebra of equal rank whose roots are roots of the source,
        the cost depends on the number of dominant weights and not on the
        dimension; see :mod:`anyalgebra._chambers`.
        """
        chambers = self._chambers
        if chambers is not None and chambers.worthwhile(highest):
            return self.target.decompose(chambers.project(highest))
        image_counts = self.source._lattice.project(
            highest, self.projection, self.target.semisimple_rank
        )
        if image_counts is not None:
            return self.target.decompose(image_counts)
        projected: Character = {}
        for weight, multiplicity in self.source.character(highest).items():
            image = self._project(weight)
            projected[image] = projected.get(image, 0) + multiplicity
        return self.target.decompose(projected)

    def show(self, highest: Sequence[Number]) -> str:
        """Return a branching rule as text, such as ``27 = 16(1) + 10(-2) + 1(4)``."""
        return (
            f"{self.source.label(highest)} = {self.target.show(self.branch(highest))}"
        )

    @property
    def types(self) -> tuple[str, ...]:
        """Return the type names along the embedding, source first.

        A single step gives ``(source, target)``; a composite built with
        :meth:`then` lists every intermediate type.
        """
        return self._types or (self.source.name, self.target.name)

    def then(self, other: Embedding) -> Embedding:
        """Return the composite with a further embedding into the target.

        The composite's label lists the types along the way, such as
        ``E6 > D5+U1 > A4+U1+U1``, as for a path found by :func:`explore`;
        its identifier joins the identifiers of the steps, which name each
        embedding exactly.
        """
        if other.source != self.target:
            raise EasyError("shape", "the second embedding starts from another type")
        rows = [
            [
                sum(
                    (a * self.projection[k][j] for k, a in enumerate(row) if a),
                    Fraction(0),
                )
                for j in range(self.source.rank)
            ]
            for row in other.projection
        ]
        types = (*self.types, *other.types[1:])
        found = Embedding(
            self.source,
            other.target,
            rows,
            " > ".join(types),
            identifier=f"{self.identifier}/{other.identifier}",
            kind="composite",
        )
        found._types = types
        return found

    def index(self) -> tuple[Fraction, ...]:
        """Return the embedding index of each simple factor of the subalgebra.

        The Dynkin index of a restricted representation is the index of the
        representation times this number.  The source must be simple.
        """
        first = [0] * self.source.rank
        first[0] = 1
        content = self.branch(first)
        whole = self.source.index(first)
        found = []
        for offset, (family, size) in zip(
            self.target.offsets, self.target.factors, strict=True
        ):
            single = LieType([(family, size)])
            total = Fraction(0)
            for weight, count in content.items():
                piece = weight[offset : offset + size]
                others = self.target.dimension(weight) // single.dimension(piece)
                total += count * others * single.index(piece)
            found.append(total / whole)
        return _readable(found)

    def __repr__(self) -> str:
        return f"Embedding({self.label})"


def _assemble(
    source: LieType,
    pieces: Sequence[tuple[tuple[str, int], Sequence[Sequence[Number]]]],
    charges: Sequence[Sequence[Number]],
    label: str = "",
) -> Embedding:
    """Build an embedding from rows grouped by simple factor, then charge rows."""
    order = sorted(
        range(len(pieces)), key=lambda k: (-pieces[k][0][1], pieces[k][0][0])
    )
    factors = [pieces[k][0] for k in order]
    rows = [row for k in order for row in pieces[k][1]] + list(charges)
    return Embedding(source, LieType(factors, len(charges)), rows, label)


def _simple(source: LieType) -> None:
    if not source.is_simple:
        raise EasyError("type", "a simple type is required; see on_factor")


def marks(source: LieType) -> tuple[int, ...]:
    """Return the coefficients of the highest root in the simple roots."""
    _simple(source)
    return source.positive_roots[-1][0]


def _primitive(row: Sequence[Fraction]) -> list[Fraction]:
    scale = lcm(*(value.denominator for value in row))
    whole = [int(value * scale) for value in row]
    common = gcd(*whole) or 1
    return [Fraction(value, common) for value in whole]


def regular(source: LieType, node: int, *, extended: bool = True) -> Embedding:
    """Return the regular subalgebra obtained by deleting one node.

    With ``extended`` the node is deleted from the extended diagram and the
    result is semisimple of the same rank.  Without it the node is deleted
    from the ordinary diagram and replaced by a ``U1`` whose charge is the
    coefficient of that simple root, scaled to coprime integers.
    """
    _simple(source)
    size = source.rank
    last = size + 1 if extended else size
    if not 0 <= node < last:
        raise EasyError("shape", f"{source.name} has no node {node} to delete")
    theta = marks(source)
    lengths = source.lengths
    # Each kept node is a root: (coefficients, row of the projection).
    unit = [[Fraction(int(i == j)) for j in range(size)] for i in range(size)]
    nodes = [(tuple(int(i == j) for j in range(size)), unit[i]) for i in range(size)]
    if extended:
        nodes.append(
            (
                tuple(-m for m in theta),
                [-Fraction(theta[i]) * lengths[i] / 2 for i in range(size)],
            )
        )
    kept = [entry for index, entry in enumerate(nodes) if index != node]

    def form(a: Sequence[int], b: Sequence[int]) -> Fraction:
        return sum(
            (
                a[i] * b[j] * source.cartan[i][j] * lengths[j] / 2
                for i in range(size)
                for j in range(size)
                if a[i] and b[j]
            ),
            Fraction(0),
        )

    matrix = [[int(2 * form(a, b) / form(b, b)) for b, _ in kept] for a, _ in kept]
    pieces = [
        (kind, [kept[index][1] for index in order])
        for kind, order in canonical_order(matrix)
    ]
    charges = []
    if not extended:
        charges.append(
            _primitive([source.inverse_cartan[j][node] for j in range(size)])
        )
    where = f"node {node}" + (" of the extended diagram" if extended else "")
    found = _assemble(source, pieces, charges)
    found.label = f"{source.name} > {found.target.name} ({where})"
    suffix = "extended" if extended else "levi"
    found.identifier = f"{source.name}.{suffix}.node{node}.{found.target.name}"
    found.kind = suffix
    return found


def on_factor(source: LieType, position: int, inner: Embedding) -> Embedding:
    """Apply an embedding to one simple factor of a larger type."""
    family, size = source.factors[position]
    if inner.source != LieType([(family, size)]):
        raise EasyError("shape", "the embedding does not start from that factor")
    offset = source.offsets[position]

    def widen(row: Sequence[Fraction], start: int) -> list[Fraction]:
        full = [Fraction(0)] * source.rank
        full[start : start + len(row)] = row
        return full

    pieces = []
    for k, (factor, start) in enumerate(
        zip(source.factors, source.offsets, strict=True)
    ):
        if k != position:
            identity = [
                [Fraction(int(i == j)) for j in range(factor[1])]
                for i in range(factor[1])
            ]
            pieces.append((factor, [widen(row, start) for row in identity]))
    inner_rank = inner.target.semisimple_rank
    for start, factor in zip(inner.target.offsets, inner.target.factors, strict=True):
        rows = inner.projection[start : start + factor[1]]
        pieces.append((factor, [widen(row, offset) for row in rows]))
    # The charges already present come first, then the new ones, so that
    # along a chain the U1 charges are listed oldest first.
    charges = []
    for k in range(source.abelian):
        full = [Fraction(0)] * source.rank
        full[source.semisimple_rank + k] = Fraction(1)
        charges.append(full)
    charges += [widen(row, offset) for row in inner.projection[inner_rank:]]
    found = _assemble(source, pieces, charges)
    found.label = f"{source.name} > {found.target.name} (factor {position})"
    found.identifier = f"{source.name}.factor{position}.{inner.identifier}"
    found.kind = inner.kind
    found.conjugacy_class = inner.conjugacy_class
    return found


# --- special subalgebras -----------------------------------------------------


def principal_sl2(source: LieType) -> Embedding:
    """Return the principal ``A1``: every simple root restricts to its root."""
    _simple(source)
    size = source.rank
    row = [
        2 * sum((source.inverse_cartan[i][j] for j in range(size)), Fraction(0))
        for i in range(size)
    ]
    exceptional_class = {"G2": "i", "F4": "ii", "E7": "iii", "E8": "v"}
    class_name = exceptional_class.get(source.name)
    identifier = (
        f"{source.name}.A1.{class_name}"
        if class_name is not None
        else f"{source.name}.A1.principal"
    )
    return Embedding(
        source,
        lie_type("A1"),
        [row],
        f"{source.name} > A1 (principal)",
        identifier=identifier,
        kind="principal",
        conjugacy_class=class_name or "principal",
    )


_FOLDINGS = {
    "E6": ("F4", ((1,), (3,), (2, 4), (0, 5))),
    "D4": ("G2", ((0, 2, 3), (1,))),
}


def folding(source: LieType) -> Embedding:
    """Return the subalgebra fixed by a diagram symmetry: ``E6 > F4``, ``D4 > G2``."""
    if source.name not in _FOLDINGS:
        raise EasyError("type", f"no folding is recorded for {source.name}")
    name, orbits = _FOLDINGS[source.name]
    rows = [[int(j in orbit) for j in range(source.rank)] for orbit in orbits]
    return Embedding(
        source,
        lie_type(name),
        rows,
        f"{source.name} > {name} (folding)",
        identifier=f"{source.name}.{name}.folding",
        kind="folding",
    )


def _defining_weights(target: LieType, count: int) -> list[Weight]:
    first = [Fraction(0)] * target.rank
    first[0] = Fraction(1)
    found = [tuple(first)]
    for k in range(count - 1):
        root = target.simple_roots[k]
        found.append(tuple(a - b for a, b in zip(found[-1], root, strict=True)))
    return found


def via_representation(
    sub: LieType, highest: Sequence[Sequence[Number]], into: str = "auto"
) -> Embedding:
    """Return the embedding in ``sl``, ``so`` or ``sp`` given by a representation.

    ``highest`` lists the highest weights of the summands of an
    ``N``-dimensional representation ``V``.  The image lies in ``sl(N)``; it
    lies in ``so(N)`` when every summand is real and in ``sp(N)`` when every
    summand is pseudoreal, and ``into="auto"`` picks the smallest of these.
    The projection is fixed by sending the weights of the defining
    representation to the weights of ``V``.
    """
    if sub.abelian:
        raise EasyError("type", "a semisimple subalgebra is required")
    weights: list[Weight] = []
    kinds = set()
    for top in highest:
        kinds.add(sub.reality(top))
        for weight, count in sub.character(top).items():
            weights += [weight] * count
    total = len(weights)
    if into == "auto":
        into = "so" if kinds == {"real"} else "sp" if kinds == {"pseudoreal"} else "sl"
    if into == "sl":
        name, count = f"A{total - 1}", total - 1
    elif into == "so" and kinds == {"real"}:
        name, count = (f"B{total // 2}" if total % 2 else f"D{total // 2}"), total // 2
    elif into == "sp" and kinds == {"pseudoreal"}:
        name, count = f"C{total // 2}", total // 2
    else:
        raise EasyError(
            "type", f"the representation does not preserve the form of {into}({total})"
        )
    target = lie_type(name)
    weights.sort(key=lambda weight: (sub.height(weight), weight), reverse=True)
    defining = _defining_weights(target, count)
    basis = inverse(list(zip(*defining, strict=True)))
    rows = [
        [
            sum((weights[k][r] * basis[k][j] for k in range(count)), Fraction(0))
            for j in range(count)
        ]
        for r in range(sub.rank)
    ]
    first = [0] * target.rank
    first[0] = 1
    found = Embedding(
        target,
        sub,
        rows,
        f"{name} > {sub.name} (by representation)",
        identifier=f"{name}.representation.{sub.name}",
        kind="representation",
    )
    projected: Character = {}
    for weight, multiplicity in target.character(first).items():
        image = found.project(weight)
        projected[image] = projected.get(image, 0) + multiplicity
    expected: Character = {}
    for weight in weights:
        expected[weight] = expected.get(weight, 0) + 1
    if projected != expected:  # pragma: no cover - guards the construction
        raise EasyError("type", "the representation does not define an embedding")
    return found


# --- explicit subalgebras ----------------------------------------------------


def from_subalgebra(
    algebra: LieAlgebra, vectors: Iterable[Sequence[Number]]
) -> Embedding:
    """Return the embedding of a subalgebra given by explicit elements.

    ``vectors`` are coordinate vectors that generate a semisimple subalgebra
    of a semisimple ``algebra``.  A Cartan subalgebra of the subalgebra is
    extended to one of the whole algebra, and the projection matrix
    expresses the coroots of the one in the coroots of the other.  Nothing
    is looked up: the rule follows from the structure constants.
    """
    sub, basis = ls.subalgebra(algebra, vectors)
    inner = ls.root_decomposition(sub)
    torus = [
        tuple(
            sum((c * basis[k][i] for k, c in enumerate(element) if c), Fraction(0))
            for i in range(algebra.dimension)
        )
        for element in inner.torus
    ]
    outer = ls.root_decomposition(algebra, torus=torus)
    if len(inner.simple) != inner.rank or len(outer.simple) != outer.rank:
        raise EasyError("semisimple", "both algebras must be semisimple")

    def coroots(found: ls.RootDecomposition) -> list[tuple[ls.Gauss, ...]]:
        return [h for _, _, h in found.chevalley_generators()]

    def lifted(vector: Sequence[ls.Gauss]) -> tuple[ls.Gauss, ...]:
        return tuple(
            sum((c * basis[k][i] for k, c in enumerate(vector) if c), ls.Gauss())
            for i in range(algebra.dimension)
        )

    def flat(vector: Sequence[ls.Gauss]) -> tuple[Fraction, ...]:
        return tuple(v.re for v in vector) + tuple(v.im for v in vector)

    span = _Span(2 * algebra.dimension)
    big = coroots(outer)
    for vector in big:
        span.add(flat(vector))
    raw = []
    for vector in coroots(inner):
        found = span.coordinates(flat(lifted(vector)))
        if found is None:  # pragma: no cover - the torus was extended
            raise EasyError("closure", "a coroot leaves the Cartan subalgebra")
        raw.append(found)
    outer_order = canonical_order(outer.cartan_matrix())
    inner_order = canonical_order(inner.cartan_matrix())
    outer_order.sort(key=lambda item: (-item[0][1], item[0][0]))
    columns = [node for _, nodes in outer_order for node in nodes]
    source = LieType([kind for kind, _ in outer_order])
    pieces = [
        (kind, [[raw[node][column] for column in columns] for node in nodes])
        for kind, nodes in inner_order
    ]
    found_embedding = _assemble(source, pieces, [])
    found_embedding.label = f"{algebra.name} > {sub.name} (explicit)"
    found_embedding.identifier = f"{source.name}.explicit.{found_embedding.target.name}"
    found_embedding.kind = "explicit"
    return found_embedding


# --- maximal subalgebras, chains and regular subalgebras ---------------------

# Dynkin-label projections for the nonregular maximal connected reductive
# embeddings of the exceptional complex algebras.  The rows use Bourbaki
# numbering.  They were independently converted from the standard orthogonal
# coordinate descriptions used in the Weyl-character literature and checked
# against Slansky's branching tables.  The tests verify full character
# restriction, dimensions, and Dynkin indices.  The roman A1 classes follow
# Testerman's conventional labels.
_EXCEPTIONAL_SPECIAL: dict[
    str, tuple[tuple[str, tuple[tuple[int, ...], ...], str, str | None], ...]
] = {
    "F4": (
        (
            "A1+G2",
            ((4, 8, 6, 4), (1, 0, 1, 0), (0, 1, 0, 0)),
            "F4.A1+G2",
            None,
        ),
    ),
    "E6": (
        (
            "C4",
            (
                (0, 2, 1, 2, 1, 0),
                (1, 0, 0, 0, 0, 1),
                (0, 0, 1, 0, 1, 0),
                (0, 0, 0, 1, 0, 0),
            ),
            "E6.C4",
            None,
        ),
        (
            "A2",
            ((2, 4, 5, 9, 5, 2), (2, 1, 2, 0, 2, 2)),
            "E6.A2",
            None,
        ),
        (
            "G2",
            ((2, 1, 2, 0, 2, 2), (0, 1, 1, 3, 1, 0)),
            "E6.G2",
            None,
        ),
        (
            "A2+G2",
            (
                (2, 1, 2, 2, 1, 0),
                (0, 1, 1, 2, 2, 2),
                (0, 1, 1, 0, 1, 0),
                (0, 0, 0, 1, 0, 0),
            ),
            "E6.A2+G2",
            None,
        ),
    ),
    "E7": (
        (
            "C3+G2",
            (
                (2, 1, 2, 2, 1, 0, 0),
                (0, 1, 1, 2, 2, 2, 0),
                (0, 0, 0, 0, 0, 0, 1),
                (0, 1, 1, 1, -1, 0, 0),
                (0, 0, 0, 0, 1, 0, 0),
            ),
            "E7.C3+G2",
            None,
        ),
        (
            "F4+A1",
            (
                (0, 1, 0, 0, 0, 0, 0),
                (0, 0, 0, 1, 0, 0, 0),
                (0, 0, 1, 0, 1, 0, 0),
                (1, 0, 0, 0, 0, 1, 0),
                (2, 3, 4, 6, 5, 4, 3),
            ),
            "E7.F4+A1",
            None,
        ),
        (
            "A1+A1",
            ((4, 4, 6, 6, 0, 2, 2), (6, 9, 12, 18, 15, 10, 5)),
            "E7.A1+A1",
            None,
        ),
        (
            "G2+A1",
            (
                (1, 0, 3, 4, 4, 3, 1),
                (-1, 0, -2, -2, -2, -2, -1),
                (4, 7, 8, 12, 9, 6, 3),
            ),
            "E7.G2+A1",
            None,
        ),
        (
            "A2",
            ((4, 7, 9, 11, 7, 6, 0), (4, 4, 6, 11, 10, 6, 6)),
            "E7.A2",
            None,
        ),
        (
            "A1",
            ((26, 37, 50, 72, 57, 40, 21),),
            "E7.A1.iv",
            "iv",
        ),
    ),
    "E8": (
        (
            "F4+G2",
            (
                (0, 0, 0, 0, 0, 0, 0, 1),
                (0, 0, 0, 0, 0, 0, 1, 0),
                (0, 1, 1, 2, 2, 2, 0, 0),
                (2, 1, 2, 2, 1, 0, 0, 0),
                (0, 1, 1, 1, -1, 0, 0, 0),
                (0, 0, 0, 0, 1, 0, 0, 0),
            ),
            "E8.F4+G2",
            None,
        ),
        (
            "A2+A1",
            (
                (-2, 0, -3, -2, -2, -2, -3, -2),
                (1, 0, 3, 4, 4, 4, 3, 1),
                (10, 16, 20, 30, 24, 18, 12, 6),
            ),
            "E8.A2+A1",
            None,
        ),
        (
            "B2",
            ((4, 3, 8, 9, 5, 4, 3, 0), (4, 10, 8, 16, 16, 12, 8, 6)),
            "E8.B2",
            None,
        ),
        (
            "A1",
            ((72, 106, 142, 210, 172, 132, 90, 46),),
            "E8.A1.vi",
            "vi",
        ),
        (
            "A1",
            ((60, 88, 118, 174, 142, 108, 74, 38),),
            "E8.A1.vii",
            "vii",
        ),
    ),
}


def _exceptional_specials(source: LieType, *, a1: bool) -> list[Embedding]:
    """Return the tabulated nonregular exceptional embeddings."""
    found = []
    for target, rows, identifier, conjugacy_class in _EXCEPTIONAL_SPECIAL.get(
        source.name, ()
    ):
        if (target == "A1") != a1:
            continue
        found.append(
            Embedding(
                source,
                lie_type(target),
                rows,
                f"{source.name} > {target} (special"
                + (f", class {conjugacy_class}" if conjugacy_class else "")
                + ")",
                identifier=identifier,
                kind="special",
                conjugacy_class=conjugacy_class,
            )
        )
    return found


def _linear_tensor_subalgebras(source: LieType) -> list[Embedding]:
    """Return ``sl(a) + sl(b)`` in ``sl(ab)`` for every factorization."""
    family, size = source.factors[0]
    if family != "A":
        return []
    degree = size + 1
    found = []
    for left in range(2, isqrt(degree) + 1):
        if degree % left:
            continue
        right = degree // left
        factors = sorted(
            (("A", right - 1), ("A", left - 1)),
            key=lambda factor: (-factor[1], factor[0]),
        )
        sub = LieType(factors)
        highest = []
        for _, rank in factors:
            highest.extend([1] + [0] * (rank - 1))
        step = via_representation(sub, [highest], "sl")
        step.label = f"{source.name} > {sub.name} (tensor product)"
        step.identifier = f"{source.name}.tensor.{sub.name}"
        step.kind = "tensor"
        found.append(step)
    return found


def _odd_orthogonal_sums(source: LieType) -> list[Embedding]:
    """Return ``so(2p+1) + so(2q+1)`` in ``so(2p+2q+2)``."""
    family, size = source.factors[0]
    if family != "D":
        return []
    found = []
    for left in range(1, (size - 1) // 2 + 1):
        right = size - 1 - left
        if left > right:
            continue
        raw = [
            (("A", 1), 2) if value == 1 else (("B", value), 1)
            for value in (right, left)
        ]
        raw.sort(key=lambda item: (-item[0][1], item[0][0]))
        sub = LieType([factor for factor, _ in raw])
        summands = []
        offset = 0
        for factor, defining_label in raw:
            weight = [0] * sub.rank
            weight[offset] = defining_label
            summands.append(weight)
            offset += factor[1]
        step = via_representation(sub, summands, "so")
        step.label = f"{source.name} > {sub.name} (odd orthogonal sum)"
        step.identifier = f"{source.name}.odd-sum.{sub.name}"
        step.kind = "direct-sum"
        found.append(step)
    return found


def _weight_identifier(highest: Sequence[int]) -> str:
    return "-".join(str(value) for value in highest)


def _square_subalgebras(source: LieType) -> list[Embedding]:
    """Return the exterior- and symmetric-square ``A``-series embeddings."""
    family, source_rank = source.factors[0]
    if family != "A":
        return []
    degree = source_rank + 1
    found = []
    for target_rank in range(2, source_rank + 1):
        target = lie_type(f"A{target_rank}")
        candidates = (
            (
                target_rank * (target_rank + 1) // 2,
                (0, 1, *(0 for _ in range(target_rank - 2))),
                "exterior-square",
            ),
            (
                (target_rank + 1) * (target_rank + 2) // 2,
                (2, *(0 for _ in range(target_rank - 1))),
                "symmetric-square",
            ),
        )
        for dimension, highest, kind in candidates:
            if dimension != degree:
                continue
            step = via_representation(target, [highest], "sl")
            step.label = f"{source.name} > {target.name} ({kind})"
            step.identifier = (
                f"{source.name}.{kind}.{target.name}.{_weight_identifier(highest)}"
            )
            step.kind = kind
            found.append(step)
    return found


def _orthogonal_module(
    dimension: int,
) -> tuple[tuple[tuple[str, int], ...], tuple[int, ...]] | None:
    """Return a canonical simple type and its defining ``so(dimension)`` module."""
    if dimension == 3:
        return (("A", 1),), (2,)
    if dimension == 4:
        # so(4) is not simple; its tensor embeddings factor through a larger
        # simple form-tensor subgroup and are therefore not maximal.
        return None
    if dimension == 5:
        return (("B", 2),), (1, 0)
    if dimension == 6:
        return (("A", 3),), (0, 1, 0)
    if dimension >= 7 and dimension % 2:
        rank = (dimension - 1) // 2
        return (("B", rank),), (1, *(0 for _ in range(rank - 1)))
    if dimension >= 8:
        rank = dimension // 2
        return (("D", rank),), (1, *(0 for _ in range(rank - 1)))
    return None


def _symplectic_module(
    dimension: int,
) -> tuple[tuple[tuple[str, int], ...], tuple[int, ...]] | None:
    """Return a canonical simple type and its defining ``sp(dimension)`` module."""
    if dimension < 2 or dimension % 2:
        return None
    if dimension == 2:
        return (("A", 1),), (1,)
    rank = dimension // 2
    return (("C", rank),), (1, *(0 for _ in range(rank - 1)))


def _tensor_step(
    source: LieType,
    left: tuple[tuple[tuple[str, int], ...], tuple[int, ...]],
    right: tuple[tuple[tuple[str, int], ...], tuple[int, ...]],
    *,
    into: str,
    kind: str,
) -> Embedding:
    factors = (*left[0], *right[0])
    highest = (*left[1], *right[1])
    target = LieType(factors)
    step = via_representation(target, [highest], into)
    step.label = f"{source.name} > {target.name} ({kind})"
    step.identifier = f"{source.name}.{kind}.{target.name}"
    step.kind = kind
    return step


def _form_tensor_subalgebras(source: LieType) -> list[Embedding]:
    """Return the parameterized orthogonal and symplectic tensor families."""
    family, rank = source.factors[0]
    if family not in ("B", "C", "D"):
        return []
    degree = 2 * rank + int(family == "B")
    found = []

    if family in ("B", "D"):
        for left_dimension in range(3, isqrt(degree) + 1):
            if degree % left_dimension:
                continue
            right_dimension = degree // left_dimension
            left = _orthogonal_module(left_dimension)
            right = _orthogonal_module(right_dimension)
            if left is not None and right is not None:
                found.append(
                    _tensor_step(
                        source,
                        left,
                        right,
                        into="so",
                        kind="orthogonal-tensor",
                    )
                )

    if family == "D":
        for left_dimension in range(2, isqrt(degree) + 1, 2):
            if degree % left_dimension:
                continue
            right_dimension = degree // left_dimension
            left = _symplectic_module(left_dimension)
            right = _symplectic_module(right_dimension)
            if left is not None and right is not None:
                found.append(
                    _tensor_step(
                        source,
                        left,
                        right,
                        into="so",
                        kind="symplectic-tensor",
                    )
                )

    if family == "C":
        for orthogonal_dimension in range(3, degree + 1):
            if degree % orthogonal_dimension:
                continue
            symplectic_dimension = degree // orthogonal_dimension
            orthogonal = _orthogonal_module(orthogonal_dimension)
            symplectic = _symplectic_module(symplectic_dimension)
            if orthogonal is not None and symplectic is not None:
                found.append(
                    _tensor_step(
                        source,
                        orthogonal,
                        symplectic,
                        into="sp",
                        kind="orthogonal-symplectic-tensor",
                    )
                )
    return found


# Abnormal simple irreducible embeddings absent from the generic regular,
# form, square, tensor-product, and direct-sum constructions.  Every entry is
# rebuilt from the exact target character by via_representation rather than
# storing a hand-written projection matrix.  Together with the parameterized
# families above, this covers the published rank-fifteen benchmark.  A fully
# automatic Weyl-dimension enumeration above that benchmark remains separate.
_CLASSICAL_IRREDUCIBLE: dict[str, tuple[tuple[str, tuple[int, ...], str], ...]] = {
    "A5": (("A2", (2, 0), "sl"),),
    "B7": (("A3", (1, 0, 1), "so"),),
    "C7": (("C3", (0, 0, 1), "sp"),),
    "C8": (("C2", (1, 1), "sp"),),
    "D4": (("A2", (1, 1), "so"),),
    "D5": (("C2", (2, 0), "so"),),
    "D7": (
        ("C3", (0, 1, 0), "so"),
        ("C2", (0, 2), "so"),
        ("G2", (0, 1), "so"),
    ),
    "D8": (("B4", (0, 0, 0, 1), "so"),),
    "A9": (("A2", (3, 0), "sl"),),
    "A14": (
        ("A2", (4, 0), "sl"),
        ("A2", (2, 1), "sl"),
    ),
    "A15": (("D5", (0, 0, 0, 1, 0), "sl"),),
    "B10": (
        ("B3", (0, 1, 0), "so"),
        ("C3", (2, 0, 0), "so"),
    ),
    "B13": (
        ("A2", (2, 2), "so"),
        ("B3", (2, 0, 0), "so"),
        ("C4", (0, 1, 0, 0), "so"),
    ),
    "C10": (("A5", (0, 0, 1, 0, 0), "sp"),),
    "D10": (("A3", (0, 2, 0), "so"),),
    "D12": (("A4", (1, 0, 0, 1), "so"),),
    "D13": (("F4", (0, 0, 0, 1), "so"),),
    "D14": (("D4", (0, 1, 0, 0), "so"),),
}


def _classical_irreducibles(source: LieType) -> list[Embedding]:
    """Build the abnormal table of special irreducible classical embeddings."""
    found = []
    for target_name, highest, into in _CLASSICAL_IRREDUCIBLE.get(source.name, ()):
        target = lie_type(target_name)
        step = via_representation(target, [highest], into)
        if step.source != source:  # pragma: no cover - guards table maintenance
            raise EasyError(
                "type",
                f"{target_name} representation {highest} embeds in "
                f"{step.source.name}, not {source.name}",
            )
        weight_id = _weight_identifier(highest)
        step.label = (
            f"{source.name} > {target.name} (irreducible highest weight {highest})"
        )
        step.identifier = f"{source.name}.irreducible.{target.name}.{weight_id}"
        step.kind = "irreducible"
        found.append(step)
    return found


def _classical_specials(source: LieType) -> list[Embedding]:
    return (
        _linear_tensor_subalgebras(source)
        + _odd_orthogonal_sums(source)
        + _classical_irreducibles(source)
        + _square_subalgebras(source)
        + _form_tensor_subalgebras(source)
    )


_PRINCIPAL_MAXIMAL = {("A", 2), ("G", 2), ("F", 4), ("E", 7), ("E", 8)}


def _maximal_simple(source: LieType) -> list[Embedding]:
    family, size = source.factors[0]
    found = []
    for node, mark in enumerate(marks(source)):
        if mark in PRIMES:
            found.append(regular(source, node))
        if mark == 1:
            found.append(regular(source, node, extended=False))
    if source.name in _FOLDINGS and source.name == "E6":
        found.append(folding(source))
    found.extend(_exceptional_specials(source, a1=False))
    special: list[tuple[str, list[list[int]], str]] = []
    if family == "A" and size >= 3:
        total = size + 1
        special.append((f"B{total // 2}" if total % 2 else f"D{total // 2}", [], "sl"))
        if total % 2 == 0:
            special.append((f"C{total // 2}", [], "sl"))
    if family == "D":
        special.append((f"B{size - 1}", [[0] * (size - 1)], "so"))
    if source.name == "B3":
        special.append(("G2", [], "so"))
    for name, extra, into in special:
        try:
            sub = lie_type(name)
            first = [1] + [0] * (sub.rank - 1)
            step = via_representation(sub, [first, *extra], into)
            step.label = f"{source.name} > {sub.name} (defining form)"
            step.identifier = f"{source.name}.form.{sub.name}"
            step.kind = "defining-form"
            found.append(step)
        except EasyError:
            continue
    found.extend(_classical_specials(source))
    if (
        (family, size) in _PRINCIPAL_MAXIMAL
        or (family == "B" and size != 3)
        or family == "C"
    ):
        found.append(principal_sl2(source))
    found.extend(_exceptional_specials(source, a1=True))
    return found


def maximal_subalgebras(source: LieType) -> list[Embedding]:
    """Return maximal subalgebras, one step down, with their projections.

    For an exceptional simple source this is the complete catalog of maximal
    connected reductive complex subalgebras.  For classical factors it
    includes regular and Levi embeddings, defining-form families, linear
    tensor products, odd-orthogonal direct sums, parameterized square and
    form-tensor families, the abnormal special irreducible table through rank
    fifteen, and maximal principal ``A1`` embeddings.  Other simple
    irreducible classical embeddings can be built with
    :func:`via_representation` or :func:`from_subalgebra`; automatic
    Weyl-dimension enumeration above the benchmark is not yet performed.
    :func:`catalog_coverage` reports this boundary programmatically.

    Two subalgebras of the same type that restrict the adjoint
    representation in the same way are listed once.  They are related by an
    automorphism, which may be an outer one, as for the three ``A3+U1`` in
    ``D4``.
    """
    found = []
    for position, factor in enumerate(source.factors):
        single = LieType([factor])
        adjoint = single.highest_root()
        seen = set()
        for inner in _maximal_simple(single):
            content = inner.branch(adjoint)
            # Charges are compared up to sign: a dual pair of embeddings is one entry.
            rank = inner.target.semisimple_rank
            signature = (
                inner.target.key,
                tuple(
                    sorted(
                        (w[:rank], tuple(abs(c) for c in w[rank:]), n)
                        for w, n in content.items()
                    )
                ),
            )
            if signature in seen:
                continue
            seen.add(signature)
            lifted = inner if source.is_simple else on_factor(source, position, inner)
            lifted.label = inner.label
            found.append(lifted)
    return found


def chains(source: LieType, target: LieType, max_steps: int = 4) -> list[Embedding]:
    """Return the chains of maximal subalgebras from one type down to another.

    Each result is the composite embedding; its ``label`` records the path.
    Only the subalgebras of :func:`maximal_subalgebras` are used as steps.
    New code should prefer :func:`explore`, which retains distinct routes,
    selects one route without enumerating all of them, and displays coverage.
    """
    found: list[Embedding] = []
    seen: set[tuple[object, tuple[Row, ...]]] = set()

    def descend(current: Embedding | None, here: LieType, steps: int) -> None:
        if here.key == target.key and current is not None:
            signature = (here.key, tuple(sorted(current.projection)))
            if signature not in seen:
                seen.add(signature)
                found.append(current)
            return
        if steps == 0 or here.rank < target.rank:
            return
        if here.algebra_dimension <= target.algebra_dimension:
            return
        for step in maximal_subalgebras(here):
            path = f"{here.name} > {step.target.name}"
            composite = step if current is None else current.then(step)
            composite.label = (
                path if current is None else (f"{current.label} > {step.target.name}")
            )
            descend(composite, step.target, steps - 1)

    descend(None, source, max_steps)
    return found


@dataclass(frozen=True)
class CatalogCoverage:
    """What the automatic maximal-subalgebra catalog claims to cover."""

    complete: bool
    scope: str
    summary: str
    partial: tuple[str, ...] = ()
    separate_projects: tuple[str, ...] = (
        "real representation types and invariant reality structures",
        "real-form compatibility for noncompact forms without a certified table",
        "disconnected groups",
        "finite subgroups",
    )

    def show(self) -> str:
        """Render the coverage claim and its independent boundaries."""
        state = "complete" if self.complete else "partial"
        lines = [f"Coverage: {state}: {self.summary}"]
        if self.partial:
            lines.append("Partial: " + "; ".join(self.partial))
        if self.separate_projects:
            lines.append("Not covered here: " + "; ".join(self.separate_projects))
        return "\n".join(lines)


_REAL_FORM_SOURCE = (
    "de Graaf and Marrani, J. Phys. A 53 (2020) 155203, doi:10.1088/1751-8121/ab7c8c"
)


# Tables 133 and 134 of de Graaf--Marrani. Direct-sum factors are written in
# the same order as the target LieType in this module, rather than the order
# used in the paper. An absent row in one of these complete E8 tables is a
# negative compatibility result, not missing local data.
_E8_REAL_FORM_ROWS: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    "e8(8)": {
        "E8.extended.node4.A4+A4": (
            (
                "su(5) + su(1,4)",
                "su(1,4) + su(1,4)",
                "su(2,3) + su(2,3)",
                "sl(5,R) + sl(5,R)",
            ),
            "R",
        ),
        "E8.extended.node0.D8": (("so(16)", "so(8,8)", "so*(16)"), "R"),
        "E8.extended.node1.A8": (("su(1,8)", "su(4,5)", "sl(9,R)"), "R"),
        "E8.extended.node6.E6+A2": (
            (
                "e6(6) + sl(3,R)",
                "e6(-14) + su(3)",
                "e6(2) + su(1,2)",
            ),
            "R",
        ),
        "E8.extended.node7.E7+A1": (
            ("e7(-5) + su(2)", "e7(7) + sl(2,R)"),
            "R",
        ),
        "E8.B2": (("so(2,3)", "so(4,1)"), "S"),
        "E8.A2+A1": (
            (
                "su(1,2) + su(2)",
                "su(3) + sl(2,R)",
                "su(1,2) + sl(2,R)",
                "sl(3,R) + sl(2,R)",
            ),
            "S",
        ),
        "E8.F4+G2": (("f4(-20) + g2", "f4(4) + g2(2)"), "S"),
        "E8.A1.v": (("sl(2,R)",), "S"),
        "E8.A1.vi": (("sl(2,R)",), "S"),
        "E8.A1.vii": (("sl(2,R)",), "S"),
    },
    "e8(-24)": {
        "E8.extended.node4.A4+A4": (
            ("su(1,4) + su(2,3)", "su(5) + su(2,3)"),
            "R",
        ),
        "E8.extended.node0.D8": (("so(4,12)", "so*(16)"), "R"),
        "E8.extended.node1.A8": (("su(3,6)", "su(2,7)"), "R"),
        "E8.extended.node6.E6+A2": (
            (
                "e6(2) + su(3)",
                "e6(-14) + su(1,2)",
                "e6 + su(1,2)",
                "e6(-26) + sl(3,R)",
            ),
            "R",
        ),
        "E8.extended.node7.E7+A1": (
            (
                "e7(-5) + su(2)",
                "e7 + su(2)",
                "e7(-25) + sl(2,R)",
            ),
            "R",
        ),
        "E8.A2+A1": (("sl(3,R) + su(2)",), "S"),
        "E8.F4+G2": (
            ("f4(4) + g2", "f4 + g2(2)", "f4(-20) + g2(2)"),
            "S",
        ),
    },
}


_COMPACT_EXCEPTIONAL_ALIASES = {
    "g2(-14)": "g2",
    "f4(-52)": "f4",
    "e6(-78)": "e6",
    "e7(-133)": "e7",
    "e8(-248)": "e8",
}


def _normalize_real_form(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise EasyError("real-form", "a real-form name must be nonempty text")
    normalized = name.replace(" ", "").lower()
    return _COMPACT_EXCEPTIONAL_ALIASES.get(normalized, normalized)


def _compact_real_form(target: LieType) -> str:
    parts: list[str] = []
    for family, rank in target.factors:
        if family == "A":
            parts.append(f"su({rank + 1})")
        elif family == "B":
            parts.append(f"so({2 * rank + 1})")
        elif family == "C":
            parts.append(f"sp({rank})")
        elif family == "D":
            parts.append(f"so({2 * rank})")
        else:
            parts.append(f"{family.lower()}{rank}")
    parts.extend("u(1)" for _ in range(target.abelian))
    return " + ".join(parts)


def _source_real_forms(source: LieType) -> tuple[str, ...]:
    if not source.is_simple:
        return ()
    family, rank = source.factors[0]
    forms = {
        _normalize_real_form(name)
        for names in ls._real_forms(family, rank).values()
        for name in names
    }
    return tuple(sorted(forms))


@dataclass(frozen=True)
class RealFormCompatibility:
    """Existence status for a real form of one catalogued complex embedding.

    The representation branching remains a restriction of complex characters.
    ``target_forms`` records the real subalgebras that are certified to realize
    that complex embedding; it does not attach reality structures to modules.
    """

    source_form: str
    embedding: Embedding
    status: str
    target_forms: tuple[str, ...]
    regularity: str | None
    evidence: str

    @property
    def compatible(self) -> bool:
        return self.status == "compatible"

    def allows(self, target_form: str) -> bool:
        """Say whether the certified row contains ``target_form``."""
        wanted = _normalize_real_form(target_form)
        return any(_normalize_real_form(value) == wanted for value in self.target_forms)

    def branch(self, highest: Sequence[Number]) -> Character:
        """Delegate to the exact complex-character branching calculation."""
        if not self.compatible:
            raise EasyError(
                "real-form",
                f"{self.embedding.identifier} is {self.status} for {self.source_form}",
            )
        return self.embedding.branch(highest)

    def show(self, highest: Sequence[Number] | None = None) -> str:
        """Render compatibility and, optionally, the complex branching."""
        if self.compatible:
            forms = " | ".join(self.target_forms)
            line = f"{self.source_form} > {forms} [{self.embedding.identifier}]"
        elif self.status == "incompatible":
            line = (
                f"{self.source_form} -/-> {self.embedding.target.name} "
                f"[{self.embedding.identifier}] incompatible: no real form occurs "
                "in the complete source table"
            )
        else:
            line = (
                f"{self.source_form} ?-> {self.embedding.target.name} "
                f"[{self.embedding.identifier}] unresolved: no certified local table"
            )
        if highest is not None and self.compatible:
            line += "\n    complex branching: " + self.embedding.show(highest)
        return line


_COMPUTED_FORMS: dict[tuple[object, ...], dict[str, tuple[str, ...]] | None] = {}


def _computed_forms(embedding: Embedding) -> dict[str, tuple[str, ...]] | None:
    """Return :func:`~anyalgebra.real_forms.embedding_forms`, computed once."""
    key = (embedding.source, embedding.target, embedding.projection)
    if key not in _COMPUTED_FORMS:
        found = rf.embedding_forms(embedding)
        if found is not None:
            found = {_normalize_real_form(name): row for name, row in found.items()}
        _COMPUTED_FORMS[key] = found
    return _COMPUTED_FORMS[key]


class RealFormExplorer:
    """Inspect real forms compatible with catalogued complex embeddings."""

    def __init__(self, explorer: BranchingExplorer, source_form: str) -> None:
        if not explorer.source.is_simple:
            raise EasyError(
                "real-form",
                "real-form exploration currently needs a simple source type",
            )
        normalized = _normalize_real_form(source_form)
        if normalized not in _source_real_forms(explorer.source):
            raise EasyError(
                "real-form",
                f"{source_form!r} is not a recognized real form of "
                f"{explorer.source.name}",
            )
        self.explorer = explorer
        self.source_form = normalized

    @property
    def coverage(self) -> CatalogCoverage:
        """Describe whether absence from this compatibility table is decisive."""
        if self.source_form in _E8_REAL_FORM_ROWS or self.source_form == "e8":
            return CatalogCoverage(
                True,
                "real forms of catalogued maximal complex E8 embeddings",
                "complete existence table for the selected E8 real form",
                separate_projects=(
                    "real representation types and invariant reality structures",
                    "real conjugacy classes within one compatible form",
                    "disconnected groups",
                    "finite subgroups",
                ),
            )
        compact = self.source_form == _compact_real_form(self.explorer.source)
        if compact:
            return CatalogCoverage(
                True,
                "compact real forms of catalogued complex embeddings",
                "every catalogued complex embedding has its compact real form",
                separate_projects=(
                    "real representation types and invariant reality structures",
                    "disconnected groups",
                    "finite subgroups",
                ),
            )
        return CatalogCoverage(
            True,
            "real forms of catalogued complex embeddings",
            "computed from the involutions that preserve each embedding; decisive "
            "for the embeddings in the catalog",
            separate_projects=(
                "real representation types along an embedding",
                "real conjugacy classes within one compatible form",
                "disconnected groups",
                "finite subgroups",
            ),
        )

    def compatibility(self, embedding_identifier: str) -> RealFormCompatibility:
        """Return the compatibility record for one complex embedding."""
        try:
            embedding = next(
                step
                for step in self.explorer.maximal()
                if step.identifier == embedding_identifier
            )
        except StopIteration as exc:
            raise EasyError(
                "real-form",
                f"unknown embedding identifier {embedding_identifier!r} for "
                f"{self.explorer.source.name}",
            ) from exc
        rows = _E8_REAL_FORM_ROWS.get(self.source_form)
        if rows is not None:
            found = rows.get(embedding.identifier)
            if found is None:
                return RealFormCompatibility(
                    self.source_form,
                    embedding,
                    "incompatible",
                    (),
                    None,
                    _REAL_FORM_SOURCE,
                )
            target_forms, regularity = found
            return RealFormCompatibility(
                self.source_form,
                embedding,
                "compatible",
                target_forms,
                regularity,
                _REAL_FORM_SOURCE,
            )
        if self.source_form == _compact_real_form(self.explorer.source):
            return RealFormCompatibility(
                self.source_form,
                embedding,
                "compatible",
                (_compact_real_form(embedding.target),),
                embedding.kind,
                "compact-form compatibility theorem",
            )
        computed = _computed_forms(embedding)
        if computed is None:
            return RealFormCompatibility(
                self.source_form,
                embedding,
                "unresolved",
                (),
                None,
                "the restriction has repeated summands, which the method excludes",
            )
        target_forms = computed.get(self.source_form, ())
        return RealFormCompatibility(
            self.source_form,
            embedding,
            "compatible" if target_forms else "incompatible",
            target_forms,
            embedding.kind if target_forms else None,
            "computed by anyalgebra.real_forms.embedding_forms",
        )

    def maximal(
        self,
        *,
        target_form: str | None = None,
        include_incompatible: bool = False,
    ) -> tuple[RealFormCompatibility, ...]:
        """Return compatible one-step rows, optionally including negative rows."""
        rows = tuple(
            self.compatibility(step.identifier) for step in self.explorer.maximal()
        )
        if target_form is not None:
            return tuple(row for row in rows if row.allows(target_form))
        if include_incompatible:
            return rows
        return tuple(row for row in rows if row.compatible)

    def show(
        self,
        highest: Sequence[Number] | None = None,
        *,
        include_incompatible: bool = False,
    ) -> str:
        """Render the compatible real forms and the evidence boundary."""
        lines = [
            f"Real-form compatibility for {self.source_form} in "
            f"{self.explorer.source.name}"
        ]
        lines.extend(
            row.show(highest)
            for row in self.maximal(include_incompatible=include_incompatible)
        )
        lines.extend(self.coverage.show().splitlines())
        return "\n".join(lines)


class BranchingPath:
    """One explicit sequence of maximal embeddings."""

    def __init__(self, steps: Sequence[Embedding]) -> None:
        if not steps:
            raise EasyError("path", "a branching path needs at least one step")
        for left, right in pairwise(steps):
            if left.target != right.source:
                raise EasyError("path", "consecutive branching steps do not meet")
        self.steps = tuple(steps)

    @property
    def source(self) -> LieType:
        return self.steps[0].source

    @property
    def target(self) -> LieType:
        return self.steps[-1].target

    @property
    def identifier(self) -> str:
        return "/".join(step.identifier for step in self.steps)

    @property
    def types(self) -> tuple[str, ...]:
        return (self.source.name, *(step.target.name for step in self.steps))

    @property
    def label(self) -> str:
        return " > ".join(self.types)

    @property
    def embedding(self) -> Embedding:
        first = self.steps[0]
        result = Embedding(
            first.source,
            first.target,
            first.projection,
            first.label,
            identifier=first.identifier,
            kind=first.kind,
            conjugacy_class=first.conjugacy_class,
        )
        for step in self.steps[1:]:
            result = result.then(step)
        result.label = self.label
        result.identifier = self.identifier
        return result

    def branch(self, highest: Sequence[Number]) -> Character:
        """Branch a representation through this exact sequence."""
        return self.embedding.branch(highest)

    def show(self, highest: Sequence[Number]) -> str:
        """Show the endpoint branching through this exact sequence."""
        return self.embedding.show(highest)

    def diagram(self, *, style: str = "ascii") -> str:
        """Return this path as a small vertical diagram.

        ASCII is the default because it prints in a stock Windows terminal.
        Pass ``style="unicode"`` for box-drawing characters.
        """
        if style not in ("ascii", "unicode"):
            raise EasyError("style", "style must be 'ascii' or 'unicode'")
        connector = "`- " if style == "ascii" else "└─ "
        lines = [self.types[0]]
        for index, (name, step) in enumerate(
            zip(self.types[1:], self.steps, strict=True), start=1
        ):
            lines.append(f"{'   ' * (index - 1)}{connector}{name} [{step.identifier}]")
        return "\n".join(lines)

    def _signature(self) -> tuple[object, ...]:
        return (
            self.identifier,
            tuple(step.projection for step in self.steps),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BranchingPath):
            return NotImplemented
        return self._signature() == other._signature()

    def __hash__(self) -> int:
        return hash(self._signature())

    def __repr__(self) -> str:
        return f"BranchingPath({self.label})"


Outcome = tuple[tuple[Weight, int], ...]

_CHARGE_MODES = ("exact", "basis", "drop")


def _charge_parts(outcome: Outcome, rank: int) -> list[tuple[Weight, Weight, int]]:
    return [(weight[:rank], weight[rank:], count) for weight, count in outcome]


def same_up_to_charge_basis(first: Outcome, second: Outcome, rank: int) -> bool:
    """Decide whether two branchings agree after a change of ``U1`` basis.

    Each outcome lists highest weights with multiplicities; the first
    ``rank`` entries of a weight are Dynkin labels and the rest are ``U1``
    charges.  The answer is yes exactly when an invertible rational matrix,
    applied to every charge vector of ``first``, gives ``second``.  It is
    found by sending a basis of the charges of ``first`` to charges of
    ``second`` with the same labels, in every possible way.
    """
    a, b = _charge_parts(first, rank), _charge_parts(second, rank)
    if sorted((s, n) for s, _, n in a) != sorted((s, n) for s, _, n in b):
        return False
    width = len(a[0][1]) if a else 0
    if width == 0:
        return True
    span = _Span(width)
    chosen = [index for index, (_, q, _) in enumerate(a) if span.add(q)]
    other = _Span(width)
    if sum(other.add(q) for _, q, _ in b) != len(chosen):
        return False
    coordinates = [span.coordinates(q) for _, q, _ in a]
    wanted = sorted((s, q, n) for s, q, n in b)
    options = [
        sorted({q for s, q, n in b if (s, n) == (a[index][0], a[index][2])})
        for index in chosen
    ]

    def matches(images: Sequence[Weight]) -> bool:
        mapped = []
        for (s, _, n), found in zip(a, coordinates, strict=True):
            assert found is not None
            image = tuple(
                sum(
                    (c * vector[k] for c, vector in zip(found, images, strict=True)),
                    Fraction(0),
                )
                for k in range(width)
            )
            mapped.append((s, image, n))
        return sorted(mapped) == wanted

    def search(images: list[Weight]) -> bool:
        if len(images) == len(chosen):
            return matches(images)
        return any(search([*images, candidate]) for candidate in options[len(images)])

    return search([])


@dataclass(frozen=True)
class BranchingComparison:
    """Endpoint branchings obtained along several catalogued paths.

    ``charges`` says how the ``U1`` charges were compared: ``exact`` as
    written, ``basis`` up to an invertible change of the ``U1`` basis, or
    ``drop`` not at all (the outcomes are then branchings to the semisimple
    part).  ``classes`` numbers the group of each path, from zero.
    """

    paths: tuple[BranchingPath, ...]
    outcomes: tuple[Outcome, ...]
    charges: str = "exact"
    classes: tuple[int, ...] = ()

    def _classes(self) -> tuple[int, ...]:
        if self.classes:
            return self.classes
        first: dict[Outcome, int] = {}
        return tuple(first.setdefault(outcome, len(first)) for outcome in self.outcomes)

    @property
    def all_equal(self) -> bool:
        """Say whether every path gives the same endpoint character."""
        return len(set(self._classes())) <= 1

    def show(self) -> str:
        """Group path numbers by equal endpoint branching."""
        groups: dict[int, list[int]] = {}
        for number, group in enumerate(self._classes(), start=1):
            groups.setdefault(group, []).append(number)
        target = self.paths[0].target
        if self.charges == "drop":
            target = LieType(target.factors)
        how = {
            "exact": "",
            "basis": " up to a change of U1 basis",
            "drop": " with the U1 charges dropped",
        }[self.charges]
        lines = [
            f"{len(self.paths)} paths, {len(groups)} distinct endpoint branchings{how}"
        ]
        for number, path_numbers in enumerate(groups.values(), start=1):
            content = dict(self.outcomes[path_numbers[0] - 1])
            rendered = target.show(content)
            paths = ", ".join(str(value) for value in path_numbers)
            lines.append(f"[{number}] paths {paths}: {rendered}")
        return "\n".join(lines)


_COMPLETE_EXCEPTIONAL = frozenset({"G2", "F4", "E6", "E7", "E8"})


def catalog_coverage(source: LieType) -> CatalogCoverage:
    """Describe the honest completeness boundary of automatic exploration."""
    if (
        not source.abelian
        and len(source.factors) == 1
        and f"{source.factors[0][0]}{source.factors[0][1]}" in _COMPLETE_EXCEPTIONAL
    ):
        return CatalogCoverage(
            True,
            "complex exceptional one-step catalog",
            "complete for maximal connected reductive exceptional embeddings; "
            "deeper paths can enter the classical rank-fifteen benchmark or "
            "the generated higher-rank families",
            (
                "deeper paths after they enter a classical source use the "
                "classical benchmark and generated-family catalog",
            ),
        )
    return CatalogCoverage(
        False,
        "complex classical and reductive catalog",
        "regular, Levi, defining-form, square, tensor-product, and direct-sum "
        "families are generated without a rank table; abnormal special "
        "irreducible embeddings reproduce the published catalog through "
        "ambient rank fifteen",
        (
            "automatic Weyl-dimension enumeration of isolated simple "
            "irreducible embeddings above rank fifteen",
        ),
    )


class BranchingExplorer:
    """Discover, select, display, and compare catalogued branching paths."""

    def __init__(self, source: LieType) -> None:
        self.source = source

    @property
    def coverage(self) -> CatalogCoverage:
        return catalog_coverage(self.source)

    def maximal(self) -> tuple[Embedding, ...]:
        """Return the one-step choices from the source."""
        return tuple(maximal_subalgebras(self.source))

    def real_form(self, source_form: str) -> RealFormExplorer:
        """Inspect real forms compatible with this complex branching catalog."""
        return RealFormExplorer(self, source_form)

    def paths(
        self,
        target: str | LieType,
        *,
        max_steps: int = 4,
        mode: str = "all",
    ) -> tuple[BranchingPath, ...]:
        """Return every path or only the first deterministic shortest path."""
        if mode not in ("all", "first"):
            raise EasyError("mode", "mode must be 'all' or 'first'")
        if type(max_steps) is not int or max_steps < 1:
            raise EasyError("path", "max_steps must be a positive integer")
        destination = lie_type(target) if isinstance(target, str) else target
        found: list[BranchingPath] = []
        frontier: list[tuple[LieType, tuple[Embedding, ...]]] = [(self.source, ())]
        for _depth in range(max_steps):
            following: list[tuple[LieType, tuple[Embedding, ...]]] = []
            for here, selected in frontier:
                for step in maximal_subalgebras(here):
                    steps = (*selected, step)
                    if step.target.key == destination.key:
                        path = BranchingPath(steps)
                        if mode == "first":
                            return (path,)
                        found.append(path)
                        continue
                    if (
                        step.target.rank >= destination.rank
                        and step.target.algebra_dimension
                        > destination.algebra_dimension
                    ):
                        following.append((step.target, steps))
            frontier = following
            if not frontier:
                break
        found.sort(key=lambda path: (len(path.steps), path.identifier))
        return tuple(found)

    def path(
        self,
        target: str | LieType,
        *,
        max_steps: int = 4,
        index: int = 0,
    ) -> BranchingPath:
        """Choose one path by its deterministic zero-based index."""
        found = self.paths(target, max_steps=max_steps)
        destination = target if isinstance(target, str) else target.name
        if not found:
            raise EasyError(
                "path",
                f"no catalogued path from {self.source.name} to {destination} "
                f"within {max_steps} steps",
            )
        if type(index) is not int or not 0 <= index < len(found):
            raise EasyError(
                "path", f"path index must be between 0 and {len(found) - 1}"
            )
        return found[index]

    def tree(self, *, max_depth: int = 2, style: str = "ascii") -> str:
        """Show the catalog as a deterministic tree.

        ASCII is the portable default. Pass ``style="unicode"`` for
        box-drawing characters.
        """
        if type(max_depth) is not int or max_depth < 1:
            raise EasyError("path", "max_depth must be a positive integer")
        if style not in ("ascii", "unicode"):
            raise EasyError("style", "style must be 'ascii' or 'unicode'")
        lines = [self.source.name]

        def add(here: LieType, depth: int, prefix: str) -> None:
            children = maximal_subalgebras(here)
            for index, step in enumerate(children):
                last = index == len(children) - 1
                if style == "ascii":
                    connector = "`- " if last else "|- "
                    continuation = "   " if last else "|  "
                else:
                    connector = "└─ " if last else "├─ "
                    continuation = "   " if last else "│  "
                lines.append(
                    f"{prefix}{connector}{step.target.name} [{step.identifier}]"
                )
                if depth > 1:
                    add(step.target, depth - 1, prefix + continuation)

        add(self.source, max_depth, "")
        return "\n".join(lines)

    def show_paths(
        self,
        target: str | LieType,
        highest: Sequence[Number] | None = None,
        *,
        max_steps: int = 4,
    ) -> str:
        """Show numbered paths, optionally with the endpoint branching."""
        destination = lie_type(target) if isinstance(target, str) else target
        found = self.paths(destination, max_steps=max_steps)
        lines = [
            f"{len(found)} paths from {self.source.name} to {destination.name} "
            f"(at most {max_steps} steps)"
        ]
        for number, path in enumerate(found, start=1):
            lines.append(f"[{number}] {path.label} [{path.identifier}]")
            if highest is not None:
                lines.append(f"    {path.show(highest)}")
        lines.extend(self.coverage.show().splitlines())
        return "\n".join(lines)

    def compare(
        self,
        highest: Sequence[Number],
        target: str | LieType,
        *,
        max_steps: int = 4,
        charges: str = "exact",
    ) -> BranchingComparison:
        """Compare endpoint characters along all catalogued paths.

        Equivalent routes often reach the target with a different basis for
        its ``U1`` charges.  ``charges="exact"`` compares the charges as
        written; ``charges="basis"`` groups routes whose branchings agree
        after an invertible rational change of the ``U1`` basis; and
        ``charges="drop"`` ignores the charges and compares the branchings
        to the semisimple part.
        """
        if charges not in _CHARGE_MODES:
            raise EasyError("charges", "charges must be 'exact', 'basis' or 'drop'")
        found = self.paths(target, max_steps=max_steps)
        if not found:
            destination = target if isinstance(target, str) else target.name
            raise EasyError(
                "path",
                f"no catalogued path from {self.source.name} to {destination} "
                f"within {max_steps} steps",
            )
        endpoint = found[0].target
        rank = endpoint.semisimple_rank
        characters = [path.branch(highest) for path in found]
        if charges == "drop":
            if not endpoint.factors:
                raise EasyError(
                    "charges", f"{endpoint.name} has no semisimple part to keep"
                )
            dropped = []
            for character in characters:
                kept: Character = {}
                for weight, count in character.items():
                    piece = weight[:rank]
                    kept[piece] = kept.get(piece, 0) + count
                dropped.append(kept)
            characters = dropped
        outcomes = tuple(tuple(sorted(character.items())) for character in characters)
        representatives: list[Outcome] = []
        classes = []
        for outcome in outcomes:
            for number, known in enumerate(representatives):
                if outcome == known or (
                    charges == "basis" and same_up_to_charge_basis(outcome, known, rank)
                ):
                    classes.append(number)
                    break
            else:
                classes.append(len(representatives))
                representatives.append(outcome)
        return BranchingComparison(found, outcomes, charges, tuple(classes))


def explore(source: str | LieType) -> BranchingExplorer:
    """Return the friendly branching explorer for a type such as ``"E8"``."""
    return BranchingExplorer(lie_type(source) if isinstance(source, str) else source)


def regular_subalgebras(source: LieType) -> tuple[str, ...]:
    """Return the types of the regular semisimple subalgebras.

    They are generated by Dynkin's procedure: repeatedly extend the diagram
    of one simple factor and delete a node, or delete a node outright.  The
    list is by type; two subalgebras of the same type need not be conjugate.
    """
    start = LieType(source.factors)
    found = {start.key[0]}
    layer = [start]
    while layer:
        following = []
        for current in layer:
            for position, factor in enumerate(current.factors):
                single = LieType([factor])
                rest = [f for k, f in enumerate(current.factors) if k != position]
                for extended in (True, False):
                    for node in range(single.rank + int(extended)):
                        pieces = list(
                            regular(single, node, extended=extended).target.factors
                        )
                        if not pieces + rest:
                            continue
                        smaller = LieType(pieces + rest)
                        if smaller.key[0] not in found:
                            found.add(smaller.key[0])
                            following.append(smaller)
        layer = following
    ordered = sorted(
        found,
        key=lambda key: (
            -sum(size for _, size in key),
            -LieType(key).algebra_dimension,
            key,
        ),
    )
    return tuple("+".join(f"{family}{size}" for family, size in key) for key in ordered)
