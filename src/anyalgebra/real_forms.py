"""Real forms of the simple Lie algebras, computed from their Cartan involutions.

A real form is given by a Vogan diagram: a symmetry of the Dynkin diagram of
order one or two, and at most one painted node that the symmetry fixes::

    import anyalgebra.real_forms as rf

    g = rf.real_form("su(7,2)")
    print(g.show())
    print(g.reality((1, 0, 0, 0, 0, 0, 0, 0)))  # complex
    h = g.algebra()  # rational structure constants, dimension 80

The Cartan involution ``t`` permutes the simple root vectors along the
symmetry and changes the sign of the painted one.  Its signs on all other
root vectors follow from the structure constants of a Chevalley basis, and
everything else is read off from it: the character, the real form itself with
rational structure constants, and whether a representation is real, complex
or quaternionic.

**Embeddings.**  A real subalgebra ``h0`` of ``g0`` that complexifies to a
given ``h`` in ``g`` corresponds to an involution of ``g`` that maps ``h`` to
itself.  :func:`embedding_forms` lists the pairs ``(g0, h0)`` by going through
these involutions; see its description.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import combinations, product
from typing import TYPE_CHECKING

import anyalgebra.lie_structure as ls
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra
from anyalgebra.representations import (
    ChevalleyBasis,
    Sparse,
    chevalley_basis,
    irrep,
)
from anyalgebra.weights import LieType, Number, Weight, lie_type

if TYPE_CHECKING:
    from anyalgebra.branching import Embedding

Labels = tuple[int, ...]


# --- involutions of one simple type ------------------------------------------


def _symmetries(family: str, rank: int) -> tuple[Labels, ...]:
    """Return the diagram symmetries of order at most two, identity first."""
    same = tuple(range(rank))
    if family == "A" and rank > 1:
        return same, same[::-1]
    if family == "D":
        swapped = (*same[:-2], rank - 1, rank - 2)
        if rank == 4:
            return same, swapped, (2, 1, 0, 3), (3, 1, 2, 0)
        return same, swapped
    if (family, rank) == ("E", 6):
        return same, (5, 1, 4, 3, 2, 0)
    return (same,)


@dataclass(frozen=True)
class Involution:
    """An involution of a simple type: a diagram symmetry and a painted node."""

    family: str
    rank: int
    symmetry: Labels
    painted: int | None

    @property
    def is_inner(self) -> bool:
        """Say whether the symmetry of the diagram is trivial."""
        return self.symmetry == tuple(range(self.rank))

    @property
    def basis(self) -> ChevalleyBasis:
        """Return the Chevalley basis of the type."""
        return chevalley_basis(self.family, self.rank)

    def image(self, labels: Sequence[Number]) -> tuple[Number, ...]:
        """Return a weight or a root after the diagram symmetry."""
        found = list(labels)
        for k, value in enumerate(labels):
            found[self.symmetry[k]] = value
        return tuple(found)

    @cached_property
    def signs(self) -> dict[Labels, int]:
        """Return ``s`` with ``t(x_a) = s(a) x_(image of a)`` for positive roots.

        The same sign belongs to ``-a``.
        """
        found: dict[Labels, int] = {}
        basis = self.basis
        positive = basis.roots[: len(basis.roots) // 2]
        known = set(positive)
        for root in sorted(positive, key=lambda r: (sum(r), r)):
            if sum(root) == 1:
                found[root] = -1 if root.index(1) == self.painted else 1
                continue
            for i in range(self.rank):
                rest = tuple(v - (k == i) for k, v in enumerate(root))
                if rest in known:
                    unit = tuple(int(k == i) for k in range(self.rank))
                    ratio = Fraction(
                        basis.constant(
                            _ints(self.image(unit)), _ints(self.image(rest))
                        ),
                        basis.constant(unit, rest),
                    )
                    found[root] = found[unit] * found[rest] * int(ratio)
                    break
        return found

    @cached_property
    def character(self) -> int:
        """Return the number of noncompact minus the number of compact directions."""
        torus = sum(image == k for k, image in enumerate(self.symmetry))
        return -torus - 2 * sum(
            sign for root, sign in self.signs.items() if self.image(root) == root
        )

    def pairing(self, highest: Sequence[Number]) -> Fraction:
        """Return the coefficient of the painted simple root in a weight."""
        if self.painted is None:
            return Fraction(0)
        inverse = self.basis.type.inverse_cartan
        return sum(
            (value * inverse[j][self.painted] for j, value in enumerate(highest)),
            Fraction(0),
        )

    @cached_property
    def name(self) -> str:
        """Return the name of the real form, such as ``su(7,2)`` or ``e6(-26)``."""
        names = ls.real_forms(self.family, self.rank, self.character)
        if len(names) == 1:
            return names[0]
        if self.family == "A":  # su(9,5) is inner and su*(14) is not
            return next(n for n in names if n.startswith("su*") is not self.is_inner)
        # The square of the involution on the vector is -1 for so*(2n).
        vector = (1, *[0] * (self.rank - 1))
        star = self.pairing(vector).denominator == 2
        return next(n for n in names if n.startswith("so*") is star)

    def trace(self, highest: Sequence[Number]) -> int:
        """Return the trace on a module that the symmetry fixes.

        The involution is normalized to keep the highest weight vector.
        """
        top = tuple(int(value) for value in highest)
        module = irrep(self.basis.type, top)
        source = module.type
        if self.is_inner:
            diagonal = {k: Fraction(1) for k in range(module.dimension)}
        else:
            twist = module.twist(self.symmetry)
            diagonal = {k: c[k] for k, c in twist.columns.items() if k in c}
        if self.painted is None:
            return int(sum(diagonal.values()))
        inverse = source.inverse_cartan
        total = Fraction(0)
        for k, value in diagonal.items():
            lowered = sum(
                (a - b) * inverse[j][self.painted]
                for j, (a, b) in enumerate(zip(top, module.weights[k], strict=True))
            )
            total += -value if lowered % 2 else value
        return int(total)


def _ints(values: Sequence[Number]) -> Labels:
    return tuple(int(value) for value in values)


def _involutions(family: str, rank: int, symmetry: Labels) -> list[Involution]:
    """Return one involution for each node that can be painted, and none painted."""
    fixed = [k for k in range(rank) if symmetry[k] == k]
    return [Involution(family, rank, symmetry, k) for k in (None, *fixed)]


# --- one real form -----------------------------------------------------------


class RealForm:
    """A real form of a simple complex Lie algebra, from :func:`real_form`."""

    def __init__(self, involution: Involution, name: str) -> None:
        self.involution = involution
        self.name = name
        self.type = involution.basis.type
        self.family, self.rank = involution.family, involution.rank

    @property
    def dimension(self) -> int:
        """Return the dimension over the real numbers."""
        return self.type.algebra_dimension

    @property
    def character(self) -> int:
        """Return the noncompact minus the compact dimension."""
        return self.involution.character

    @property
    def compact_dimension(self) -> int:
        """Return the dimension of a maximal compact subalgebra."""
        return (self.dimension - self.character) // 2

    @property
    def is_compact(self) -> bool:
        """Say whether this is the compact form."""
        return self.character == -self.dimension

    @property
    def is_split(self) -> bool:
        """Say whether this is the split form."""
        return self.character == self.rank

    @property
    def maximal_compact(self) -> str:
        """Return the type of the maximal compact subalgebra."""
        return ls.maximal_compact(self.name)

    # diagrams

    @cached_property
    def satake(self) -> tuple[frozenset[int], tuple[tuple[int, int], ...]]:
        """Return the black nodes and the arrows of the Satake diagram.

        Nodes are numbered from 0.  The diagrams are those of Helgason,
        "Differential Geometry, Lie Groups, and Symmetric Spaces", chapter X.
        """
        black, arrows = _satake(self.name, self.family, self.rank)
        return frozenset(black), tuple(arrows)

    @property
    def real_rank(self) -> int:
        """Return the dimension of a maximal split torus."""
        black, arrows = self.satake
        return self.rank - len(black) - len(arrows)

    @cached_property
    def restricted_roots(self) -> dict[Labels, int]:
        """Return the positive restricted roots with their multiplicities.

        A restricted root lists its coefficients in the simple restricted
        roots, one for each white node or pair of white nodes with an arrow.
        """
        black, arrows = self.satake
        partner = {b: a for a, b in arrows}
        order = [k for k in range(self.rank) if k not in black and k not in partner]
        found: dict[Labels, int] = {}
        for root, _ in self.type.positive_roots:
            key = tuple(
                root[k] + sum(root[b] for b, a in partner.items() if a == k)
                for k in order
            )
            if any(key):
                found[key] = found.get(key, 0) + 1
        return dict(sorted(found.items(), key=lambda item: (sum(item[0]), item[0])))

    @property
    def restricted_type(self) -> str:
        """Return the type of the restricted roots, such as ``F4`` or ``BC2``."""
        size = self.real_rank
        if size == 0:
            return "0"
        roots = set(self.restricted_roots)
        roots |= {tuple(-v for v in root) for root in roots}
        simple = [tuple(int(i == j) for j in range(size)) for i in range(size)]

        def reach(root: Labels, step: Labels, sign: int) -> int:
            count = 0
            while (
                tuple(
                    a + sign * (count + 1) * b for a, b in zip(root, step, strict=True)
                )
                in roots
            ):
                count += 1
            return count

        matrix = [
            [2 if a == b else reach(a, b, -1) - reach(a, b, 1) for b in simple]
            for a in simple
        ]
        family, rank = ls.classify(matrix)[0]
        if any(tuple(2 * v for v in root) in roots for root in simple):
            family = "BC"
        return f"{family}{rank}"

    def diagram(self) -> str:
        """Return the Vogan and the Satake diagram as text, nodes from 1."""
        moved = [
            f"{a + 1}<->{b + 1}"
            for a, b in enumerate(self.involution.symmetry)
            if a < b
        ]
        painted = self.involution.painted
        black, arrows = self.satake
        parts = [
            "Vogan: "
            + (f"node {painted + 1} painted" if painted is not None else "none painted")
            + (f", symmetry {' '.join(moved)}" if moved else ""),
            "Satake: "
            + (
                f"black nodes {' '.join(str(k + 1) for k in sorted(black))}"
                if black
                else "no black nodes"
            )
            + (
                f", arrows {' '.join(f'{a + 1}<->{b + 1}' for a, b in arrows)}"
                if arrows
                else ""
            ),
        ]
        return "\n".join(parts)

    def show(self) -> str:
        """Describe the real form in a few lines."""
        return "\n".join(
            [
                f"{self.name}: real form of {self.type.name}, dimension "
                f"{self.dimension}, character {self.character}",
                f"maximal compact {self.maximal_compact}, dimension "
                f"{self.compact_dimension}",
                f"real rank {self.real_rank}, restricted roots {self.restricted_type}",
                self.diagram(),
            ]
        )

    # representations

    def conjugate(self, highest: Sequence[Number]) -> Weight:
        """Return the highest weight of the complex conjugate module."""
        dual = self.type.dual(highest)
        return self.type.check(self.involution.image(dual))

    def reality(self, highest: Sequence[Number]) -> str:
        """Return ``real``, ``quaternionic`` or ``complex`` for this real form.

        A ``real`` module has a basis in which this real form acts by real
        matrices.  A ``quaternionic`` one is equivalent to its conjugate, but
        only two copies of it are real.  For the compact form this agrees
        with :meth:`anyalgebra.weights.LieType.reality`, which says
        ``pseudoreal`` for quaternionic.
        """
        weight = self.type._highest(highest)
        if self.conjugate(weight) != weight:
            return "complex"
        return "real" if _indicator(self.involution, weight) > 0 else "quaternionic"

    def label(self, highest: Sequence[Number]) -> str:
        """Return the dimension and the reality of a module as text."""
        return f"{self.type.label(highest)} ({self.reality(highest)})"

    # structure constants

    @cached_property
    def _realization(self) -> tuple[LieAlgebra, tuple[str, ...]]:
        return _realize(self.involution, self.name)

    def algebra(self) -> LieAlgebra:
        """Return the real form with rational structure constants.

        The basis is adapted to the Cartan decomposition; see :meth:`parts`.
        """
        return self._realization[0]

    def parts(self) -> tuple[str, ...]:
        """Return ``k`` or ``p`` for each basis element of :meth:`algebra`.

        The elements marked ``k`` span a maximal compact subalgebra and the
        Killing form is positive on those marked ``p``.  The Cartan
        involution is 1 on the first and -1 on the second.
        """
        return self._realization[1]

    def __repr__(self) -> str:
        return f"RealForm({self.name})"


def _indicator(involution: Involution, highest: Sequence[Number]) -> int:
    """Return 1 for a real and -1 for a quaternionic self-conjugate module.

    The compact form has the sign ``(-1)^<w, 2 rho^vee>``.  Another real form
    multiplies it by the scalar by which the square of the lifted involution
    acts (Adams, "The real Chevalley involution", Compositio 150 (2014)).
    """
    inverse = involution.basis.type.inverse_cartan
    height = sum(
        (
            value * entry
            for value, row in zip(highest, inverse, strict=True)
            for entry in row
        ),
        Fraction(0),
    )
    total = 2 * height + 2 * involution.pairing(highest)
    return -1 if total % 2 else 1


def _realize(involution: Involution, name: str) -> tuple[LieAlgebra, tuple[str, ...]]:
    """Build the real form from a compact basis on which the involution is diagonal.

    With a Chevalley basis the compact form is spanned by ``i h_k``,
    ``x_a - x_-a`` and ``i (x_a + x_-a)``.  The involution permutes these up
    to signs.  Its -1 eigenvectors are multiplied by ``i``.
    """
    basis = involution.basis
    rank = involution.rank
    half = len(basis.roots) // 2
    size = rank + 2 * half
    one = Fraction(1)
    # (is it i times a rational vector?, vector, part, label, leading index)
    elements: list[tuple[bool, Sparse, str, str, int]] = []
    for k in range(rank):
        image = involution.symmetry[k]
        if image == k:
            elements.append((True, {k: one}, "k", f"h{k + 1}", k))
        elif k < image:
            elements.append(
                (True, {k: one, image: one}, "k", f"h{k + 1}+h{image + 1}", k)
            )
            elements.append(
                (True, {k: one, image: -one}, "p", f"h{k + 1}-h{image + 1}", image)
            )
    for k in range(half):
        root = basis.roots[k]
        image = basis.index[_ints(involution.image(root))]
        sign = involution.signs[root]
        text = "".join(str(c) if c < 10 else f"({c})" for c in root)
        for imaginary, letter in ((False, "x"), (True, "y")):
            flip = one if imaginary else -one
            first = {rank + k: one, rank + half + k: flip}
            if image == k:
                part = "k" if sign > 0 else "p"
                elements.append((imaginary, first, part, letter + text, rank + k))
            elif k < image:
                second = {rank + image: one, rank + half + image: flip}
                for part, factor in (("k", sign), ("p", -sign)):
                    vector = dict(first)
                    for key, value in second.items():
                        vector[key] = factor * value
                    lead = rank + (k if part == "k" else image)
                    elements.append(
                        (imaginary, vector, part, f"{letter}{text}{part}", lead)
                    )
    elements.sort(key=lambda element: element[2])
    # To read coordinates, an orbit {a, b} gives c_a = u + v and c_b = s(u - v).
    where: dict[tuple[bool, int], int] = {
        (element[0], element[4]): index for index, element in enumerate(elements)
    }

    def read(imaginary: bool, vector: Sparse) -> Sparse:
        found: Sparse = {}
        for key, value in vector.items():
            if key >= rank + half:
                continue
            if key < rank:
                if not imaginary:  # pragma: no cover - the compact form is closed
                    raise EasyError("closure", "the compact basis is not closed")
                other, sign = involution.symmetry[key], 1
            else:
                root = basis.roots[key - rank]
                other = rank + basis.index[_ints(involution.image(root))]
                sign = involution.signs[root]
            if other == key:
                found[where[imaginary, key]] = value
                continue
            low, high = min(key, other), max(key, other)
            a = vector.get(low, Fraction(0))
            b = sign * vector.get(high, Fraction(0))
            for index, entry in ((low, (a + b) / 2), (high, (a - b) / 2)):
                if entry:
                    found[where[imaginary, index]] = entry
        return found

    brackets: dict[tuple[int, int], tuple[Fraction, ...]] = {}
    for i, j in combinations(range(size), 2):
        (first_i, u, part_u, _, _), (second_i, v, part_v, _, _) = (
            elements[i],
            elements[j],
        )
        image_vector = basis.bracket(u, v)
        if not image_vector:
            continue
        # i * i = -1, once from the compact form and once from the parts p.
        factor = -1 if first_i and second_i else 1
        if part_u == part_v == "p":
            factor = -factor
        coordinates = read(first_i != second_i, image_vector)
        entries = tuple(factor * coordinates.get(k, Fraction(0)) for k in range(size))
        brackets[i, j] = entries
        brackets[j, i] = tuple(-entry for entry in entries)
    labels = [element[3] for element in elements]
    algebra = LieAlgebra(brackets, size, name=name, labels=labels)
    return algebra, tuple(element[2] for element in elements)


def _satake(
    name: str, family: str, rank: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """Return black nodes and arrows, numbered from 0."""
    exceptional: dict[str, tuple[list[int], list[tuple[int, int]]]] = {
        "e6(2)": ([], [(0, 5), (2, 4)]),
        "e6(-14)": ([2, 3, 4], [(0, 5)]),
        "e6(-26)": ([1, 2, 3, 4], []),
        "e7(-5)": ([1, 4, 6], []),
        "e7(-25)": ([1, 2, 3, 4], []),
        "e8(-24)": ([1, 2, 3, 4], []),
        "f4(-20)": ([0, 1, 2], []),
    }
    if name in exceptional:
        return exceptional[name]
    if family in "EFG":
        return ([] if "(" in name else list(range(rank))), []
    head, _, tail = name.rstrip(")").partition("(")
    numbers = [int(value) for value in tail.split(",") if value != "R"]
    if tail.endswith("R"):
        return [], []
    small = min(numbers) if len(numbers) == 2 else 0
    if head == "su*":
        return list(range(0, rank, 2)), []
    if head == "su":
        return (
            list(range(small, rank - small)),
            [(k, rank - 1 - k) for k in range(small) if k < rank - 1 - k],
        )
    if head == "sp":
        white = {2 * k + 1 for k in range(small)}
        return [k for k in range(rank) if k not in white], []
    if head == "so*":
        if rank % 2 == 0:
            return list(range(0, rank, 2)), []
        return list(range(0, rank - 2, 2)), [(rank - 2, rank - 1)]
    if family == "D" and small == rank - 1:
        return [], [(rank - 2, rank - 1)]
    return list(range(small, rank)), []


_ALIASES = {
    "g2(-14)": "g2",
    "f4(-52)": "f4",
    "e6(-78)": "e6",
    "e7(-133)": "e7",
    "e8(-248)": "e8",
    "su(1,1)": "sl(2,R)",
    "sp(2,R)": "sl(2,R)",
    "so(2,1)": "sl(2,R)",
    "su*(2)": "su(2)",
    "sp(1)": "su(2)",
    "so(3)": "su(2)",
    "so(6)": "su(4)",
    "so(5,1)": "su*(4)",
    "so(4,2)": "su(2,2)",
    "so(3,3)": "sl(4,R)",
    "so*(6)": "su(3,1)",
}


def all_real_forms(source: str | LieType) -> tuple[RealForm, ...]:
    """Return every real form of a simple type, from compact to split."""
    kind = lie_type(source) if isinstance(source, str) else source
    if not kind.is_simple:
        raise EasyError("type", "real forms are listed for one simple type")
    family, rank = kind.factors[0]
    highest = kind.positive_roots[-1][0]
    best: dict[str, tuple[int, int, Involution]] = {}
    for symmetry in _symmetries(family, rank)[:2]:
        for involution in _involutions(family, rank, symmetry):
            node = involution.painted
            order = (0, 0) if node is None else (highest[node], node)
            known = best.get(involution.name)
            if known is None or order < known[:2]:
                best[involution.name] = (*order, involution)
    forms = [RealForm(entry[2], name) for name, entry in best.items()]
    if (family, rank) == ("D", 4):
        # Triality makes so*(8) isomorphic to so(6,2).
        forms = [form for form in forms if "or" not in form.name.split()]
        for name, node in (("so(6,2)", 0), ("so*(8)", 3)):
            forms.append(RealForm(Involution("D", 4, (0, 1, 2, 3), node), name))
    return tuple(sorted(forms, key=lambda form: (form.character, form.name)))


def real_form(name: str) -> RealForm:
    """Return a real form by name.

    Names look like ``su(7,2)``, ``sl(5,R)``, ``su*(6)``, ``so(9,1)``,
    ``so*(10)``, ``sp(6,R)``, ``sp(2,1)``, ``e6(-26)`` or ``g2(2)``.
    """
    text = name.replace(" ", "").lower().replace("r)", "R)")
    head, _, tail = text.rstrip(")").partition("(")
    first, _, second = tail.partition(",")
    if head in ("so", "su", "sp") and first.isdecimal() and second.isdecimal():
        p, q = sorted((int(first), int(second)), reverse=True)
        text = f"{head}({p},{q})" if q else f"{head}({p})"
    text = _ALIASES.get(text, text)
    kind = _type_of(text)
    if kind is not None:
        for form in all_real_forms(LieType([kind])):
            if form.name == text:
                return form
    raise EasyError("real-form", f"{name!r} is not a recognized real form")


def _type_of(text: str) -> tuple[str, int] | None:
    """Return the simple type that a real form of this name would have."""
    head, _, tail = text.rstrip(")").partition("(")
    if len(head) == 2 and head[0] in "efg":
        ranks = {"e6": 6, "e7": 7, "e8": 8, "f4": 4, "g2": 2}
        return (head[0].upper(), ranks[head]) if head in ranks else None
    numbers = [value for value in tail.split(",") if value != "R"]
    if not all(value.isdecimal() for value in numbers):
        return None
    total = sum(int(value) for value in numbers)
    if head in ("su", "sl", "su*") and total > 1:
        return "A", total - 1
    if head == "sp":
        rank = total // 2 if tail.endswith("R") else total
        return ("C", rank) if rank > 1 else None
    if head in ("so", "so*") and total > 4 and total != 6:
        return ("B" if total % 2 else "D"), total // 2
    return None


# --- involutions of a subalgebra ---------------------------------------------


@dataclass(frozen=True)
class _Pair:
    """Two isomorphic factors that are exchanged, after a diagram symmetry."""

    first: int
    second: int
    symmetry: Labels


class _Outer:
    """An involution of a reductive target, factor by factor, with ``U1`` signs."""

    def __init__(
        self,
        target: LieType,
        kept: Mapping[int, Involution],
        pairs: Sequence[_Pair],
        flips: Sequence[int],
    ) -> None:
        self.target, self.kept, self.pairs = target, dict(kept), tuple(pairs)
        self.flips = tuple(flips)

    def _blocks(self, weight: Sequence[Number]) -> list[tuple[Number, ...]]:
        return [
            tuple(weight[start : start + size])
            for start, (_, size) in zip(
                self.target.offsets, self.target.factors, strict=True
            )
        ]

    def image(self, weight: Weight) -> Weight:
        """Return the highest weight of the image of a module."""
        blocks = self._blocks(weight)
        found = list(blocks)
        for k, involution in self.kept.items():
            found[k] = involution.image(blocks[k])
        for pair in self.pairs:
            found[pair.first] = _permute(blocks[pair.second], pair.symmetry)
            found[pair.second] = _permute(blocks[pair.first], pair.symmetry)
        charges = [
            sign * value
            for sign, value in zip(
                self.flips, weight[self.target.semisimple_rank :], strict=True
            )
        ]
        labels = [value for block in found for value in block]
        return self.target.check([*labels, *charges])

    def trace(self, weight: Weight) -> int:
        """Return the trace on a fixed module, up to a sign."""
        blocks = self._blocks(weight)
        total = 1
        for k, involution in self.kept.items():
            total *= involution.trace(blocks[k])
        for pair in self.pairs:
            factor = LieType([self.target.factors[pair.first]])
            total *= factor.dimension(blocks[pair.first])
        return total

    def square(self, weight: Weight) -> int:
        """Return the scalar, 1 or -1, of the square on a self-dual module."""
        blocks = self._blocks(weight)
        total = sum((i.pairing(blocks[k]) for k, i in self.kept.items()), Fraction(0))
        return -1 if (2 * total) % 2 else 1

    def indicator(self, weight: Weight) -> int:
        """Return the symmetry of the form between a module and its image."""
        blocks = self._blocks(weight)
        sign = 1
        for k, involution in self.kept.items():
            sign *= _indicator(involution, blocks[k])
        for pair in self.pairs:
            for k in (pair.first, pair.second):
                family, rank = self.target.factors[k]
                same = Involution(family, rank, tuple(range(rank)), None)
                sign *= _indicator(same, blocks[k])
        return sign

    @cached_property
    def character(self) -> int:
        """Return the character of the real form of the target."""
        return sum(i.character for i in self.kept.values()) - sum(self.flips)

    @property
    def name(self) -> str:
        """Return the names of the real factors, in the order of the target."""
        seconds = {pair.second for pair in self.pairs}
        parts = []
        for k, (family, rank) in enumerate(self.target.factors):
            if k in self.kept:
                parts.append(self.kept[k].name)
            elif k not in seconds:
                parts.append(ls._complex_name(family, rank))
        parts += ["u(1)" if sign > 0 else "so(1,1)" for sign in self.flips]
        return " + ".join(parts)


def _permute(block: Sequence[Number], symmetry: Labels) -> tuple[Number, ...]:
    found = list(block)
    for k, value in enumerate(block):
        found[symmetry[k]] = value
    return tuple(found)


def _pairings(
    factors: Sequence[tuple[str, int]], free: tuple[int, ...]
) -> Iterator[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]]:
    """Yield the ways to keep some factors and exchange the others in pairs."""
    if not free:
        yield (), ()
        return
    first, rest = free[0], free[1:]
    for kept, pairs in _pairings(factors, rest):
        yield (first, *kept), pairs
    for other in rest:
        if factors[other] == factors[first]:
            left = tuple(k for k in rest if k != other)
            for kept, pairs in _pairings(factors, left):
                yield kept, ((first, other), *pairs)


def _outer_classes(
    target: LieType,
) -> Iterator[tuple[dict[int, Labels], list[_Pair], tuple[int, ...]]]:
    factors = target.factors
    for kept, pairs in _pairings(factors, tuple(range(len(factors)))):
        for flips in product((1, -1), repeat=target.abelian):
            for symmetries in product(*(_symmetries(*factors[k]) for k in kept)):
                for exchanged in product(*(_symmetries(*factors[a]) for a, _ in pairs)):
                    yield (
                        dict(zip(kept, symmetries, strict=True)),
                        [
                            _Pair(a, b, s)
                            for (a, b), s in zip(pairs, exchanged, strict=True)
                        ],
                        flips,
                    )


def _paintings(
    target: LieType,
    kept: Mapping[int, Labels],
    pairs: list[_Pair],
    flips: Sequence[int],
) -> Iterator[_Outer]:
    choices = [
        _involutions(*target.factors[k], symmetry) for k, symmetry in kept.items()
    ]
    for chosen in product(*choices):
        yield _Outer(target, dict(zip(kept, chosen, strict=True)), pairs, flips)


def embedding_forms(embedding: Embedding) -> dict[str, tuple[str, ...]] | None:
    """Return the real forms of an embedding, by the real form of the source.

    The keys are the real forms ``g0`` of the simple source in which some
    real subalgebra complexifies to the embedded target; the values name
    those subalgebras.  A real form that is missing has none.  The result is
    ``None`` if a module occurs more than once in a restriction for which the
    method needs distinct summands.

    The method goes through the involutions of the target up to conjugacy: a
    diagram symmetry, which may exchange isomorphic factors, and a painted
    node for each factor that is kept.

    For a classical source the embedding is a representation ``V`` of the
    target.  An involution of ``sl(V)``, ``so(V)`` or ``sp(V)`` is a matrix
    whose square is a scalar, or a symmetric or alternating form on ``V``.
    Which one an involution of the target gives follows from its square on
    the summands of ``V``, and its trace gives the signature.

    For an exceptional source the involutions that are inner on the target
    are the elements of order two of its torus, and all of them are listed.
    The others extend to the source when they permute the summands of the
    complement of the target and square to one on each summand that they fix.
    """
    source = embedding.source
    if not source.is_simple:
        raise EasyError("real-form", "real forms of embeddings need a simple source")
    family, rank = source.factors[0]
    found: dict[str, set[str]] = {}
    if family in "ABCD":
        pairs = _classical_pairs(embedding, family, rank)
    else:
        pairs = _exceptional_pairs(embedding, family, rank)
    if pairs is None:
        return None
    for name, subalgebra in pairs:
        for single in name.split(" or "):
            found.setdefault(single, set()).add(subalgebra)
    if (family, rank) == ("D", 4):
        # The two names belong to isomorphic real forms.
        both = found.pop("so(6,2)", set()) | found.pop("so*(8)", set())
        if both:
            found["so(6,2)"] = found["so*(8)"] = both
    return {name: tuple(sorted(found[name])) for name in sorted(found)}


def _classical_pairs(
    embedding: Embedding, family: str, rank: int
) -> set[tuple[str, str]] | None:
    size = {"A": rank + 1, "B": 2 * rank + 1, "C": 2 * rank, "D": 2 * rank}[family]
    content = embedding.branch((1, *[0] * (rank - 1)))
    if any(multiplicity != 1 for multiplicity in content.values()):
        return None
    target = embedding.target
    summands = [target.check(weight) for weight in content]
    duals = {weight: _dual(target, weight) for weight in summands}
    present = set(summands)
    found: set[tuple[str, str]] = set()
    for kept, exchanged, flips in _outer_classes(target):
        probe = _Outer(
            target,
            {k: Involution(*target.factors[k], s, None) for k, s in kept.items()},
            exchanged,
            flips,
        )
        images = {w: probe.image(w) for w in summands}
        linear = set(images.values()) == present
        dualizing = family == "A" and set(images.values()) == set(duals.values())
        if not linear and not dualizing:
            continue
        for outer in _paintings(target, kept, exchanged, flips):
            name = outer.name
            if linear:
                fixed = [w for w in summands if images[w] == w]
                if family == "A":
                    for q in _signatures([outer.trace(w) for w in fixed]):
                        found.add((_unitary(size, q), name))
                else:
                    found |= {
                        (form, name)
                        for form in _isometries(
                            outer, family, size, summands, images, duals
                        )
                    }
            if dualizing:
                # Every summand must give a form of the same symmetry.
                allowed = {1, -1}
                for w in summands:
                    if images[w] == duals[w]:
                        allowed &= {outer.indicator(w)}
                if 1 in allowed:
                    found.add((f"sl({size},R)", name))
                if -1 in allowed and size % 2 == 0:
                    found.add((f"su*({size})" if size > 2 else "su(2)", name))
    return found


def _signatures(traces: Sequence[int]) -> set[int]:
    """Return ``p - q >= 0`` for every choice of signs of the summands."""
    totals = {0}
    for value in traces:
        totals = {t + s * value for t in totals for s in (1, -1)}
    return {abs(t) for t in totals}


def _unitary(size: int, difference: int) -> str:
    q = (size - difference) // 2
    if (size, q) == (2, 1):
        return "sl(2,R)"
    return f"su({size - q},{q})" if q else f"su({size})"


def _isometries(
    outer: _Outer,
    family: str,
    size: int,
    summands: Sequence[Weight],
    images: Mapping[Weight, Weight],
    duals: Mapping[Weight, Weight],
) -> set[str]:
    """Return the real forms of ``so(V)`` or ``sp(V)`` for a matrix on ``V``."""
    allowed = {1, -1}
    orthogonal = family != "C"
    traces = []
    for w in summands:
        if images[w] == w:
            if duals[w] == w:
                allowed &= {outer.square(w)}
            # A summand and its dual have equal traces with one common sign.
            if duals[w] == w or w < duals[w]:
                traces.append(outer.trace(w) * (1 if duals[w] == w else 2))
        elif images[w] == duals[w]:
            sign = outer.indicator(w)
            allowed &= {sign if orthogonal else -sign}
    found = set()
    if 1 in allowed:
        for difference in _signatures(traces):
            q = (size - difference) // 2
            if orthogonal:
                found.add(f"so({size - q},{q})" if q else f"so({size})")
            else:
                half = size // 2
                found.add(f"sp({half - q // 2},{q // 2})" if q else f"sp({half})")
    if -1 in allowed and size % 2 == 0:
        found.add(f"so*({size})" if orthogonal else f"sp({size},R)")
    return found


def _exceptional_pairs(
    embedding: Embedding, family: str, rank: int
) -> set[tuple[str, str]] | None:
    source, target = embedding.source, embedding.target
    dimension = source.algebra_dimension
    names = {
        character: " or ".join(ls.real_forms(family, rank, character))
        for character in range(-dimension, rank + 1)
        if ls.real_forms(family, rank, character)
    }
    found: set[tuple[str, str]] = set()

    # Inner on the target: signs on the lattice of the projected roots.
    roots = [embedding.project(labels) for _, labels in source.positive_roots]
    masks = _parities(roots)
    own: dict[Weight, int] = {}
    for weight, mask in zip(roots, masks, strict=True):
        own[weight] = mask
        own[tuple(-v for v in weight)] = mask
    blocks: list[list[int]] = [[] for _ in target.factors]
    for coefficients, labels in target.positive_roots:
        node = next(k for k, c in enumerate(coefficients) if c)
        factor = max(k for k, start in enumerate(target.offsets) if start <= node)
        blocks[factor].append(own[labels])
    width = max(masks).bit_length()
    # An automorphism that fixes the target and is not in its torus: the
    # target is then the fixed algebra of an outer involution.
    mirror = names.get(dimension - 2 * target.algebra_dimension, "")
    symmetric = (
        target.rank < rank
        and mirror != ""
        and lie_type(ls.maximal_compact(mirror)).key == target.key
    )
    for element in range(1 << width):

        def total(entries: Sequence[int], element: int = element) -> int:
            return sum(
                -1 if (mask & element).bit_count() % 2 else 1 for mask in entries
            )

        whole = rank + 2 * total(masks)
        forms = [names[-whole]]
        if symmetric:
            # The other involution is -1 on the complement of the target.
            inside = target.rank + 2 * sum(total(block) for block in blocks)
            forms.append(names[whole - 2 * inside])
        parts = [
            " or ".join(ls.real_forms(kind, size, -size - 2 * total(block)))
            for (kind, size), block in zip(target.factors, blocks, strict=True)
        ]
        text = " + ".join(parts + ["u(1)"] * target.abelian)
        found |= {(name, text) for name in forms}

    # Outer on the target.
    content = dict(embedding.branch(source.highest_root()))
    size = target.rank
    for offset, (kind, length) in zip(target.offsets, target.factors, strict=True):
        adjoint = [Fraction(0)] * size
        adjoint[offset : offset + length] = LieType([(kind, length)]).highest_root()
        content[target.check(adjoint)] -= 1
    if target.abelian:
        content[target.check([0] * size)] -= target.abelian
    content = {weight: m for weight, m in content.items() if m}
    repeated = any(m != 1 for m in content.values())
    complement = [target.check(weight) for weight in content]
    present = set(complement)
    duals = {w: _dual(target, w) for w in complement}
    # An automorphism of E6 is outer when it sends the 27 to its dual.
    smallest: set[Weight] = set()
    if (family, rank) == ("E", 6):
        smallest = {target.check(w) for w in embedding.branch((1, *[0] * (rank - 1)))}
    outer_names = {"e6(6)", "e6(-26)"}
    for kept, exchanged, flips in _outer_classes(target):
        inner = all(s == tuple(range(len(s))) for s in kept.values())
        if inner and not exchanged and all(sign > 0 for sign in flips):
            continue
        if repeated:
            return None
        for outer in _paintings(target, kept, exchanged, flips):
            images = {w: outer.image(w) for w in complement}
            if set(images.values()) != present:
                break
            fixed = [w for w in complement if images[w] == w]
            if any(outer.square(w) < 0 for w in fixed if duals[w] == w):
                continue
            allowed = set(names.values())
            if smallest:
                moved = {outer.image(w) for w in smallest}
                if moved != smallest:
                    allowed = outer_names
                elif moved != {_dual(target, w) for w in smallest}:
                    allowed -= outer_names
            # A summand and its dual have the same trace.
            traces = [
                outer.trace(w) * (1 if duals[w] == w else 2)
                for w in fixed
                if w <= duals[w]
            ]
            for signs in product((1, -1), repeat=len(traces)):
                trace = sum(s * t for s, t in zip(signs, traces, strict=True))
                name = names.get(outer.character - trace, "")
                if name in allowed:
                    found.add((name, outer.name))
    return found


def _dual(target: LieType, weight: Weight) -> Weight:
    """Return the highest weight of the dual, with the charges reversed."""
    size = target.semisimple_rank
    return target.check([*target.dual(weight)[:size], *(-q for q in weight[size:])])


def _parities(weights: Sequence[Weight]) -> list[int]:
    """Return the coordinates modulo two in a basis of the lattice they span."""
    basis: list[list[Fraction]] = []
    for weight in weights:
        row = list(weight)
        for k, pivot_row in enumerate(basis):
            pivot = next(i for i, v in enumerate(pivot_row) if v)
            while row[pivot]:
                quotient = row[pivot] // pivot_row[pivot]
                row = [a - quotient * b for a, b in zip(row, pivot_row, strict=True)]
                if row[pivot]:
                    pivot_row, row = row, pivot_row
                    basis[k] = pivot_row
        if any(row):
            basis.append(row)
            basis.sort(key=lambda r: next(i for i, v in enumerate(r) if v))
    masks = []
    for weight in weights:
        row, mask = list(weight), 0
        for k, pivot_row in enumerate(basis):
            pivot = next(i for i, v in enumerate(pivot_row) if v)
            ratio = row[pivot] / pivot_row[pivot]
            assert ratio.denominator == 1
            row = [a - ratio * b for a, b in zip(row, pivot_row, strict=True)]
            mask |= (int(ratio) & 1) << k
        masks.append(mask)
    return masks
