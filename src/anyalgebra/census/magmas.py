"""A short route between :func:`anyalgebra.easy.magma` and the census.

The census works on flat operation tables: the product ``a * b`` of the
elements numbered ``a`` and ``b`` sits at position ``a * n + b``.  This
module builds a complete census of binary tables from law names, and moves
tables between that form and :class:`anyalgebra.easy.Magma`::

    from anyalgebra.census.magmas import classify_magmas, isomorphism

    found = classify_magmas(3, "associative")
    print(found.accepted_labeled_count, found.orbit_count)  # 113 24
    print(found.orbits[0].magma().table())

Every table is enumerated, so the size is small: the default refuses more
than a million candidate tables, which already excludes four elements.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import isqrt

from anyalgebra.easy import EasyError, Magma, magma

from .bounds import CensusOrdering, EnumerationBounds
from .classify import OrbitClassification, classify_reference_orbits
from .constraints import CensusConstraint, ConstraintSet
from .equivalence import EquivalencePolicy
from .isomorphism import ComparisonOutcome, compare_isomorphism
from .reference import enumerate_reference
from .spec import CensusSpec, CensusSpecCore

LAWS = ("associative", "commutative", "idempotent", "quasigroup")


def _law(law: str | CensusConstraint) -> CensusConstraint:
    if type(law) is CensusConstraint:
        return law
    if law == "associative":
        return CensusConstraint.associative()
    if law == "commutative":
        return CensusConstraint.commutative()
    if law == "idempotent":
        return CensusConstraint.idempotent()
    if law == "quasigroup":
        return CensusConstraint.quasigroup()
    raise EasyError("law", f"unknown law {law!r}; the named laws are {', '.join(LAWS)}")


def binary_core(size: int, *, name: str | None = None) -> CensusSpecCore:
    """Return the census core for binary operations on ``size`` elements."""
    return CensusSpecCore.create(
        carrier_size=size, arity=2, corpus_name=name or f"binary-{size}"
    )


def classify_magmas(
    size: int,
    *laws: str | CensusConstraint,
    up_to: str = "relabeling",
    max_tables: int = 1_000_000,
    max_memory_bytes: int = 50_000_000,
) -> OrbitClassification:
    """Enumerate every binary table on ``size`` elements that obeys the laws.

    ``laws`` are names from :data:`LAWS` or ready census constraints.
    ``up_to="relabeling"`` groups the tables that differ by a renaming of
    the elements; ``up_to="nothing"`` keeps every labelled table apart.
    The result counts the accepted tables and lists one canonical
    representative per class: ``orbit.magma()`` turns it into a magma.
    """
    if type(size) is not int or size < 1:
        raise EasyError("shape", "the number of elements must be a positive integer")
    if up_to not in ("relabeling", "nothing"):
        raise EasyError("equivalence", "up_to must be 'relabeling' or 'nothing'")
    tables = size ** (size * size)
    if tables > max_tables:
        raise EasyError(
            "bound",
            f"{size} elements have {tables} tables, more than max_tables={max_tables}",
        )
    names = (law if isinstance(law, str) else law.kind for law in laws)
    core = binary_core(size, name="-".join(("magmas", str(size), *names)))
    equivalence = (
        EquivalencePolicy.relabeling(core)
        if up_to == "relabeling"
        else EquivalencePolicy.literal(core)
    )
    spec = CensusSpec.create(
        carrier_size=size,
        arity=2,
        constraints=ConstraintSet.create(core, tuple(_law(law) for law in laws)),
        equivalence=equivalence,
        ordering=CensusOrdering.reference(),
        bounds=EnumerationBounds.create(
            max_candidates=tables,
            max_orbits=tables,
            max_work_units=30 * tables,
            max_memory_bytes=max_memory_bytes,
        ),
    )
    return classify_reference_orbits(enumerate_reference(spec))


def outputs(source: Magma) -> tuple[int, ...]:
    """Return the flat census table of a total magma.

    Elements are numbered by their position in ``source.elements``.
    """
    items = source.elements
    found = []
    for a in items:
        for b in items:
            value = source(a, b)
            if value is None:
                raise EasyError(
                    "partial",
                    f"{source.name} is partial: {a}{source.symbol}{b} is undefined",
                )
            found.append(items.index(value))
    return tuple(found)


def from_outputs(
    table: Sequence[int],
    *,
    elements: Sequence[object] | None = None,
    name: str = "M",
    symbol: str = "*",
) -> Magma:
    """Return the magma of a flat census table.

    The elements are ``0, 1, ..., n - 1`` unless ``elements`` names them.
    """
    cells = tuple(table)
    size = isqrt(len(cells))
    if size == 0 or size * size != len(cells):
        raise EasyError("shape", "a binary table has n * n entries")
    if any(type(value) is not int or not 0 <= value < size for value in cells):
        raise EasyError("table", f"the entries must be integers from 0 to {size - 1}")
    items = tuple(range(size)) if elements is None else tuple(elements)
    if len(items) != size:
        raise EasyError("shape", f"the table needs {size} elements")
    position = {item: index for index, item in enumerate(items)}

    def product(a: object, b: object) -> object:
        return items[cells[position[a] * size + position[b]]]

    return magma(items, product, name=name, symbol=symbol)


def isomorphism(first: Magma, second: Magma) -> ComparisonOutcome:
    """Decide whether two total magmas of the same size are isomorphic.

    The result is the census outcome: :class:`Isomorphic` carries the
    renaming as ``permutation_images`` (element ``i`` of ``first`` goes to
    element ``permutation_images[i]`` of ``second``), and a negative answer
    says how it was proved.
    """
    if len(first.elements) != len(second.elements):
        raise EasyError("shape", "isomorphic magmas need the same number of elements")
    core = binary_core(len(first.elements))
    return compare_isomorphism(
        core, outputs(first), outputs(second), EquivalencePolicy.relabeling(core)
    )
