"""Exact multiplication for rational binary algebras.

The immutable structure constants remain authoritative. No change of
coefficient domain, basis order, parent or bracketing is implicit here.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import zip_longest
from typing import TYPE_CHECKING

from anyalgebra._bilinear import Formula
from anyalgebra._contraction import (
    Coordinates,
    _Table,
    binary,
    coordinates,
    fraction,
    route,
)
from anyalgebra.algebra.multilinear import _evaluate_terms
from anyalgebra.core.elements import SparseElement

if TYPE_CHECKING:
    from anyalgebra.easy import Algebra, Element


@dataclass(frozen=True, eq=False)
class Multiplication:
    """A callable exact product bound to a single algebra handle.

    A.multiplication() returns the same operation as x * y.
    Counts are for dense inputs, excluding constant factors, signs and
    denominator management. The actual route can vary with the operands.
    """

    algebra: Algebra
    method: str = "auto"

    def __post_init__(self) -> None:
        from anyalgebra.easy import EasyError

        if self.method not in ("auto", "indexed", "integer", "bilinear", "reference"):
            raise EasyError("method", f"unknown multiplication method {self.method!r}")

    @cached_property
    def _table(self) -> _Table:
        return self.algebra._product_table

    @cached_property
    def _element_type(self) -> type[Element]:
        # The convenience module imports Multiplication. Resolve its element
        # class lazily, once per handle, outside the repeated scalar work.
        from anyalgebra.easy import Element

        return Element

    @cached_property
    def _formula(self) -> Formula | None:
        if self.algebra.structure.operation._native_type is None:
            return None
        if self.method == "bilinear":
            return self._table.formula
        if self.method == "auto" and self._table.denominator is not None:
            rule = self._table.formula
            if rule.products < len(self._table.cells):
                return rule
        return None

    @property
    def algorithm(self) -> str:
        """The dense formula whose arithmetic counts are reported."""
        if self.algebra.structure.operation._native_type is None:
            return "reference"
        if self._formula is not None:
            return self._formula.name
        if self.method == "auto":
            return "integer" if self._table.denominator is not None else "indexed"
        return self.method

    @property
    def scalar_multiplications(self) -> int:
        """Products of two input-dependent scalars on dense coordinates."""
        if self.algorithm == "reference":
            return len(self.algebra.structure.operation.constants.entries)
        if self._formula is not None:
            return self._formula.products
        return len(self._table.cells)

    @property
    def additions(self) -> int:
        """Binary additions and subtractions in the dense formula."""
        if self._formula is not None:
            return self._formula.input_additions + self._formula.output_additions
        if self.algorithm == "reference":
            terms = self.algebra.structure.operation.constants.entries
            return len(terms) - len({key[-1] for key, _ in terms})
        cells = self._table.cells.values()
        return sum(map(len, cells)) - len({k for cell in cells for k, _ in cell})

    def _prepare(
        self, left: Element, right: Element
    ) -> tuple[Coordinates, Coordinates] | None:
        cls = self._element_type
        structure = self.algebra.structure
        for x in (left, right):
            if (
                not isinstance(x, cls)
                or x.algebra is not self.algebra
                or type(x.raw) is not SparseElement
                or x.raw.parent is not structure.module
            ):
                from anyalgebra.easy import EasyError

                raise EasyError(
                    "parent",
                    "the operation and both elements must use the same algebra",
                )
        if not structure.operation._native_inputs((left.raw, right.raw)):
            return None
        return coordinates(left.raw), coordinates(right.raw)

    def method_for(self, left: Element, right: Element) -> str:
        """Report the method that will evaluate this specific pair."""
        pair = self._prepare(left, right)
        if pair is None:
            return "reference"
        return route(self.algebra.structure, *pair, self.method)[0]

    def multiply(self, left: Element, right: Element) -> Element:
        """Multiply two elements in their original order."""
        pair = self._prepare(left, right)
        if self.method == "reference" or pair is None:
            raw = _evaluate_terms(self.algebra.structure, (left.raw, right.raw))
        else:
            raw = binary(self.algebra.structure, *pair, self.method)
        return self._element_type(self.algebra, raw)

    __call__ = multiply

    def verify(self) -> bool:
        """Check the index, scaling and any formula against the exact tensor.

        The formula check evaluates all ordered basis pairs with dispatch
        disabled, including pairs which would use the sparse path normally.
        Custom coefficient methods require the reference evaluator and
        cannot be certified by a rational coefficient comparison.
        """
        operation = self.algebra.structure.operation
        if operation._native_type is None:
            return False
        source = operation.constants.entries
        cells = self._table.cells
        indexed = (((i, j, k), q) for (i, j), cell in cells.items() for k, q in cell)
        expected = ((key, fraction(c.value)) for key, c in source)
        if any(a != b for a, b in zip_longest(indexed, expected)):
            return False
        if self.method in ("integer", "bilinear") or (
            self.method == "auto" and self._table.denominator is not None
        ):
            d, integers = self._table.integral
            if len(integers) != len(cells) or not all(
                tuple((k, Fraction(v, d)) for k, v in integers.get(pair, ())) == cell
                for pair, cell in cells.items()
            ):
                return False
            if self._formula is not None:
                return self._formula.matches(d, integers)
        return True
