"""Branching to a subalgebra of equal rank without writing out the weights.

Let every root of the subalgebra be a root of the source.  Then each Weyl
chamber of the source lies inside one chamber of the subalgebra, and the
dominant chamber of the subalgebra consists of ``|W| / |W'|`` chambers of the
source.  A dominant weight ``m`` of the source has one image in each of them,
and these images are exactly the weights of its orbit that are dominant for
the subalgebra.  There are 135 chambers for ``D8`` in ``E8``, where an orbit
can have 696729600 weights.

A chamber is stored by the projected images of the fundamental weights.  The
chambers form a convex region, so all of them are reached by crossing walls.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import factorial, lcm
from typing import TYPE_CHECKING

from anyalgebra.easy import EasyError
from anyalgebra.lie import RationalVector, inverse

if TYPE_CHECKING:
    from anyalgebra.weights import Character, LieType, Number, Weight

Images = tuple[tuple[int, ...], ...]

_EXCEPTIONAL_ORDERS = {
    ("E", 6): 51840,
    ("E", 7): 2903040,
    ("E", 8): 696729600,
    ("F", 4): 1152,
    ("G", 2): 12,
}
_MOST_CHAMBERS = 60000


def weyl_order(factors: Sequence[tuple[str, int]]) -> int:
    """Return the order of the Weyl group of a sum of simple types."""
    total = 1
    for family, rank in factors:
        if family == "A":
            total *= factorial(rank + 1)
        elif family in "BC":
            total *= 2**rank * factorial(rank)
        elif family == "D":
            total *= 2 ** (rank - 1) * factorial(rank)
        else:
            total *= _EXCEPTIONAL_ORDERS[family, rank]
    return total


class Chambers:
    """The chambers of the source inside the dominant chamber of a subalgebra."""

    def __init__(
        self, source: LieType, target: LieType, projection: Sequence[Weight]
    ) -> None:
        self.source, self.target = source, target
        self.count = weyl_order(source.factors) // weyl_order(target.factors)
        self._size = target.semisimple_rank
        self._scales = tuple(lcm(*(v.denominator for v in row)) for row in projection)
        self._start: Images = tuple(
            tuple(
                int(row[j] * scale)
                for row, scale in zip(projection, self._scales, strict=True)
            )
            for j in range(source.rank)
        )
        self._images: tuple[Images, ...] | None = None

    @classmethod
    def of(
        cls, source: LieType, target: LieType, projection: Sequence[Weight]
    ) -> Chambers | None:
        """Return the chambers, or None when the method does not apply."""
        size = target.semisimple_rank
        if source.abelian or target.rank != source.rank or not size:
            return None
        # A label of the target is the pairing with a coroot of the source.
        coroots = set()
        for coefficients, labels in source.positive_roots:
            half = source._pair(labels, coefficients) / 2
            coroot = tuple(
                c * length / 2 / half
                for c, length in zip(coefficients, source.lengths, strict=True)
            )
            coroots |= {coroot, tuple(-v for v in coroot)}
        if any(tuple(row) not in coroots for row in projection[:size]):
            return None
        try:
            inverse(projection)
        except EasyError:
            return None
        found = cls(source, target, projection)
        return found if found.count <= _MOST_CHAMBERS else None

    def worthwhile(self, highest: Sequence[Number]) -> bool:
        """Say whether the orbits together have more weights than there are chambers."""
        top, _ = self.source._lattice.split(highest)
        order = weyl_order(self.source.factors)
        total = 0
        for weight in self.source._lattice.dominant(top):
            total += order // self._stabilizer(weight)
            if total > self.count:
                return True
        return False

    def _stabilizer(self, weight: Sequence[int]) -> int:
        """Return the order of the subgroup of the Weyl group that fixes a weight."""
        # The number of roots orthogonal to the weight, height by height
        # (Macdonald), gives the order as a product.
        ratio = Fraction(1)
        for coefficients, _ in self.source.positive_roots:
            if not any(c and v for c, v in zip(coefficients, weight, strict=True)):
                height = sum(
                    c * length
                    for c, length in zip(coefficients, self.source.lengths, strict=True)
                ) / self._length(coefficients)
                ratio *= (height + 1) / height
        return int(ratio)

    def _length(self, coefficients: tuple[int, ...]) -> Fraction:
        return self.source._pair(self.source._labels(coefficients), coefficients)

    def _fold(self, images: Images) -> Images:
        """Move a chamber into the dominant chamber of the target."""
        cartan = self.target.cartan
        size = self._size
        rows = [list(row) for row in images]
        while True:
            middle = [sum(row[j] for row in rows) for j in range(size)]
            index = next((j for j, value in enumerate(middle) if value < 0), None)
            if index is None:
                return tuple(tuple(row) for row in rows)
            for row in rows:
                factor = row[index]
                if factor:
                    for j in range(size):
                        row[j] -= factor * cartan[index][j]

    @property
    def images(self) -> tuple[Images, ...]:
        """Return the images of the fundamental weights for every chamber."""
        if self._images is not None:
            return self._images
        cartan = [
            [(j, c) for j, c in enumerate(row) if c] for row in self.source.cartan
        ]
        size, width = self._size, len(self._scales)
        start = self._fold(self._start)
        found = {start}
        pending = [start]
        while pending:
            current = pending.pop()
            for i, row in enumerate(cartan):
                # w s_i sends the i-th fundamental weight to w(omega_i - alpha_i).
                moved = tuple(
                    current[i][k] - sum(c * current[j][k] for j, c in row)
                    for k in range(width)
                )
                if min(moved[:size]) < 0:
                    continue
                following = (*current[:i], moved, *current[i + 1 :])
                if following not in found:
                    found.add(following)
                    pending.append(following)
        if len(found) != self.count:  # pragma: no cover - the region is convex
            raise ArithmeticError("the chambers do not add up")
        self._images = tuple(found)
        return self._images

    def project(self, highest: Sequence[Number]) -> Character:
        """Return the weights that are dominant for the target, projected."""
        top, _ = self.source._lattice.split(highest)
        dominant = self.source._lattice.dominant(top)
        width = len(self._scales)
        total: dict[tuple[int, ...], int] = {}
        for weight, multiplicity in dominant.items():
            support = [(j, m) for j, m in enumerate(weight) if m]
            orbit = {
                tuple(sum(m * images[j][k] for j, m in support) for k in range(width))
                for images in self.images
            }
            for image in orbit:
                total[image] = total.get(image, 0) + multiplicity
        return {
            RationalVector(
                Fraction(v, scale) for v, scale in zip(image, self._scales, strict=True)
            ): multiplicity
            for image, multiplicity in total.items()
        }
