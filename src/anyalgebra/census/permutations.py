"""Constructive deterministic permutation groups for census equivalence policies."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import permutations
from math import factorial

from anyalgebra.core.errors import AnyAlgebraError

from .equivalence import EquivalencePolicy


MAX_GENERATED_PERMUTATIONS = 1_000_000


class PermutationGenerationError(AnyAlgebraError, ValueError):
    """A permutation, policy, or bounded generation request was invalid."""

    def __init__(
        self, *, field: str, reason: str, requested: int | None = None
    ) -> None:
        self.field = field
        self.reason = reason
        self.requested = requested
        super().__init__(f"invalid carrier permutation {field}: {reason}")


def _policy(value: object) -> EquivalencePolicy:
    if type(value) is not EquivalencePolicy:
        raise PermutationGenerationError(
            field="policy", reason="must be an exact EquivalencePolicy"
        )
    return value


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class CarrierPermutation:
    """One policy-owned old-index-to-new-index carrier bijection."""

    policy: EquivalencePolicy
    images: tuple[int, ...]
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise PermutationGenerationError(field="permutation", reason="is factory-owned")

    def __init_subclass__(cls, **kwargs: object) -> None:
        del cls, kwargs
        raise TypeError("CarrierPermutation cannot be subclassed")

    @classmethod
    def create(
        cls, policy: EquivalencePolicy, images: tuple[int, ...]
    ) -> CarrierPermutation:
        if cls is not CarrierPermutation:
            raise PermutationGenerationError(
                field="permutation", reason="factory requires exact type"
            )
        checked = _policy(policy)
        if type(images) is not tuple:
            raise PermutationGenerationError(
                field="images", reason="must be an exact tuple"
            )
        try:
            allowed = checked.allows(images)
        except Exception as error:
            raise PermutationGenerationError(
                field="images", reason="must be a carrier bijection"
            ) from error
        if not allowed:
            raise PermutationGenerationError(
                field="images", reason="bijection is forbidden by the policy"
            )
        return cls._create(checked, images)

    @classmethod
    def _create(
        cls, policy: EquivalencePolicy, images: tuple[int, ...]
    ) -> CarrierPermutation:
        value = object.__new__(CarrierPermutation)
        object.__setattr__(value, "policy", policy)
        object.__setattr__(value, "images", images)
        return value

    @classmethod
    def identity(cls, policy: EquivalencePolicy) -> CarrierPermutation:
        checked = _policy(policy)
        return cls.create(checked, tuple(range(checked.carrier_size)))

    def __call__(self, old_index: int) -> int:
        if type(old_index) is not int or not 0 <= old_index < len(self.images):
            raise PermutationGenerationError(
                field="element", reason="must be a carrier index"
            )
        return self.images[old_index]

    def inverse(self) -> CarrierPermutation:
        """Return the new-index-to-old-index inverse under the same literal policy."""
        images = [0] * len(self.images)
        for old, new in enumerate(self.images):
            images[new] = old
        return CarrierPermutation._create(self.policy, tuple(images))

    def then(self, after: CarrierPermutation) -> CarrierPermutation:
        """Compose old-to-new maps as ``after(self(old))``."""
        if type(after) is not CarrierPermutation or after.policy is not self.policy:
            raise PermutationGenerationError(
                field="policy", reason="composition requires the literal same policy"
            )
        return CarrierPermutation._create(
            self.policy, tuple(after.images[image] for image in self.images)
        )

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is CarrierPermutation
            and self.policy == other.policy
            and self.images == other.images
        )

    def __repr__(self) -> str:
        if len(self.images) <= 16:
            return (
                f"CarrierPermutation(size={len(self.images)}, images={self.images!r})"
            )
        return f"CarrierPermutation(size={len(self.images)})"


def _ordered(
    policy: EquivalencePolicy,
    colors: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[int, Iterator[CarrierPermutation]]:
    """Stream complete image tuples in lexicographic order.

    Intersect each movable sort block with the requested source and target
    colors. Equal block sizes give independent factorial counts, including
    when a search stops after its first witness.
    """
    checked = _policy(policy)
    if checked.permutation_count > MAX_GENERATED_PERMUTATIONS:
        raise PermutationGenerationError(
            field="permutation_count",
            reason="generation safety limit exceeded",
            requested=checked.permutation_count,
        )
    n = checked.carrier_size
    fixed = set(checked.fixed_elements)
    blocks = [
        tuple(i for i in b.elements if i not in fixed) for b in checked.sort_blocks
    ]
    count = 1
    for block in blocks:
        count *= factorial(len(block))
    if count != checked.permutation_count:
        raise PermutationGenerationError(
            field="permutation_count", reason="constructive count mismatch"
        )
    if colors is None:
        left = right = (0,) * n
    else:
        left, right = colors
        if any(left[i] != right[i] for i in fixed):
            return 0, iter(())
    choices: dict[int, tuple[int, ...]] = {}
    images = list(range(n))
    count = 1
    for block in blocks:
        targets: dict[int, list[int]] = {}
        sources: dict[int, list[int]] = {}
        for i in block:
            targets.setdefault(right[i], []).append(i)
            sources.setdefault(left[i], []).append(i)
        for color, indices in sources.items():
            options = tuple(sorted(targets.get(color, ())))
            if len(options) != len(indices):
                return 0, iter(())
            count *= factorial(len(options))
            if len(options) == 1:
                images[indices[0]] = options[0]
            else:
                for i in indices:
                    choices[i] = options
    if not choices:
        return 1, iter((CarrierPermutation._create(checked, tuple(images)),))
    if len(choices) == n and len(choices[0]) == n:
        return count, (
            CarrierPermutation._create(checked, p) for p in permutations(range(n))
        )
    movable = sorted(choices)
    used: set[int] = set()

    def visit(depth: int) -> Iterator[CarrierPermutation]:
        if depth == len(movable):
            yield CarrierPermutation._create(checked, tuple(images))
            return
        i = movable[depth]
        for target in choices[i]:
            if target not in used:
                images[i] = target
                used.add(target)
                yield from visit(depth + 1)
                used.remove(target)

    return count, visit(0)


def generate_allowed_permutations(
    policy: EquivalencePolicy,
) -> tuple[CarrierPermutation, ...]:
    """Generate exactly the declared group, sorted by complete image tuples."""
    count, values = _ordered(policy)
    group = tuple(values)
    if len(group) != count:
        raise PermutationGenerationError(
            field="permutation_count", reason="constructive count mismatch"
        )
    return group


__all__ = (
    "MAX_GENERATED_PERMUTATIONS",
    "CarrierPermutation",
    "PermutationGenerationError",
    "generate_allowed_permutations",
)
