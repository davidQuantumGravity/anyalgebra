"""Representations far too large to write down weight by weight."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

import anyalgebra.branching as ab
from anyalgebra._chambers import Chambers, weyl_order
from anyalgebra.weights import LieType, lie_type

EQUAL_RANK = ("G2", "B3", "C3", "A4", "D4", "F4", "B4", "D5", "E6")


@pytest.mark.parametrize("name", EQUAL_RANK)
def test_chambers_agree_with_the_weight_by_weight_projection(name: str) -> None:
    rng = random.Random(name)
    checked = 0
    for embedding in ab.explore(name).maximal():
        chambers = embedding._chambers
        if chambers is None:
            continue
        source, target = embedding.source, embedding.target
        for _ in range(4):
            weight = [0] * source.rank
            for _ in range(rng.randint(1, 2)):
                weight[rng.randrange(source.rank)] += 1
            if source.dimension(weight) > 6000:
                continue
            full = source._lattice.project(
                weight, embedding.projection, target.semisimple_rank
            )
            assert full is not None
            assert target.decompose(chambers.project(weight)) == target.decompose(full)
            checked += 1
    assert checked > 3


def test_when_chambers_apply() -> None:
    e8 = {e.identifier: e for e in ab.explore("E8").maximal()}
    chambers = e8["E8.extended.node0.D8"]._chambers
    assert chambers is not None and chambers.count == 135
    assert e8["E8.F4+G2"]._chambers is None
    # A small orbit is faster weight by weight.
    d5 = ab.explore("D5").maximal()[0]
    assert d5._chambers is None or not d5._chambers.worthwhile((0,) * 5)
    charged = lie_type("A1+U1")
    identity = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    assert Chambers.of(charged, charged, identity) is None


def test_weyl_group_orders() -> None:
    assert weyl_order([("A", 4)]) == 120
    assert weyl_order([("B", 3), ("A", 1)]) == 96
    assert weyl_order([("D", 4)]) == 192
    assert weyl_order([("E", 8)]) == 696729600


LARGE = (
    ("E8.extended.node0.D8", (0, 0, 0, 0, 1, 0, 0, 0), 146325270),
    ("E8.extended.node1.A8", (0, 0, 0, 0, 1, 0, 0, 0), 146325270),
    ("E8.extended.node7.E7+A1", (0, 0, 0, 0, 1, 0, 0, 0), 146325270),
    ("E8.extended.node6.E6+A2", (1, 0, 0, 0, 0, 0, 0, 1), 779247),
)


@pytest.mark.parametrize(("identifier", "highest", "dimension"), LARGE)
def test_large_branchings(
    identifier: str, highest: tuple[int, ...], dimension: int
) -> None:
    embedding = next(
        e for e in ab.explore("E8").maximal() if e.identifier == identifier
    )
    source, target = embedding.source, embedding.target
    content = embedding.branch(highest)
    assert source.dimension(highest) == dimension == target.total_dimension(content)
    assert min(content.values()) > 0
    # The quadratic index is an independent check of the multiplicities.
    size = target.factors[0][1]
    factor = LieType([target.factors[0]])
    total = Fraction(0)
    for weight, count in content.items():
        others = target.dimension(weight) // factor.dimension(weight[:size])
        total += count * others * factor.index(weight[:size])
    assert total == source.index(highest) * embedding.index()[0]


def test_large_tensor_products_and_characters() -> None:
    e8 = lie_type("E8")
    a, b = (0, 1, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 1, 0)
    content = e8.tensor(a, b)
    assert e8.total_dimension(content) == 147250 * 30380
    a7 = lie_type("A7")
    dominant = a7.dominant_character((1,) * 7)
    assert a7.dimension((1,) * 7) == 2**28
    assert len(dominant) == 167
    # The zero weight of the module with highest weight rho.
    assert max(dominant.values()) == max(
        m for w, m in dominant.items() if sum(w) == min(sum(v) for v in dominant)
    )
