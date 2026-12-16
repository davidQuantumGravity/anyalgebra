"""The short route between convenience-layer magmas and the census.

The counts are the numbers of semigroups of order 2 and 3: 8 and 113
labelled tables (OEIS A023814), 5 and 24 up to isomorphism (OEIS A027851).
"""

from __future__ import annotations

from typing import cast

import pytest

import anyalgebra.easy as aa
from anyalgebra.census.constraints import CensusConstraint, ConstraintSet
from anyalgebra.census.isomorphism import Isomorphic, InvariantNonIsomorphic
from anyalgebra.census.magmas import (
    LAWS,
    binary_core,
    classify_magmas,
    from_outputs,
    isomorphism,
    outputs,
)


def _max(a: object, b: object) -> object:
    return max(cast(int, a), cast(int, b))


def _min(a: object, b: object) -> object:
    return min(cast(int, a), cast(int, b))


def _xor(a: object, b: object) -> object:
    return cast(int, a) ^ cast(int, b)


def test_associative_constraint_is_the_equation_it_names() -> None:
    law = CensusConstraint.associative()
    assert law.kind == "equation"
    assert dict(law.parameters) == {"variable_count": 3}
    assert law == CensusConstraint.associative()
    ConstraintSet.create(binary_core(2), (law,))


@pytest.mark.parametrize(("size", "labelled", "classes"), ((2, 8, 5), (3, 113, 24)))
def test_semigroups_are_counted_from_a_law_name(
    size: int, labelled: int, classes: int
) -> None:
    found = classify_magmas(size, "associative")
    assert found.accepted_labeled_count == labelled
    assert found.orbit_count == classes
    assert all(orbit.magma().check("associative") for orbit in found.orbits)


def test_laws_combine_and_constraints_pass_through() -> None:
    groups = classify_magmas(3, "associative", "quasigroup")
    assert groups.orbit_count == 1
    assert groups.accepted_labeled_count == 3  # the identity can be any element
    same = classify_magmas(3, CensusConstraint.associative(), "quasigroup")
    assert same.orbit_count == 1
    labelled = classify_magmas(2, "commutative", up_to="nothing")
    assert labelled.orbit_count == labelled.accepted_labeled_count == 8
    assert set(LAWS) == {"associative", "commutative", "idempotent", "quasigroup"}


def test_orbits_print_and_become_magmas() -> None:
    found = classify_magmas(2, "associative")
    orbit = found.orbits[0]
    assert repr(orbit) == (
        f"CanonicalOrbit(representative_outputs={orbit.representative_outputs}, "
        f"full_orbit_size={orbit.full_orbit_size}, "
        f"accepted_member_count={orbit.accepted_member_count})"
    )
    assert repr(orbit.members[0]).startswith("OrbitMember(candidate_index=")
    s = orbit.magma(name="S", symbol="+")
    assert s.name == "S" and s.symbol == "+" and s.elements == (0, 1)
    assert outputs(s) == orbit.representative_outputs


def test_tables_move_both_ways_with_named_elements() -> None:
    xor = aa.magma(("a", "b"), lambda x, y: "a" if x == y else "b")
    assert outputs(xor) == (0, 1, 1, 0)
    again = from_outputs((0, 1, 1, 0), elements=("a", "b"), name="xor")
    assert again("a", "b") == "b" and again.identity() == "a"


def test_isomorphism_of_magmas() -> None:
    maximum = aa.magma((0, 1), _max)
    minimum = aa.magma((0, 1), _min)
    xor = aa.magma((0, 1), _xor)
    same = isomorphism(maximum, minimum)
    assert isinstance(same, Isomorphic) and same.permutation_images == (1, 0)
    assert isinstance(isomorphism(maximum, xor), InvariantNonIsomorphic)


def test_requests_without_a_meaning_fail_with_typed_errors() -> None:
    partial = aa.magma((0, 1), lambda a, b: None if a else b)
    cases = (
        (lambda: classify_magmas(0), "shape"),
        (lambda: classify_magmas(2, "unital"), "law"),
        (lambda: classify_magmas(2, up_to="isotopy"), "equivalence"),
        (lambda: classify_magmas(4, "associative"), "bound"),
        (lambda: outputs(partial), "partial"),
        (lambda: from_outputs((0, 1, 1)), "shape"),
        (lambda: from_outputs((0, 2, 1, 0)), "table"),
        (lambda: from_outputs((0, 1, 1, 0), elements=("a",)), "shape"),
        (lambda: isomorphism(aa.magma((0,), _max), aa.magma((0, 1), _max)), "shape"),
    )
    for attempt, code in cases:
        with pytest.raises(aa.EasyError) as caught:
            attempt()
        assert caught.value.code == code
