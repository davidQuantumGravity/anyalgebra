"""Complete exceptional catalog and user-facing branching exploration."""

from __future__ import annotations

from fractions import Fraction
import re

import pytest

import anyalgebra.branching as ab
import anyalgebra.weights as aw
from anyalgebra.easy import EasyError

T = aw.lie_type


def _by_id(source: str, identifier: str) -> ab.Embedding:
    return next(
        step
        for step in ab.maximal_subalgebras(T(source))
        if step.identifier == identifier
    )


def test_e8_catalog_has_every_exceptional_maximal_embedding() -> None:
    steps = ab.maximal_subalgebras(T("E8"))
    assert [step.target.name for step in steps] == [
        "D8",
        "A8",
        "A4+A4",
        "E6+A2",
        "E7+A1",
        "F4+G2",
        "A2+A1",
        "B2",
        "A1",
        "A1",
        "A1",
    ]
    assert [step.identifier for step in steps[-3:]] == [
        "E8.A1.v",
        "E8.A1.vi",
        "E8.A1.vii",
    ]
    assert [tuple(int(value) for value in step.index()) for step in steps[-3:]] == [
        (1240,),
        (760,),
        (520,),
    ]


@pytest.mark.parametrize("name", ["G2", "F4", "E6", "E7", "E8"])
def test_every_exceptional_catalog_entry_preserves_the_adjoint(name: str) -> None:
    source = T(name)
    steps = ab.maximal_subalgebras(source)
    assert len({step.identifier for step in steps}) == len(steps)
    for step in steps:
        restricted = step.branch(source.highest_root())
        assert all(multiplicity > 0 for multiplicity in restricted.values())
        assert step.target.total_dimension(restricted) == source.algebra_dimension


@pytest.mark.parametrize(
    ("source", "identifier", "expected"),
    [
        ("F4", "F4.A1+G2", "52 = (5,7) + (1,14) + (3,1)"),
        ("E6", "E6.C4", "78 = 42 + 36"),
        ("E6", "E6.A2+G2", "78 = (8,7) + (1,14) + (8,1)"),
        ("E7", "E7.C3+G2", "133 = (14,7) + (21,1) + (1,14)"),
        ("E7", "E7.F4+A1", "133 = (26,3) + (52,1) + (1,3)"),
        ("E8", "E8.F4+G2", "248 = (26,7) + (52,1) + (1,14)"),
        (
            "E8",
            "E8.A2+A1",
            "248 = (27,3) + (8,7) + (10,5) + (10*,5) + (8,1) + (1,3)",
        ),
        ("E8", "E8.B2", "248 = 154 + 84 + 10"),
    ],
)
def test_exceptional_special_adjoint_branchings(
    source: str, identifier: str, expected: str
) -> None:
    kind = T(source)
    step = _by_id(source, identifier)
    assert step.show(kind.highest_root()) == expected
    assert step.target.total_dimension(step.branch(kind.highest_root())) == (
        kind.algebra_dimension
    )


def test_classical_catalog_adds_tensor_and_odd_orthogonal_embeddings() -> None:
    a5 = ab.maximal_subalgebras(T("A5"))
    tensor = [step for step in a5 if step.identifier == "A5.tensor.A2+A1"]
    assert len(tensor) == 1
    assert tensor[0].show((1, 0, 0, 0, 0)) == "6 = (3,2)"

    d5 = ab.maximal_subalgebras(T("D5"))
    odd = [step for step in d5 if step.identifier == "D5.odd-sum.B2+B2"]
    assert len(odd) == 1
    assert odd[0].show((1, 0, 0, 0, 0)) == "10 = (5,1) + (1,5)"


@pytest.mark.parametrize(
    ("source", "target", "highest", "identifier"),
    [
        ("A5", "A2", (2, 0), "A5.irreducible.A2.2-0"),
        ("B7", "A3", (1, 0, 1), "B7.irreducible.A3.1-0-1"),
        ("C7", "C3", (0, 0, 1), "C7.irreducible.C3.0-0-1"),
        ("C8", "C2", (1, 1), "C8.irreducible.C2.1-1"),
        ("D4", "A2", (1, 1), "D4.irreducible.A2.1-1"),
        ("D5", "C2", (2, 0), "D5.irreducible.C2.2-0"),
        ("D7", "C3", (0, 1, 0), "D7.irreducible.C3.0-1-0"),
        ("D7", "C2", (0, 2), "D7.irreducible.C2.0-2"),
        ("D7", "G2", (0, 1), "D7.irreducible.G2.0-1"),
        ("D8", "B4", (0, 0, 0, 1), "D8.irreducible.B4.0-0-0-1"),
        ("A9", "A2", (3, 0), "A9.irreducible.A2.3-0"),
        ("A14", "A2", (4, 0), "A14.irreducible.A2.4-0"),
        ("A14", "A2", (2, 1), "A14.irreducible.A2.2-1"),
        ("A15", "D5", (0, 0, 0, 1, 0), "A15.irreducible.D5.0-0-0-1-0"),
        ("B10", "B3", (0, 1, 0), "B10.irreducible.B3.0-1-0"),
        ("B10", "C3", (2, 0, 0), "B10.irreducible.C3.2-0-0"),
        ("B13", "A2", (2, 2), "B13.irreducible.A2.2-2"),
        ("B13", "B3", (2, 0, 0), "B13.irreducible.B3.2-0-0"),
        ("B13", "C4", (0, 1, 0, 0), "B13.irreducible.C4.0-1-0-0"),
        ("C10", "A5", (0, 0, 1, 0, 0), "C10.irreducible.A5.0-0-1-0-0"),
        ("D10", "A3", (0, 2, 0), "D10.irreducible.A3.0-2-0"),
        ("D12", "A4", (1, 0, 0, 1), "D12.irreducible.A4.1-0-0-1"),
        ("D13", "F4", (0, 0, 0, 1), "D13.irreducible.F4.0-0-0-1"),
        ("D14", "D4", (0, 1, 0, 0), "D14.irreducible.D4.0-1-0-0"),
    ],
)
def test_tabled_special_irreducible_classical_embeddings(
    source: str, target: str, highest: tuple[int, ...], identifier: str
) -> None:
    outer = T(source)
    steps = (
        ab.maximal_subalgebras(outer)
        if outer.rank <= 8
        else ab._classical_irreducibles(outer)
    )
    step = next(item for item in steps if item.identifier == identifier)
    assert step.target == T(target)
    assert step.kind == "irreducible"
    defining = (1, *(0 for _ in range(outer.rank - 1)))
    assert step.branch(defining) == {highest: 1}
    assert step.target.total_dimension(step.branch(outer.highest_root())) == (
        outer.algebra_dimension
    )


@pytest.mark.parametrize(
    ("source", "identifier"),
    [
        ("A9", "A9.irreducible.A2.3-0"),
        ("B10", "B10.irreducible.B3.0-1-0"),
        ("C10", "C10.irreducible.A5.0-0-1-0-0"),
        pytest.param("D13", "D13.irreducible.F4.0-0-0-1", marks=pytest.mark.slow),
    ],
)
def test_higher_rank_irreducibles_are_in_the_public_catalog(
    source: str, identifier: str
) -> None:
    assert any(
        step.identifier == identifier for step in ab.maximal_subalgebras(T(source))
    )


@pytest.mark.parametrize(
    ("source", "identifier", "target", "highest"),
    [
        ("A9", "A9.symmetric-square.A3.2-0-0", "A3", (2, 0, 0)),
        ("A9", "A9.exterior-square.A4.0-1-0-0", "A4", (0, 1, 0, 0)),
        ("A14", "A14.symmetric-square.A4.2-0-0-0", "A4", (2, 0, 0, 0)),
        (
            "A14",
            "A14.exterior-square.A5.0-1-0-0-0",
            "A5",
            (0, 1, 0, 0, 0),
        ),
        pytest.param(
            "A20",
            "A20.symmetric-square.A5.2-0-0-0-0",
            "A5",
            (2, 0, 0, 0, 0),
            marks=pytest.mark.slow,
        ),
    ],
)
def test_square_families_continue_beyond_rank_fifteen(
    source: str, identifier: str, target: str, highest: tuple[int, ...]
) -> None:
    step = _by_id(source, identifier)
    defining = (1, *(0 for _ in range(T(source).rank - 1)))
    assert step.target == T(target)
    assert step.branch(defining) == {highest: 1}


@pytest.mark.parametrize(
    ("source", "identifier", "target", "highest"),
    [
        ("B10", "B10.orthogonal-tensor.A1+B3", "A1+B3", (2, 1, 0, 0)),
        ("B17", "B17.orthogonal-tensor.B2+B3", "B2+B3", (1, 0, 1, 0, 0)),
        (
            "C10",
            "C10.orthogonal-symplectic-tensor.B2+C2",
            "B2+C2",
            (1, 0, 1, 0),
        ),
        (
            "C17",
            "C17.orthogonal-symplectic-tensor.B8+A1",
            "B8+A1",
            (1, 0, 0, 0, 0, 0, 0, 0, 1),
        ),
        ("D10", "D10.symplectic-tensor.A1+C5", "A1+C5", (1, 1, 0, 0, 0, 0)),
        (
            "D18",
            "D18.symplectic-tensor.C3+C3",
            "C3+C3",
            (1, 0, 0, 1, 0, 0),
        ),
    ],
)
def test_form_tensor_families_continue_beyond_rank_fifteen(
    source: str, identifier: str, target: str, highest: tuple[int, ...]
) -> None:
    outer = T(source)
    steps = (
        ab.maximal_subalgebras(outer)
        if outer.rank <= 15
        else ab._form_tensor_subalgebras(outer)
    )
    step = next(item for item in steps if item.identifier == identifier)
    defining = (1, *(0 for _ in range(T(source).rank - 1)))
    assert step.target == T(target)
    assert step.branch(defining) == {highest: 1}


def test_e8_explorer_reaches_the_d8_spin_embedding() -> None:
    paths = ab.explore("E8").paths("B4", max_steps=2)
    assert any(
        path.identifier == "E8.extended.node0.D8/D8.irreducible.B4.0-0-0-1"
        for path in paths
    )


def test_explorer_offers_one_path_all_paths_tree_and_comparison() -> None:
    explorer = ab.explore("E8")
    assert explorer.source == T("E8")
    assert explorer.coverage.complete
    assert "maximal connected reductive" in explorer.coverage.summary

    all_paths = explorer.paths("A1", max_steps=1)
    assert [path.identifier for path in all_paths] == [
        "E8.A1.v",
        "E8.A1.vi",
        "E8.A1.vii",
    ]
    assert explorer.paths("A1", max_steps=1, mode="first") == all_paths[:1]
    assert explorer.path("A1", max_steps=1, index=1) == all_paths[1]
    assert all_paths[1].types == ("E8", "A1")
    original_label = all_paths[1].steps[0].label
    assert all_paths[1].embedding is not all_paths[1].steps[0]
    assert all_paths[1].steps[0].label == original_label
    assert all_paths[1].show(T("E8").highest_root()).startswith("248 = 47 + 39")

    shown = explorer.show_paths("A1", T("E8").highest_root(), max_steps=1)
    assert "3 paths from E8 to A1" in shown
    assert "[2] E8 > A1 [E8.A1.vi]" in shown
    assert "248 = 47 + 39" in shown
    assert "Coverage: complete" in shown
    assert "Partial: deeper paths" in shown
    assert (
        "Not covered here: real representation types and invariant reality "
        "structures; real-form compatibility for noncompact forms without a "
        "certified table; disconnected groups; finite subgroups" in shown
    )

    tree = explorer.tree(max_depth=1)
    assert tree.startswith("E8\n")
    assert "|- F4+G2 [E8.F4+G2]" in tree
    assert tree.count("A1 [E8.A1.") == 3
    assert "├─ F4+G2 [E8.F4+G2]" in explorer.tree(max_depth=1, style="unicode")

    comparison = explorer.compare(T("E8").highest_root(), "A1", max_steps=1)
    assert len(comparison.paths) == 3
    assert len(comparison.outcomes) == 3
    assert not comparison.all_equal


def test_explorer_retains_distinct_routes_with_equal_composites() -> None:
    explorer = ab.explore("D5")
    paths = explorer.paths("A2+A1+U1+U1", max_steps=2)
    assert paths
    assert len({path.identifier for path in paths}) == len(paths)
    assert all(len(path.steps) == 2 for path in paths)


def test_explorer_errors_are_actionable() -> None:
    explorer = ab.explore("E8")
    with pytest.raises(EasyError, match="mode"):
        explorer.paths("A1", mode="some")
    with pytest.raises(EasyError, match="no catalogued path"):
        explorer.path("A3+U1", max_steps=1)
    with pytest.raises(EasyError, match="path index"):
        explorer.path("A1", max_steps=1, index=10)
    with pytest.raises(EasyError, match="no catalogued path"):
        explorer.compare(T("E8").highest_root(), "A3+U1", max_steps=1)
    with pytest.raises(EasyError, match="style"):
        explorer.tree(style="decorative")


def test_classical_catalog_reports_its_open_boundary() -> None:
    coverage = ab.explore("A8").coverage
    assert not coverage.complete
    assert "special irreducible" in coverage.summary
    assert "above rank fifteen" in coverage.partial[0]
    assert coverage.separate_projects == (
        "real representation types and invariant reality structures",
        "real-form compatibility for noncompact forms without a certified table",
        "disconnected groups",
        "finite subgroups",
    )
    assert not ab.explore("E8+G2").coverage.complete


@pytest.mark.slow
def test_e8_minus_24_real_form_compatibility_is_complete_and_filterable() -> None:
    explorer = ab.explore("E8").real_form("E8(-24)")
    rows = explorer.maximal(include_incompatible=True)
    by_id = {row.embedding.identifier: row for row in rows}

    assert len(rows) == 11
    assert explorer.coverage.complete
    assert by_id["E8.extended.node0.D8"].target_forms == (
        "so(4,12)",
        "so*(16)",
    )
    assert by_id["E8.extended.node1.A8"].target_forms == (
        "su(3,6)",
        "su(2,7)",
    )
    assert by_id["E8.extended.node6.E6+A2"].target_forms == (
        "e6(2) + su(3)",
        "e6(-14) + su(1,2)",
        "e6 + su(1,2)",
        "e6(-26) + sl(3,R)",
    )
    assert by_id["E8.B2"].status == "incompatible"
    assert by_id["E8.A1.v"].status == "incompatible"
    assert by_id["E8.A1.vi"].status == "incompatible"
    assert by_id["E8.A1.vii"].status == "incompatible"
    assert [
        row.embedding.identifier for row in explorer.maximal(target_form="SO*(16)")
    ] == ["E8.extended.node0.D8"]

    shown = explorer.show(include_incompatible=True)
    assert "Real-form compatibility for e8(-24) in E8" in shown
    assert "so(4,12) | so*(16)" in shown
    assert "incompatible: no real form occurs in the complete source table" in shown


@pytest.mark.slow
def test_split_and_compact_e8_real_forms_cover_every_complex_embedding() -> None:
    split = ab.explore("E8").real_form("e8(8)")
    split_rows = split.maximal(include_incompatible=True)
    assert len(split_rows) == 11
    assert all(row.status == "compatible" for row in split_rows)
    assert split.compatibility("E8.A1.v").target_forms == ("sl(2,R)",)
    assert split.compatibility("E8.F4+G2").target_forms == (
        "f4(-20) + g2",
        "f4(4) + g2(2)",
    )

    compact = ab.explore("E8").real_form("E8")
    compact_rows = compact.maximal(include_incompatible=True)
    assert len(compact_rows) == 11
    assert all(row.status == "compatible" for row in compact_rows)
    assert compact.compatibility("E8.extended.node7.E7+A1").target_forms == (
        "e7 + su(2)",
    )


def test_real_form_rows_delegate_exact_complex_branching_and_validate_source() -> None:
    e8 = T("E8")
    row = ab.explore(e8).real_form("e8(-24)").compatibility("E8.extended.node7.E7+A1")
    assert row.branch(e8.highest_root()) == row.embedding.branch(e8.highest_root())
    assert row.show(e8.highest_root()).startswith(
        "e8(-24) > e7(-5) + su(2) | e7 + su(2) | e7(-25) + sl(2,R)"
    )

    with pytest.raises(EasyError, match="real form of E8"):
        ab.explore("E8").real_form("e7(-25)")
    with pytest.raises(EasyError, match="embedding identifier"):
        ab.explore("E8").real_form("e8(-24)").compatibility("E8.missing")


def test_real_forms_of_other_sources_are_computed() -> None:
    compact = ab.explore("F4").real_form("F4(-52)")
    assert compact.source_form == "f4"
    assert compact.coverage.complete
    assert compact.compatibility("F4.A1+G2").target_forms == ("su(2) + g2",)

    noncompact = ab.explore("F4").real_form("f4(-20)")
    assert noncompact.coverage.complete
    rows = {
        row.embedding.identifier: (row.status, row.target_forms)
        for row in noncompact.maximal(include_incompatible=True)
    }
    assert rows["F4.extended.node3.B4"] == ("compatible", ("so(8,1)", "so(9)"))
    assert rows["F4.A1+G2"] == ("compatible", ("sl(2,R) + g2",))
    assert rows["F4.A1.ii"] == ("incompatible", ())


SM = "A2+A1+U1+U1+U1"
TWENTY_SEVEN = (1, 0, 0, 0, 0, 0)


def _step(source: aw.LieType, name: str) -> ab.Embedding:
    return next(s for s in ab.maximal_subalgebras(source) if s.target.name == name)


def test_composite_labels_match_the_paths_found_by_search() -> None:
    explorer = ab.explore("E6")
    route = explorer.paths(SM, max_steps=3)[0]
    so10 = _step(T("E6"), "D5+U1")
    su5 = _step(so10.target, "A4+U1+U1")
    by_hand = so10.then(su5).then(_step(su5.target, SM))
    assert so10.label == "E6 > D5+U1 (node 0)"
    assert by_hand.label == route.label == route.embedding.label
    assert by_hand.label == "E6 > D5+U1 > A4+U1+U1 > " + SM
    assert by_hand.types == route.types
    assert by_hand.identifier == route.identifier
    assert so10.types == ("E6", "D5+U1")
    # Composing composites keeps every intermediate type.
    assert so10.then(su5.then(_step(su5.target, SM))).label == by_hand.label


def test_u1_charges_are_listed_oldest_first() -> None:
    so10 = _step(T("E6"), "D5+U1")
    su5 = so10.then(_step(so10.target, "A4+U1+U1"))
    # The 16 of SO(10) keeps its E6 charge 1 in the first place.
    assert su5.show(TWENTY_SEVEN) == (
        "27 = 10(1,-1) + 5(-2,2) + 5*(1,3) + 5*(-2,-2) + 1(4,0) + 1(1,-5)"
    )
    # The rows of the projection that were charges stay in place.
    assert su5.projection[-2] == so10.projection[-1]
    # The highest weight of the 27 is the singlet with E6 charge 4.
    assert repr(so10.project(TWENTY_SEVEN)) == "(0, 0, 0, 0, 0, 4)"
    assert repr(su5.project(TWENTY_SEVEN)) == "(0, 0, 0, 0, 4, 0)"
    assert repr(su5.index()) == "(1,)"


def test_compare_can_merge_or_drop_u1_bases() -> None:
    explorer = ab.explore("E6")
    exact = explorer.compare(TWENTY_SEVEN, SM, max_steps=4)
    basis = explorer.compare(TWENTY_SEVEN, SM, max_steps=4, charges="basis")
    dropped = explorer.compare(TWENTY_SEVEN, SM, max_steps=4, charges="drop")
    assert len(exact.paths) == 41
    assert exact.show().startswith("41 paths, 35 distinct endpoint branchings\n")
    assert basis.show().startswith(
        "41 paths, 2 distinct endpoint branchings up to a change of U1 basis\n"
    )
    assert dropped.show().startswith(
        "41 paths, 2 distinct endpoint branchings with the U1 charges dropped\n"
    )
    # The two classes are the conjugates (3 and 3*) of each other.
    assert basis.classes == dropped.classes
    assert "(3,2) + (3,1) + 3 x (3*,1)" in dropped.show()
    assert "(3*,2) + 3 x (3,1) + (3*,1)" in dropped.show()
    assert not basis.all_equal
    single = explorer.compare(TWENTY_SEVEN, SM, max_steps=3, charges="basis")
    assert single.all_equal and single.classes == (0,)
    with pytest.raises(EasyError) as caught:
        explorer.compare(TWENTY_SEVEN, SM, charges="merge")
    assert caught.value.code == "charges"
    with pytest.raises(EasyError) as caught:
        ab.explore("A1").compare((1,), "U1", max_steps=1, charges="drop")
    assert caught.value.code == "charges"


def test_charge_basis_equivalence_is_exact() -> None:
    one = Fraction(1)
    first = (((one, one), 1), ((one, -one), 1))
    swapped = (((one, -one), 1), ((-one, one), 1))
    scaled = (((one, 2 * one), 1), ((one, -2 * one), 1))
    assert ab.same_up_to_charge_basis(first, scaled, 1)
    assert ab.same_up_to_charge_basis(first, swapped, 1) is False
    # Two charges: swap them and mix them.
    a = (((one, 0 * one, one), 1), ((one, one, 0 * one), 2))
    b = (((one, one, one), 1), ((one, one, 0 * one), 2))
    assert ab.same_up_to_charge_basis(a, b, 1)
    # A degenerate charge span must match a degenerate one.
    flat = (((one, 0 * one, 0 * one), 1), ((one, 0 * one, 0 * one), 2))
    assert not ab.same_up_to_charge_basis(a, flat, 1)
    assert ab.same_up_to_charge_basis(flat, flat, 1)
    assert ab.same_up_to_charge_basis(((((one,), 1),)), ((((one,), 1),)), 1)
    assert not ab.same_up_to_charge_basis(first, ((((one, one), 2),)), 1)


def test_coverage_footers_of_ordinary_examples_name_no_other_type() -> None:
    footers = (
        ab.explore("E6").coverage.show(),
        ab.explore("A5").coverage.show(),
        ab.explore("E6").real_form("e6(-26)").coverage.show(),
        ab.explore("F4").real_form("f4").coverage.show(),
    )
    text = "\n".join(footers)
    # A footer states the catalog's boundary without naming any other type.
    assert re.findall(r"(?i)\b[a-g][0-9]+\b", text) == []
    assert all("Not covered here:" in footer for footer in footers)
    shown = ab.explore("E6").show_paths("A2+A2+A2", TWENTY_SEVEN, max_steps=1)
    assert shown.endswith(footers[0])
