"""Real forms: involutions, diagrams, explicit algebras, reality, embeddings."""

from __future__ import annotations

import re
from itertools import combinations

import pytest

import anyalgebra.branching as ab
import anyalgebra.lie_structure as ls
import anyalgebra.real_forms as rf
from anyalgebra.easy import EasyError
from anyalgebra.lie import LieAlgebra
from anyalgebra.weights import lie_type

TYPES = (
    *(f"A{n}" for n in (1, 2, 3, 4, 5, 8, 13)),
    *(f"B{n}" for n in (2, 3, 4)),
    *(f"C{n}" for n in (2, 3, 4)),
    *(f"D{n}" for n in (4, 5, 6, 9)),
    "G2",
    "F4",
    "E6",
    "E7",
    "E8",
)


@pytest.mark.parametrize("name", TYPES)
def test_every_real_form_is_found_and_its_diagrams_agree(name: str) -> None:
    kind = lie_type(name)
    family, rank = kind.factors[0]
    forms = rf.all_real_forms(name)
    known = {n for names in ls._real_forms(family, rank).values() for n in names}
    assert {form.name for form in forms} == known
    assert forms[0].is_compact
    assert sum(form.is_split for form in forms) == 1
    for form in forms:
        black, _ = form.satake
        # The black nodes are the compact part m of the centralizer m + a.
        roots = sum(
            all(k in black for k, c in enumerate(root) if c)
            for root, _ in kind.positive_roots
        )
        inside = 2 * roots + rank - form.real_rank
        assert form.character == form.real_rank - inside
        # The restricted roots fill the rest of the algebra.
        assert 2 * sum(form.restricted_roots.values()) == (
            form.dimension - inside - form.real_rank
        )
        compact = form.maximal_compact
        size = 0 if compact == "0" else lie_type(compact).algebra_dimension
        assert size == form.compact_dimension


def test_names_with_a_shared_character_are_separated() -> None:
    # su(9,5) and su*(14), so(12,6) and so*(18) have equal characters.
    a, b = rf.real_form("su(9,5)"), rf.real_form("su*(14)")
    assert a.character == b.character
    assert (a.involution.is_inner, b.involution.is_inner) == (True, False)
    c, d = rf.real_form("so(12,6)"), rf.real_form("so*(18)")
    assert c.character == d.character
    assert (c.real_rank, d.real_rank) == (6, 4)
    assert (c.maximal_compact, d.maximal_compact) == ("D6+A3", "A8+U1")


def test_restricted_roots() -> None:
    expected = {
        "su(7,2)": "BC2",
        "su(3,3)": "C3",
        "su*(6)": "A2",
        "so(9,1)": "A1",
        "so(5,3)": "B3",
        "sp(2,1)": "BC1",
        "e6(-26)": "A2",
        "e6(-14)": "BC2",
        "e6(2)": "F4",
        "e7(-25)": "C3",
        "e7(-5)": "F4",
        "e8(-24)": "F4",
        "f4(-20)": "BC1",
        "g2(2)": "G2",
        "g2": "0",
    }
    for name, kind in expected.items():
        assert rf.real_form(name).restricted_type == kind, name
    # The multiplicities of e6(-26) and e8(-24) are 8.
    assert set(rf.real_form("e6(-26)").restricted_roots.values()) == {8}
    assert set(rf.real_form("e8(-24)").restricted_roots.values()) == {1, 8}


def test_a_real_form_describes_itself() -> None:
    assert rf.real_form("su(7,2)").show() == (
        "su(7,2): real form of A8, dimension 80, character -24\n"
        "maximal compact A6+A1+U1, dimension 52\n"
        "real rank 2, restricted roots BC2\n"
        "Vogan: node 2 painted\n"
        "Satake: black nodes 3 4 5 6, arrows 1<->8 2<->7"
    )
    assert rf.real_form("e6(-26)").diagram() == (
        "Vogan: none painted, symmetry 1<->6 3<->5\nSatake: black nodes 2 3 4 5"
    )
    assert repr(rf.real_form("g2(2)")) == "RealForm(g2(2))"


def test_names_are_read_in_the_usual_spellings() -> None:
    same = {
        "SU(2, 7)": "su(7,2)",
        "su(3,0)": "su(3)",
        "E8(-248)": "e8",
        "so(1,5)": "su*(4)",
        "so(2,4)": "su(2,2)",
        "so(2,1)": "sl(2,R)",
        "SL(5, R)": "sl(5,R)",
    }
    for given, name in same.items():
        assert rf.real_form(given).name == name
    for bad in ("e8(-25)", "so(3,1)", "sl(2,C)", "sl(3)", "su", "", "x(2)", "e5"):
        with pytest.raises(EasyError, match="recognized real form"):
            rf.real_form(bad)
    with pytest.raises(EasyError, match="one simple type"):
        rf.all_real_forms("A1+A1")


def check_cartan_decomposition(g: LieAlgebra, parts: tuple[str, ...]) -> None:
    """Check [k,k] and [p,p] in k, [k,p] in p, and the signs of the Killing form."""
    for i, j in combinations(range(g.dimension), 2):
        part = "k" if parts[i] == parts[j] else "p"
        for k, value in enumerate(g.basis_bracket(i, j)):
            assert not value or parts[k] == part
    count = parts.count("p")
    assert g.killing_signature() == (count, g.dimension - count, 0)


@pytest.mark.parametrize(
    "name",
    [
        "su(3)",
        "su(2,1)",
        "sl(3,R)",
        "su*(4)",
        "su(3,1)",
        "sl(5,R)",
        "so(4,1)",
        "so(3,2)",
        "so(4,3)",
        "sp(2,1)",
        "sp(6,R)",
        "so(5,3)",
        "so*(10)",
        "so(7,3)",
        "g2",
        "g2(2)",
        "f4(-20)",
        "f4(4)",
    ],
)
def test_the_explicit_algebra_is_the_real_form(name: str) -> None:
    form = rf.real_form(name)
    g = form.algebra()
    assert g.jacobi_holds()
    assert ls.identify(g).endswith(f"real form {name}")
    assert form.parts().count("k") == form.compact_dimension
    check_cartan_decomposition(g, form.parts())


@pytest.mark.slow
@pytest.mark.parametrize("name", ["su(7,2)", "e6(-26)", "e6(-14)", "e7(-25)"])
def test_larger_explicit_algebras(name: str) -> None:
    form = rf.real_form(name)
    g = form.algebra()
    assert ls.identify(g).endswith(f"real form {name}")
    check_cartan_decomposition(g, form.parts())


@pytest.mark.slow
def test_e8_with_character_minus_24() -> None:
    form = rf.real_form("e8(-24)")
    g = form.algebra()
    assert g.killing_signature() == (112, 136, 0)
    assert ls.identify(g) == "E8, real form e8(-24)"


# --- reality -----------------------------------------------------------------


def unit(rank: int, node: int) -> tuple[int, ...]:
    """Return a fundamental weight; nodes count from 1."""
    return tuple(int(k == node - 1) for k in range(rank))


def test_spinors_depend_on_the_signature_modulo_eight() -> None:
    kinds = {0: "real", 1: "real", 7: "real", 2: "complex", 6: "complex"}
    for total in (5, 7, 8, 9, 10, 11, 12, 13):
        for q in range(total // 2 + 1):
            form = rf.real_form(f"so({total - q},{q})")
            expected = kinds.get((total - 2 * q) % 8, "quaternionic")
            assert form.reality(unit(form.rank, form.rank)) == expected, form.name
            assert form.reality(unit(form.rank, 1)) == "real"


def test_reality_of_known_modules() -> None:
    cases = {
        ("sl(6,R)", 1): "real",
        ("su*(6)", 1): "quaternionic",
        ("su*(6)", 2): "real",
        ("su(3,3)", 1): "complex",
        # The middle exterior power of su(p,q).
        ("su(4)", 2): "real",
        ("su(3,1)", 2): "quaternionic",
        ("su(2,2)", 2): "real",
        ("su(6)", 3): "quaternionic",
        ("su(5,1)", 3): "real",
        ("su(4,2)", 3): "quaternionic",
        ("su(3,3)", 3): "real",
        ("sp(6,R)", 1): "real",
        ("sp(2,1)", 1): "quaternionic",
        ("so*(10)", 1): "quaternionic",
        ("e6(-26)", 1): "real",
        ("e6(6)", 1): "real",
        ("e6(2)", 1): "complex",
        ("e6(-14)", 1): "complex",
        ("e7", 7): "quaternionic",
        ("e7(7)", 7): "real",
        ("e7(-5)", 7): "quaternionic",
        ("e7(-25)", 7): "real",
    }
    for (name, node), kind in cases.items():
        form = rf.real_form(name)
        assert form.reality(unit(form.rank, node)) == kind, (name, node)
    assert rf.real_form("e7(-25)").label(unit(7, 7)) == "56 (real)"


@pytest.mark.parametrize("name", ["A3", "A5", "B3", "C3", "D4", "D5", "D6", "E6", "E7"])
def test_the_compact_form_and_the_adjoint(name: str) -> None:
    kind = lie_type(name)
    words = {"real": "real", "complex": "complex", "pseudoreal": "quaternionic"}
    compact, *others = rf.all_real_forms(name)
    for node in range(1, kind.rank + 1):
        weight = unit(kind.rank, node)
        assert compact.reality(weight) == words[kind.reality(weight)]
    for form in others:
        assert form.reality(kind.highest_root()) == "real"
    split = next(form for form in others if form.is_split)
    assert {split.reality(unit(kind.rank, k + 1)) for k in range(kind.rank)} == {"real"}


# --- embeddings --------------------------------------------------------------


def normal(text: str) -> tuple[str, ...]:
    """Return the summands sorted, with the larger number first."""
    parts = []
    for part in text.split(" + "):
        match = re.fullmatch(r"(su|so|sp)\((\d+),(\d+)\)", part)
        if match:
            p, q = sorted((int(match[2]), int(match[3])), reverse=True)
            part = f"{match[1]}({p},{q})"
        parts.append(part)
    return tuple(sorted(parts))


@pytest.mark.parametrize("source_form", ["e8(8)", "e8(-24)"])
def test_the_method_reproduces_the_published_e8_tables(source_form: str) -> None:
    # The tables of de Graaf and Marrani are stored independently.
    explorer = ab.explore("E8").real_form(source_form)
    rows = explorer.maximal(include_incompatible=True)
    assert len(rows) == 11
    for row in rows:
        computed = rf.embedding_forms(row.embedding)
        assert computed is not None
        assert {normal(text) for text in computed.get(source_form, ())} == {
            normal(text) for text in row.target_forms
        }


# Symmetric subalgebras from Berger's classification.
SYMMETRIC = {
    "E6.F4.folding": {
        "e6(6)": {"f4(4)"},
        "e6(2)": {"f4(4)"},
        "e6(-14)": {"f4(-20)"},
        "e6(-26)": {"f4", "f4(-20)"},
    },
    "E6.C4": {
        "e6(6)": {"sp(4)", "sp(2,2)", "sp(8,R)"},
        "e6(2)": {"sp(3,1)", "sp(8,R)"},
        "e6(-14)": {"sp(2,2)"},
        "e6(-26)": {"sp(3,1)"},
    },
    "E6.levi.node0.D5+U1": {
        "e6(6)": {"so(5,5) + so(1,1)"},
        "e6(2)": {"so(6,4) + u(1)", "so*(10) + u(1)"},
        "e6(-14)": {"so(10) + u(1)", "so(8,2) + u(1)", "so*(10) + u(1)"},
        "e6(-26)": {"so(9,1) + so(1,1)"},
    },
    "E7.extended.node1.A7": {
        "e7(7)": {"su(8)", "su(4,4)", "sl(8,R)", "su*(8)"},
        "e7(-5)": {"su(4,4)", "su(6,2)"},
        "e7(-25)": {"su(6,2)", "su*(8)"},
    },
    "E7.levi.node6.E6+U1": {
        "e7(7)": {"e6(2) + u(1)", "e6(6) + so(1,1)"},
        "e7(-5)": {"e6(2) + u(1)", "e6(-14) + u(1)"},
        "e7(-25)": {"e6 + u(1)", "e6(-14) + u(1)", "e6(-26) + so(1,1)"},
    },
    "F4.extended.node3.B4": {
        "f4(4)": {"so(5,4)"},
        "f4(-20)": {"so(9)", "so(8,1)"},
    },
}


@pytest.mark.parametrize("identifier", SYMMETRIC)
def test_symmetric_subalgebras(identifier: str) -> None:
    embedding = next(
        e for e in ab.explore(identifier[:2]).maximal() if e.identifier == identifier
    )
    computed = rf.embedding_forms(embedding)
    assert computed is not None
    found = {name: set(rows) for name, rows in computed.items()}
    compact = identifier[:2].lower()
    assert len(found.pop(compact)) == 1
    assert found == SYMMETRIC[identifier]


def test_g2_in_e6_needs_an_irrational_number() -> None:
    # G2 in E6 is defined over Q(sqrt(-7)), so the split form has none.
    embedding = next(e for e in ab.explore("E6").maximal() if e.identifier == "E6.G2")
    assert rf.embedding_forms(embedding) == {"e6": ("g2",), "e6(2)": ("g2(2)",)}


@pytest.mark.parametrize("name", ["A1", "A3", "A5", "B3", "C3", "C4", "D4", "D5", "D6"])
def test_embeddings_respect_rank_and_compact_dimension(name: str) -> None:
    for embedding in ab.explore(name).maximal():
        computed = rf.embedding_forms(embedding)
        assert computed is not None
        for ambient, rows in computed.items():
            g = rf.real_form(ambient)
            assert not g.is_compact or len(rows) == 1
            for row in rows:
                split, compact = 0, 0
                for part in row.split(" + "):
                    if part in ("so(1,1)", "u(1)"):
                        split += part == "so(1,1)"
                        compact += part == "u(1)"
                    elif not part.endswith(",C)"):
                        h = rf.real_form(part)
                        split += h.real_rank
                        compact += h.compact_dimension
                assert split <= g.real_rank
                assert compact <= g.compact_dimension


def test_classical_embeddings() -> None:
    def forms(source: str, identifier: str) -> dict[str, tuple[str, ...]]:
        embedding = next(
            e for e in ab.explore(source).maximal() if e.identifier == identifier
        )
        found = rf.embedding_forms(embedding)
        assert found is not None
        return found

    # Six dimensions: every so(p,q) and so*(6) inside the forms of sl(6).
    exterior = forms("A5", "A5.exterior-square.A3.0-1-0")
    assert exterior["sl(6,R)"] == ("sl(4,R)", "su(2,2)", "su(4)", "su*(4)")
    assert exterior["su*(6)"] == ("su(3,1)",)
    levi = forms("A3", "A3.levi.node1.A1+A1+U1")
    assert levi["su*(4)"] == ("sl(2,C) + u(1)", "su(2) + su(2) + so(1,1)")
    # so*(10) has no so(9) at all, and unitary subalgebras only.
    assert "so*(10)" not in forms("D5", "D5.form.B4")
    assert forms("D5", "D5.levi.node3.A4+U1")["so*(10)"] == (
        "su(3,2) + u(1)",
        "su(4,1) + u(1)",
        "su(5) + u(1)",
    )
    # Triality identifies so*(8) with so(6,2).
    vector = forms("D4", "D4.form.B3")
    assert vector["so*(8)"] == vector["so(6,2)"] == ("so(5,2)", "so(6,1)")


def test_repeated_summands_and_sums_are_refused() -> None:
    double = ab.via_representation(lie_type("A1"), [(1,), (1,)], into="sl")
    assert rf.embedding_forms(double) is None
    explorer = ab.explore("A1+A1")
    with pytest.raises(EasyError, match="simple source"):
        rf.embedding_forms(explorer.maximal()[0])
