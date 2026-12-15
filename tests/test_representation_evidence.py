"""Replayable evidence records for branching rules, tensor products and identification.

The rules themselves are tested against Slansky's tables in
``test_branching.py``; here the subject is the record: that it reproduces the
plain result, survives JSON, replays, and fails replay with a useful message
whenever any part of it is changed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from fractions import Fraction
from typing import cast

import pytest

import anyalgebra.branching as ab
import anyalgebra.lie as al
import anyalgebra.lie_structure as ls
import anyalgebra.representation_evidence as rev
import anyalgebra.weights as aw
from anyalgebra.evidence.replay import ReplayError
from anyalgebra.evidence.run import run_calculation
from anyalgebra.lie import LieAlgebra
from anyalgebra.persistence.registry import JSONValue

T = aw.lie_type
E6_27 = (1, 0, 0, 0, 0, 0)


def _one(source: str, target: str) -> ab.Embedding:
    (found,) = [
        step for step in ab.maximal_subalgebras(T(source)) if step.target.name == target
    ]
    return found


def _json(evidence: rev.RepresentationEvidence) -> dict[str, JSONValue]:
    """Return the record as it comes back from a JSON file."""
    return cast(dict[str, JSONValue], json.loads(json.dumps(evidence.to_record())))


def _statement(record: dict[str, JSONValue], half: str) -> dict[str, JSONValue]:
    statement = cast(dict[str, JSONValue], record["statement"])
    return cast(dict[str, JSONValue], statement[half])


def _assert_replays(evidence: rev.RepresentationEvidence) -> rev.RepresentationReplay:
    result = rev.replay(_json(evidence))
    assert result.ok, result.show()
    assert result.problems == ()
    assert result.checks and all(check.passed for check in result.checks)
    assert result.report is not None and result.report.status == "exact_match"
    return result


# --- branching -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "highest", "rule"),
    [
        (ab.principal_sl2(T("A2")), (1, 0), "A2 > A1: 3 = 3"),
        (
            ab.regular(T("A2"), 0, extended=False),
            (1, 0),
            "A2 > A1+U1: 3 = 2(-1) + 1(2)",
        ),
        (_one("G2", "A2"), (1, 0), "G2 > A2: 7 = 3 + 3* + 1"),
        (_one("B3", "G2"), (0, 0, 1), "B3 > G2: 8 = 7 + 1"),
        (ab.regular(T("B2"), 1), (0, 1), "B2 > A1+A1: 4 = (2,1) + (1,2)"),
    ],
    ids=["A2>A1", "A2>A1+U1", "G2>A2", "B3>G2", "B2>A1+A1"],
)
def test_small_branching_rules_carry_a_replayable_record(
    step: ab.Embedding, highest: tuple[int, ...], rule: str
) -> None:
    certified = rev.certify_branching(step, highest)
    assert certified.value == step.branch(highest)
    evidence = certified.evidence
    assert evidence.kind == "branching" and evidence.summary == rule
    assert evidence.receipt.evidence_tier == "E1-executed"
    assert evidence.receipt.mathematical_outcome == "constructed"
    names = {check.name for check in _assert_replays(evidence).checks}
    assert {
        "dimension-sum",
        "projected-character-equals-target-characters",
        "invariant-form-restricts-to-index-times-target-form",
        "dynkin-index-sum",
    } <= names


@pytest.mark.parametrize(
    ("step", "target"),
    [(ab.folding(T("E6")), "F4"), (ab.regular(T("E6"), 3), "A2+A2+A2")],
    ids=["E6>F4", "E6>A2+A2+A2"],
)
def test_e6_27_record_round_trips_through_json_and_replays(
    step: ab.Embedding, target: str
) -> None:
    certified = rev.certify_branching(step, E6_27)
    evidence = certified.evidence
    record = _json(evidence)
    assert record["schemaType"] == "anyalgebra.representation.evidence"
    assert record["receiptId"] == evidence.receipt.receipt_id
    reloaded = rev.evidence_from_record(record)
    assert reloaded == evidence and hash(reloaded) == hash(evidence)
    assert reloaded.canonical_bytes() == evidence.canonical_bytes()
    assert reloaded.evidence_id.startswith("representation-evidence:sha256:")
    assert rev.representation_evidence_registry().from_record(record) == evidence
    data, output = evidence.input, evidence.output
    assert data["source"] == "E6" and data["target"] == target
    assert data["highestWeight"] == "1,0,0,0,0,0"
    assert data["projection"] == [
        ",".join(str(value) for value in row) for row in step.projection
    ]
    assert output["sourceDimension"] == 27 and output["sourceDynkinIndex"] == "6"
    assert output["embeddingIndex"] == [str(index) for index in step.index()]
    components = cast(list[list[int]], output["components"])
    assert len(components) == (2 if target == "F4" else 3)
    assert all(multiplicity == 1 for _, multiplicity in components)
    _assert_replays(evidence)
    assert "receipt:sha256:" in evidence.show()
    assert repr(evidence).startswith("RepresentationEvidence('branching'")


def test_a_path_and_a_composite_are_certified_through_their_embedding() -> None:
    path = ab.explore("E6").path("F4", max_steps=1)
    assert rev.certify_branching(path, E6_27).value == path.branch(E6_27)
    chain = ab.regular(T("E6"), 0, extended=False).then(
        ab.on_factor(T("D5+U1"), 0, ab.regular(T("D5"), 0, extended=False))
    )
    _assert_replays(rev.certify_branching(chain, E6_27).evidence)
    so5 = al.so(5)
    inside = [
        tuple(int(i == k) for i in range(so5.dimension))
        for k, label in enumerate(so5.labels)
        if "5" not in label
    ]
    _assert_replays(
        rev.certify_branching(ab.from_subalgebra(so5, inside), (0, 1)).evidence
    )


def test_the_form_index_agrees_with_the_branching_index_on_the_catalog() -> None:
    for name in ("A2", "B3", "G2", "F4", "E6"):
        for step in ab.maximal_subalgebras(T(name)):
            indices, problems = rev._embedding_indices(step)
            assert problems == [], step
            if step.target.factors:
                assert indices == step.index(), step


def test_a_projection_that_is_not_an_embedding_gets_no_record() -> None:
    bogus = ab.Embedding(T("A2"), T("A1"), [[1, 2]])
    with pytest.raises(rev.RepresentationEvidenceError, match="dimension-sum"):
        rev.certify_branching(bogus, (1, 0))
    indices, problems = rev._embedding_indices(bogus)
    assert indices == (Fraction(3),) and problems == []
    crossed = ab.Embedding(T("A2"), T("A1+A1"), [[1, 0], [0, 1]])
    assert rev._embedding_indices(crossed)[1] == [
        "entry (0, 1) of P G P^T is -1, not 0",
        "entry (1, 0) of P G P^T is -1, not 0",
    ]
    half = ab.Embedding(T("A2"), T("A1"), [[Fraction(1, 2), Fraction(1, 2)]])
    assert rev._embedding_indices(half)[1] == [
        (
            "the index 1/4 of A1 is not an integer, as the embedding index in a simple "
            "algebra must be"
        )
    ]
    zero = ab.Embedding(T("A2"), T("A1"), [[0, 0]])
    assert rev._embedding_indices(zero)[1] == ["the index 0 of A1 is not positive"]
    with pytest.raises(rev.RepresentationEvidenceError, match="Embedding"):
        rev.certify_branching(cast(ab.Embedding, "E6 > F4"), E6_27)


def test_a_torus_and_a_pure_charge_target_have_no_index_checks() -> None:
    torus = ab.Embedding(T("A2"), aw.LieType([], 2), [[1, 0], [0, 1]])
    evidence = rev.certify_branching(torus, (1, 0)).evidence
    assert evidence.output["embeddingIndex"] == []
    assert evidence.output["sourceDynkinIndex"] is None
    _assert_replays(evidence)
    with pytest.raises(rev.RepresentationEvidenceError, match="256 entries"):
        rev.certify_branching(torus, (9, 9))


# --- tampering -----------------------------------------------------------------


@pytest.fixture(scope="module")
def e6_record() -> rev.RepresentationEvidence:
    return rev.certify_branching(ab.folding(T("E6")), E6_27).evidence


def test_an_edited_output_fails_replay_and_says_what_to_do(
    e6_record: rev.RepresentationEvidence,
) -> None:
    record = _json(e6_record)
    components = cast(list[list[JSONValue]], _statement(record, "output")["components"])
    components[0][1] = 2
    result = rev.replay(record)
    assert not result.ok
    assert result.problems[0] == (
        "statement.output does not match the hash sealed in the receipt; the "
        "output was edited after the record was made; make a new record with "
        "certify_branching() instead of editing one"
    )
    assert result.problems[1] == (
        "the recomputed output differs from the stored output in components: "
        "stored 2 x 26 + 1, recomputed 26 + 1"
    )
    assert "FAILED" in result.show() and "problem: statement.output" in result.show()


def test_an_edited_input_is_stale_against_its_receipt(
    e6_record: rev.RepresentationEvidence,
) -> None:
    record = _json(e6_record)
    _statement(record, "input")["highestWeight"] = "0,0,0,0,0,1"
    result = rev.replay(record)
    assert not result.ok and result.report is not None
    assert result.report.status == "stale"
    assert "contract.inputs" in result.report.stale_edges
    assert result.problems[0].startswith("statement.input does not match the hash")
    assert any("different contract" in problem for problem in result.problems)


def test_an_edited_receipt_is_refused(e6_record: rev.RepresentationEvidence) -> None:
    record = _json(e6_record)
    receipt = cast(dict[str, JSONValue], record["receipt"])
    receipt["summary"] = "E6 > F4: 27 = 25 + 1 + 1"
    with pytest.raises(
        rev.RepresentationEvidenceError, match="edited after it was sealed"
    ):
        rev.evidence_from_record(record)
    result = rev.replay(record)
    assert not result.ok and result.kind is None and result.report is None
    assert "edited after it was sealed" in result.problems[0]
    receipt["contractId"] = "contract:sha256:" + "0" * 64
    assert "not a valid ResultReceipt" in rev.replay(record).problems[0]


def test_a_resealed_forgery_is_caught_by_recomputation(
    e6_record: rev.RepresentationEvidence,
) -> None:
    data = e6_record.input
    forged_output = e6_record.output
    forged_output["components"] = [["0,0,0,1", 1], ["0,0,0,0", 2]]
    honest = rev._KINDS["branching"].compute(data, None)
    forged = rev._Computed(
        forged_output, honest.checks, honest.summary, honest.question
    )
    input_hash = rev._part_hash("branching", rev._INPUT_ROLE, data)
    receipt = rev._seal(
        rev._contract("branching", input_hash, forged),
        forged,
        rev._part_hash("branching", rev._OUTPUT_ROLE, forged_output),
        "certify",
    )
    evidence = rev.RepresentationEvidence(
        "branching",
        rev._canonical_text(data),
        rev._canonical_text(forged_output),
        receipt,
    )
    result = rev.replay(evidence)
    assert not result.ok and result.report is not None
    assert result.report.status == "mismatch"
    assert result.problems == (
        "the recomputed output differs from the stored output in components: "
        "stored 26 + 2 x 1, recomputed 26 + 1",
        "the recomputed result differs from the sealed receipt in primary_result_hash",
    )


def test_a_failed_receipt_has_nothing_to_compare(
    e6_record: rev.RepresentationEvidence,
) -> None:
    data = e6_record.input
    computed = rev._KINDS["branching"].compute(data, None)
    contract = rev._contract(
        "branching", rev._part_hash("branching", rev._INPUT_ROLE, data), computed
    )

    def broken(_: object) -> object:
        raise ArithmeticError

    receipt = run_calculation(contract, broken)
    assert receipt.execution_status == "failed"
    evidence = rev.RepresentationEvidence(
        "branching", e6_record.input_text, e6_record.output_text, receipt
    )
    result = rev.replay(evidence)
    assert not result.ok
    assert "did not complete" in result.problems[-2]
    assert "summary" in result.problems[-1]


def test_a_receipt_comparison_error_is_reported(
    e6_record: rev.RepresentationEvidence, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise ReplayError("resolver", "refused for the test")

    monkeypatch.setattr(rev, "verify_replay", refuse)
    result = rev.replay(e6_record)
    assert result.problems == (
        "the receipts could not be compared: invalid replay resolver: refused for "
        "the test",
    )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda r: r.pop("receiptId"),
            "the record has the wrong fields; missing receiptId",
        ),
        (lambda r: r.update(extra=1), "unexpected extra"),
        (
            lambda r: r.update(schemaType="other"),
            "not a representation evidence record",
        ),
        (lambda r: r.update(schemaVersion=2), "upgrade anyalgebra"),
        (lambda r: r.update(kind="proof"), "kind must be one of"),
        (lambda r: r.update(statement=[]), "statement must be a JSON object"),
        (
            lambda r: _statement(r, "input").update(highestWeight=1.5),
            "nonexact_float",
        ),
        (
            lambda r: _statement(r, "input").update(highestWeight="2/2,0,0,0,0,0"),
            "write it in lowest terms as 1",
        ),
        (
            lambda r: _statement(r, "input").update(highestWeight="x,0,0,0,0,0"),
            "not an exact rational",
        ),
        (
            lambda r: _statement(r, "input").update(highestWeight="1,0"),
            "has 2 entries where 6 are needed",
        ),
        (
            lambda r: _statement(r, "input").update(projection="1,0"),
            "input.projection must be a list",
        ),
        (
            lambda r: _statement(r, "input").update(highestWeight=[1]),
            "input.highestWeight must be text",
        ),
        (lambda r: _statement(r, "input").update(source=""), "input.source must be"),
        (
            lambda r: _statement(r, "output").update(components=["x"]),
            'stored ["x"], recomputed 26 + 1',
        ),
        (
            lambda r: _statement(r, "output").update(components="x"),
            'stored "x", recomputed 26 + 1',
        ),
        (
            lambda r: _statement(r, "output").update(components=[["0,0,0,1", 0]]),
            "stored [[",
        ),
    ],
)
def test_malformed_records_are_explained(
    e6_record: rev.RepresentationEvidence,
    edit: Callable[[dict[str, JSONValue]], object],
    message: str,
) -> None:
    record = _json(e6_record)
    edit(record)
    result = rev.replay(record)
    assert not result.ok
    assert any(message in problem for problem in result.problems), result.problems


def test_only_records_are_read() -> None:
    with pytest.raises(rev.RepresentationEvidenceError, match="must be a JSON object"):
        rev.evidence_from_record("not a record")
    assert rev.replay(None).problems == ("the record must be a JSON object",)


# --- tensor products -------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "first", "second", "rule"),
    [
        ("A2", (1, 0), (1, 0), "A2: 3 x 3 = 6 + 3*"),
        (T("G2"), (1, 0), (1, 0), "G2: 7 x 7 = 27 + 14 + 7 + 1"),
        ("E6", E6_27, E6_27, "E6: 27 x 27 = 351 + 351' + 27*"),
        ("A1+A1", (1, 0), (1, 1), "A1+A1: (2,1) x (2,2) = (3,2) + (1,2)"),
    ],
)
def test_tensor_products_carry_a_replayable_record(
    kind: aw.LieType | str, first: tuple[int, ...], second: tuple[int, ...], rule: str
) -> None:
    certified = rev.certify_tensor(kind, first, second)
    checked = T(kind) if isinstance(kind, str) else kind
    assert certified.value == checked.tensor(first, second)
    assert certified.evidence.summary == rule
    names = {check.name for check in _assert_replays(certified.evidence).checks}
    assert ("dynkin-index-sum" in names) == checked.is_simple
    assert certified.evidence.output["dynkinIndex"] == (
        str(
            checked.dimension(second) * checked.index(first)
            + checked.dimension(first) * checked.index(second)
        )
        if checked.is_simple
        else None
    )


# --- identification --------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [lambda: al.sl(3), lambda: al.su(2, 1), lambda: al.so(5), lambda: al.so(3, 1)],
    ids=["sl(3,R)", "su(2,1)", "so(5)", "sl(2,C)"],
)
def test_identification_carries_a_replayable_record(
    build: Callable[[], LieAlgebra],
) -> None:
    algebra = build()
    certified = rev.certify_identification(algebra)
    assert certified.value == ls.identify(algebra)
    found = ls.root_decomposition(algebra)
    output = certified.evidence.output
    assert output["identification"] == certified.value
    assert output["cartanMatrix"] == [
        ",".join(str(value) for value in row) for row in found.cartan_matrix()
    ]
    assert output["rootCount"] == len(found.roots)
    assert output["killingSignature"] == list(algebra.killing_signature())
    assert len(cast(list[str], output["torus"])) == found.rank
    rebuilt = rev._unpack(certified.evidence.input)
    assert all(
        rebuilt.basis_bracket(i, j) == algebra.basis_bracket(i, j)
        for i in range(algebra.dimension)
        for j in range(algebra.dimension)
    )
    names = {check.name for check in _assert_replays(certified.evidence).checks}
    assert {"jacobi-identity", "chevalley-relations"} <= names


@pytest.fixture(scope="module")
def sl3_record() -> rev.RepresentationEvidence:
    return rev.certify_identification(al.sl(3)).evidence


def test_a_rescaled_cartan_basis_is_recomputed_and_reported(
    sl3_record: rev.RepresentationEvidence,
) -> None:
    record = _json(sl3_record)
    output = _statement(record, "output")
    torus = cast(list[str], output["torus"])
    output["torus"] = [
        ",".join(str(2 * Fraction(value)) for value in vector.split(","))
        for vector in torus
    ]
    result = rev.replay(record)
    assert not result.ok
    assert all(check.passed for check in result.checks)
    assert result.problems[0].startswith("statement.output does not match")
    assert result.problems[1].startswith(
        "the recomputed output differs from the stored output in simpleRoots"
    )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda r: _statement(r, "output").update(
                torus=["1,0,0,0,0,0,0,0", "0,0,1,0,0,0,0,0"]
            ),
            "does not commute: [h0, h1] are nonzero",
        ),
        (
            lambda r: _statement(r, "output").update(torus=["1,0,0,0,0,0,0,0"]),
            "cannot be recomputed",
        ),
        (lambda r: _statement(r, "input").update(dimension=0), "positive integer"),
        (
            lambda r: _statement(r, "input").update(structureConstants="0,1,2,1"),
            "list of text chunks",
        ),
        (
            lambda r: _statement(r, "input").update(structureConstants=["0,1,2"]),
            "each entry is i,j,k,c",
        ),
        (
            lambda r: _statement(r, "input").update(structureConstants=["1,0,2,1"]),
            "increasing order",
        ),
        (
            lambda r: _statement(r, "input").update(structureConstants=["0,1,2,1"]),
            "is not semisimple",
        ),
    ],
)
def test_damaged_identification_records_are_explained(
    sl3_record: rev.RepresentationEvidence,
    edit: Callable[[dict[str, JSONValue]], object],
    message: str,
) -> None:
    record = _json(sl3_record)
    edit(record)
    result = rev.replay(record)
    assert not result.ok
    assert any(message in problem for problem in result.problems), result.problems


def test_a_broken_jacobi_identity_is_a_failed_check(
    sl3_record: rev.RepresentationEvidence,
) -> None:
    record = _json(sl3_record)
    data = _statement(record, "input")
    entries = cast(list[str], data["structureConstants"])[0].split(" ")
    i, j, k, value = entries[0].split(",")
    entries[0] = f"{i},{j},{k},{2 * Fraction(value)}"
    data["structureConstants"] = [" ".join(entries)]
    result = rev.replay(record)
    assert not result.ok
    assert any(
        problem.startswith("check jacobi-identity failed")
        for problem in result.problems
    )


def test_a_non_semisimple_algebra_gets_no_record() -> None:
    with pytest.raises(rev.RepresentationEvidenceError, match="not semisimple"):
        rev.certify_identification(al.gl(2))


def test_large_structure_constants_are_split_into_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rev, "_CHUNK", 40)
    certified = rev.certify_identification(al.sl(3))
    assert len(cast(list[str], certified.evidence.input["structureConstants"])) > 1
    _assert_replays(certified.evidence)


def test_statement_parts_have_their_own_codec() -> None:
    part = rev._Part("tensor", rev._INPUT_ROLE, {"type": "A1"})
    record = rev._PART_REGISTRY.to_record(part)
    assert rev._PART_REGISTRY.from_record(record) == part
    record["value"] = []
    with pytest.raises(Exception, match="parser_failed"):
        rev._PART_REGISTRY.from_record(record)
