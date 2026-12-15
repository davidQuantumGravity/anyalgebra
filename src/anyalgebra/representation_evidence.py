"""Replayable evidence for branching rules, tensor products and identifications.

:func:`certify_branching`, :func:`certify_tensor` and
:func:`certify_identification` return the same answers as
:meth:`Embedding.branch <anyalgebra.branching.Embedding.branch>`,
:meth:`LieType.tensor <anyalgebra.weights.LieType.tensor>` and
:func:`anyalgebra.lie_structure.identify`, together with a
:class:`RepresentationEvidence` record.  The record holds the statement itself
(every input needed to recompute it and every output it claims), direct exact
checks, and an E1 :class:`~anyalgebra.evidence.run.ResultReceipt` that seals
both by content hash::

    import json
    import anyalgebra.branching as ab
    import anyalgebra.representation_evidence as rev
    import anyalgebra.weights as aw

    E6 = aw.lie_type("E6")
    certified = rev.certify_branching(ab.folding(E6), (1, 0, 0, 0, 0, 0))
    text = json.dumps(certified.evidence.to_record())
    print(rev.replay(json.loads(text)).show())

:func:`replay` needs nothing but the record.  It recomputes the output from the
stored input, reruns every check, and compares a fresh receipt with the stored
one through :func:`anyalgebra.evidence.replay.verify_replay`.  The design note
``docs/specifications/representation-evidence.md`` says what this establishes
and what it does not.
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Generic, TypeVar, cast

import anyalgebra.lie_structure as ls
from anyalgebra._version import __version__
from anyalgebra.branching import BranchingPath, Embedding
from anyalgebra.core.parents import SemanticHash
from anyalgebra.easy import EasyError
from anyalgebra.evidence.contracts import CalculationContract
from anyalgebra.evidence.replay import (
    ReplayError,
    ReplayReport,
    ReplayResolver,
    verify_replay,
)
from anyalgebra.evidence.run import (
    CalculationResult,
    ExecutionEnvironment,
    ReceiptError,
    ResultReceipt,
    result_receipt_record,
    result_receipt_registry,
    run_calculation,
)
from anyalgebra.lie import LieAlgebra, Vector
from anyalgebra.persistence.canonical import canonical_json
from anyalgebra.persistence.registry import JSONValue, SchemaError, SerializerRegistry
from anyalgebra.weights import Character, LieType, Number, Weight, lie_type

__all__ = (
    "Certified",
    "Check",
    "RepresentationEvidence",
    "RepresentationEvidenceError",
    "RepresentationReplay",
    "certify_branching",
    "certify_identification",
    "certify_tensor",
    "evidence_from_record",
    "replay",
    "representation_evidence_registry",
)

_TAG, _VERSION = "anyalgebra.representation.evidence", 1
_PART_TAG = "anyalgebra.representation.statement_part"
_INPUT_ROLE, _OUTPUT_ROLE = "statement.input", "statement.output"
_RATIONAL = re.compile(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?")
_INDEX = re.compile(r"0|[1-9][0-9]*")
_CHUNK = 16_384
_MAX_SUMMARY = 2_000
_MAX_NAME = 256
_LIMITS = (
    "a record holds text, integers, lists and objects only, with at most 256 "
    "entries in a list, 4,096 values, and 1 MiB in all"
)

T = TypeVar("T")
Json = dict[str, JSONValue]


class RepresentationEvidenceError(EasyError):
    """An evidence record could not be made or read; the message says why."""

    def __init__(self, message: str) -> None:
        super().__init__("evidence", message)


# --- exact text encodings ------------------------------------------------------


def _vector_text(values: Sequence[Number]) -> str:
    """Write exact rationals as ``1,0,-1/2``; one spelling per vector."""
    return ",".join(str(Fraction(value)) for value in values)


def _rational(text: str, field: str) -> Fraction:
    if not _RATIONAL.fullmatch(text):
        raise RepresentationEvidenceError(
            f"{field} has {text!r}, which is not an exact rational such as 3 or -1/2"
        )
    value = Fraction(text)
    if str(value) != text:
        raise RepresentationEvidenceError(
            f"{field} has {text!r}; write it in lowest terms as {value}"
        )
    return value


def _vector(value: object, field: str, length: int | None = None) -> Weight:
    if type(value) is not str:
        raise RepresentationEvidenceError(f"{field} must be text such as '1,0,-1/2'")
    found = tuple(_rational(part, field) for part in value.split(","))
    if length is not None and len(found) != length:
        raise RepresentationEvidenceError(
            f"{field} has {len(found)} entries where {length} are needed"
        )
    return found


def _vectors(value: object, field: str, length: int | None = None) -> list[Weight]:
    if type(value) is not list:
        raise RepresentationEvidenceError(f"{field} must be a list")
    return [_vector(item, f"{field}[{k}]", length) for k, item in enumerate(value)]


def _text(value: object, field: str) -> str:
    if type(value) is not str or not value or len(value) > _MAX_NAME:
        raise RepresentationEvidenceError(
            f"{field} must be nonempty text of at most {_MAX_NAME} characters"
        )
    return value


def _type(value: object, field: str) -> LieType:
    return lie_type(_text(value, field))


def _components(content: Mapping[Weight, int], kind: LieType) -> list[JSONValue]:
    """List ``[highest weight, multiplicity]`` pairs, largest first as in ``show``."""
    order = sorted(
        content, key=lambda w: (-kind.dimension(w), tuple(-value for value in w))
    )
    return [[_vector_text(weight), content[weight]] for weight in order]


def _parse_components(value: object, kind: LieType, field: str) -> Character:
    if type(value) is not list:
        raise RepresentationEvidenceError(f"{field} must be a list")
    found: Character = {}
    for k, item in enumerate(value):
        if type(item) is not list or len(item) != 2 or type(item[1]) is not int:
            raise RepresentationEvidenceError(
                f"{field}[{k}] must be a [highest weight, multiplicity] pair"
            )
        weight = _vector(item[0], f"{field}[{k}]", kind.rank)
        if item[1] <= 0 or weight in found:
            raise RepresentationEvidenceError(
                f"{field}[{k}] repeats a weight or has a multiplicity below one"
            )
        found[weight] = item[1]
    return found


def _canonical_text(value: Json) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


# --- statement hashing (ADR-0007 canonical JSON) -------------------------------


@dataclass(frozen=True, slots=True)
class _Part:
    """One half of a statement, tagged with its kind and role for hashing."""

    kind: str
    role: str
    value: Json


def _encode_part(part: _Part) -> Json:
    return {"kind": part.kind, "role": part.role, "value": part.value}


def _decode_part(record: Mapping[str, object]) -> _Part:
    value = _plain(record["value"])
    if type(value) is not dict:
        raise RepresentationEvidenceError("a statement part must be an object")
    return _Part(str(record["kind"]), str(record["role"]), cast(Json, value))


_PART_REGISTRY = SerializerRegistry().with_codec(
    _PART_TAG, 1, _Part, _encode_part, _decode_part
)


def _part_hash(kind: str, role: str, value: Json) -> SemanticHash:
    try:
        encoded = canonical_json(_Part(kind, role, value), registry=_PART_REGISTRY)
    except SchemaError as error:
        raise RepresentationEvidenceError(
            f"statement.{role.split('.')[-1]} cannot be written as one canonical "
            f"ADR-0007 record ({error.code}): {_LIMITS}"
        ) from error
    return SemanticHash("sha256", hashlib.sha256(encoded).hexdigest())


# --- checks ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Check:
    """One direct exact check: its name, whether it passed, and what it compared."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class _Computed:
    output: Json
    checks: tuple[Check, ...]
    summary: str
    question: str


def _weyl_check(kind: LieType, highest: Weight, which: str = "") -> Check:
    count = sum(kind.character(highest).values())
    dimension = kind.dimension(highest)
    return Check(
        "freudenthal-count-equals-weyl-dimension" + which,
        count == dimension,
        f"{kind.name} {kind.label(highest)}: {count} weights with multiplicity, "
        f"Weyl dimension {dimension}",
    )


def _first_difference(
    left: Mapping[Weight, int], right: Mapping[Weight, int]
) -> str | None:
    for weight in sorted(set(left) | set(right), reverse=True):
        if left.get(weight, 0) != right.get(weight, 0):
            return (
                f"weight ({_vector_text(weight)}) has {left.get(weight, 0)} "
                f"against {right.get(weight, 0)}"
            )
    return None


def _coroot_form(kind: LieType) -> list[list[Fraction]]:
    """Return the invariant form on the Cartan subalgebra in coroot coordinates.

    Its entries are ``(alpha_i^vee, alpha_j^vee) = 2 a_ij / (alpha_i, alpha_i)``
    with long roots of squared length 2, and 1 on each ``U1`` charge.  It is
    the inverse of the matrix of :meth:`LieType.inner` on Dynkin labels.
    """
    size = kind.semisimple_rank
    form = [[Fraction(0)] * kind.rank for _ in range(kind.rank)]
    for i in range(size):
        for j in range(size):
            form[i][j] = 2 * Fraction(kind.cartan[i][j]) / kind.lengths[i]
    for k in range(size, kind.rank):
        form[k][k] = Fraction(1)
    return form


def _embedding_indices(
    embedding: Embedding,
) -> tuple[tuple[Fraction, ...], list[str]]:
    """Return the index of each simple target factor from the projection alone.

    The Cartan subalgebra of the target maps into that of the source by the
    transpose ``P^T`` of the projection, so the source form restricts to
    ``P G P^T``, where ``G`` is :func:`_coroot_form` of the source.  For a
    subalgebra this is block diagonal over the simple factors of the target
    and each block is the index times the target's own form.
    """
    source, target, rows = embedding.source, embedding.target, embedding.projection
    form = _coroot_form(source)
    middle = [
        [
            sum((row[i] * form[i][j] for i in range(source.rank)), Fraction(0))
            for j in range(source.rank)
        ]
        for row in rows
    ]
    restricted = [
        [
            sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))
            for right in rows
        ]
        for left in middle
    ]
    own = _coroot_form(target)
    block = [
        next(
            (
                k
                for k, offset in enumerate(target.offsets)
                if offset <= row < offset + target.factors[k][1]
            ),
            -1,
        )
        for row in range(target.rank)
    ]
    indices = tuple(
        restricted[offset][offset] / own[offset][offset] for offset in target.offsets
    )
    problems = []
    for a in range(target.rank):
        for b in range(target.rank):
            if block[a] != block[b] or block[a] == -1:
                expected = Fraction(0) if block[a] != block[b] else restricted[a][b]
            else:
                expected = indices[block[a]] * own[a][b]
            if restricted[a][b] != expected:
                problems.append(
                    f"entry ({a}, {b}) of P G P^T is {restricted[a][b]}, not {expected}"
                )
    for (family, size), index in zip(target.factors, indices, strict=True):
        if index <= 0:
            problems.append(f"the index {index} of {family}{size} is not positive")
        elif source.is_simple and index.denominator != 1:
            problems.append(
                f"the index {index} of {family}{size} is not an integer, as the "
                "embedding index in a simple algebra must be"
            )
    return indices, problems


# --- branching --------------------------------------------------------------------


def _branching(
    data: Mapping[str, object], stored: Mapping[str, object] | None
) -> _Computed:
    del stored
    source = _type(data["source"], "input.source")
    target = _type(data["target"], "input.target")
    rows = _vectors(data["projection"], "input.projection", source.rank)
    highest = _vector(data["highestWeight"], "input.highestWeight", source.rank)
    _text(data["embedding"], "input.embedding")
    embedding = Embedding(source, target, rows)
    content = embedding.branch(highest)
    source_dimension = source.dimension(highest)
    total = target.total_dimension(content)
    checks = [
        _weyl_check(source, highest),
        Check(
            "dimension-sum",
            total == source_dimension,
            f"{source_dimension} = {total} summed over the target components",
        ),
    ]
    projected: Character = {}
    for weight, multiplicity in source.character(highest).items():
        image = embedding.project(weight)
        projected[image] = projected.get(image, 0) + multiplicity
    summed: Character = {}
    for weight, count in content.items():
        for image, multiplicity in target.character(weight).items():
            summed[image] = summed.get(image, 0) + count * multiplicity
    difference = _first_difference(
        {w: m for w, m in projected.items() if m},
        {w: m for w, m in summed.items() if m},
    )
    checks.append(
        Check(
            "projected-character-equals-target-characters",
            difference is None,
            difference
            or f"all {len(projected)} projected weights match the target characters",
        )
    )
    indices, problems = _embedding_indices(embedding)
    checks.append(
        Check(
            "invariant-form-restricts-to-index-times-target-form",
            not problems,
            "; ".join(problems)
            or "embedding index "
            + (", ".join(str(index) for index in indices) or "(no simple factor)"),
        )
    )
    whole: Fraction | None = None
    if source.is_simple and target.factors:
        whole = source.index(highest)
        mismatches = []
        for offset, (family, size), index in zip(
            target.offsets, target.factors, indices, strict=True
        ):
            single = LieType([(family, size)])
            found = Fraction(0)
            for weight, count in content.items():
                piece = weight[offset : offset + size]
                others = target.dimension(weight) // single.dimension(piece)
                found += count * others * single.index(piece)
            if found != index * whole:
                mismatches.append(
                    f"{family}{size}: components give {found}, index times "
                    f"{whole} is {index * whole}"
                )
        checks.append(
            Check(
                "dynkin-index-sum",
                not mismatches,
                "; ".join(mismatches)
                or f"source Dynkin index {whole} times the embedding index",
            )
        )
    rule = embedding.show(highest)
    if len(rule) > _MAX_SUMMARY:
        rule = (
            f"{source.label(highest)} splits into {len(content)} irreducible components"
        )
    output: Json = {
        "components": _components(content, target),
        "sourceDimension": source_dimension,
        "embeddingIndex": [str(index) for index in indices],
        "sourceDynkinIndex": None if whole is None else str(whole),
    }
    return _Computed(
        output,
        tuple(checks),
        f"{source.name} > {target.name}: {rule}",
        f"Branch the {source.name} representation with highest weight "
        f"({_vector_text(highest)}) to {target.name} through the stored "
        "projection matrix.",
    )


# --- tensor products --------------------------------------------------------------


def _tensor(
    data: Mapping[str, object], stored: Mapping[str, object] | None
) -> _Computed:
    del stored
    kind = _type(data["type"], "input.type")
    first = _vector(data["first"], "input.first", kind.rank)
    second = _vector(data["second"], "input.second", kind.rank)
    content = kind.tensor(first, second)
    product = kind.dimension(first) * kind.dimension(second)
    total = kind.total_dimension(content)
    checks = [
        _weyl_check(kind, first, "-first"),
        _weyl_check(kind, second, "-second"),
        Check(
            "dimension-product",
            total == product,
            f"{kind.dimension(first)} x {kind.dimension(second)} = {product}, "
            f"components sum to {total}",
        ),
    ]
    # Both sides are Weyl invariant, so the dominant weights decide equality.
    dominant: Character = {}
    left, right = kind.character(first), kind.character(second)
    for u, m in left.items():
        for v, n in right.items():
            weight = tuple(a + b for a, b in zip(u, v, strict=True))
            if kind.is_dominant(weight):
                dominant[weight] = dominant.get(weight, 0) + m * n
    summed: Character = {}
    for weight, count in content.items():
        for image, multiplicity in kind.dominant_character(weight).items():
            summed[image] = summed.get(image, 0) + count * multiplicity
    difference = _first_difference(dominant, summed)
    checks.append(
        Check(
            "character-product",
            difference is None,
            difference or f"all {len(dominant)} dominant weights of the product agree",
        )
    )
    index: Fraction | None = None
    if kind.is_simple:
        index = kind.dimension(second) * kind.index(first) + kind.dimension(
            first
        ) * kind.index(second)
        found = sum(
            (count * kind.index(weight) for weight, count in content.items()),
            Fraction(0),
        )
        checks.append(
            Check(
                "dynkin-index-sum",
                found == index,
                f"components give {found}, dim(W) I(V) + dim(V) I(W) = {index}",
            )
        )
    rule = f"{kind.label(first)} x {kind.label(second)} = {kind.show(content)}"
    if len(rule) > _MAX_SUMMARY:
        rule = f"the product splits into {len(content)} irreducible components"
    output: Json = {
        "components": _components(content, kind),
        "dimension": product,
        "dynkinIndex": None if index is None else str(index),
    }
    return _Computed(
        output,
        tuple(checks),
        f"{kind.name}: {rule}",
        f"Decompose the tensor product of the {kind.name} representations with "
        f"highest weights ({_vector_text(first)}) and ({_vector_text(second)}).",
    )


# --- identification ---------------------------------------------------------------


def _pack(algebra: LieAlgebra) -> list[JSONValue]:
    """Write ``[x_i, x_j] = sum c x_k`` for ``i < j`` as ``i,j,k,c`` entries."""
    chunks: list[JSONValue] = []
    current: list[str] = []
    length = 0
    size = algebra.dimension
    for i in range(size):
        for j in range(i + 1, size):
            for k, value in enumerate(algebra.basis_bracket(i, j)):
                if value:
                    entry = f"{i},{j},{k},{value}"
                    if current and length + len(entry) + 1 > _CHUNK:
                        chunks.append(" ".join(current))
                        current, length = [], 0
                    current.append(entry)
                    length += len(entry) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def _unpack(data: Mapping[str, object]) -> LieAlgebra:
    name = _text(data["name"], "input.name")
    size = data["dimension"]
    if type(size) is not int or size < 1:
        raise RepresentationEvidenceError("input.dimension must be a positive integer")
    chunks = data["structureConstants"]
    if type(chunks) is not list or any(type(chunk) is not str for chunk in chunks):
        raise RepresentationEvidenceError(
            "input.structureConstants must be a list of text chunks"
        )
    brackets: dict[tuple[int, int], list[Fraction]] = {}
    previous = (-1, -1, -1)
    for chunk in cast(list[str], chunks):
        for entry in chunk.split(" "):
            parts = entry.split(",")
            if len(parts) != 4 or not all(_INDEX.fullmatch(p) for p in parts[:3]):
                raise RepresentationEvidenceError(
                    f"input.structureConstants has {entry[:40]!r}; each entry is "
                    "i,j,k,c with zero-based indices"
                )
            i, j, k = (int(p) for p in parts[:3])
            value = _rational(parts[3], "input.structureConstants")
            if not (i < j < size and k < size) or value == 0 or (i, j, k) <= previous:
                raise RepresentationEvidenceError(
                    f"input.structureConstants has {entry[:40]!r}; entries need "
                    "i < j < dimension, k < dimension, c nonzero, in increasing order"
                )
            previous = (i, j, k)
            brackets.setdefault((i, j), [Fraction(0)] * size)[k] = value
    table: dict[tuple[int, int], Sequence[Fraction]] = {}
    for (i, j), vector in brackets.items():
        table[(i, j)] = vector
        table[(j, i)] = [-value for value in vector]
    return LieAlgebra(table, size, name=name)


def _chevalley_check(found: ls.RootDecomposition) -> Check:
    matrix = found.cartan_matrix()
    generators = found.chevalley_generators()
    algebra = found.algebra
    zero = (ls.Gauss(),) * algebra.dimension
    failures = []
    for i, (e, f, h) in enumerate(generators):
        if ls.bracket(algebra, e, f) != h:
            failures.append(f"[e{i}, f{i}] != h{i}")
        for j, (e2, f2, _) in enumerate(generators):
            a = ls.Gauss(matrix[j][i])
            if ls.bracket(algebra, h, e2) != tuple(a * v for v in e2):
                failures.append(f"[h{i}, e{j}] != a{j}{i} e{j}")
            if ls.bracket(algebra, h, f2) != tuple(-a * v for v in f2):
                failures.append(f"[h{i}, f{j}] != -a{j}{i} f{j}")
            if i != j and ls.bracket(algebra, e, f2) != zero:
                failures.append(f"[e{i}, f{j}] != 0")
    return Check(
        "chevalley-relations",
        not failures,
        "; ".join(failures[:5])
        or f"[e_i, f_j], [h_i, e_j], [h_i, f_j] for {len(generators)} simple roots",
    )


def _identification(
    data: Mapping[str, object], stored: Mapping[str, object] | None
) -> _Computed:
    algebra = _unpack(data)
    size = algebra.dimension
    signature = algebra.killing_signature()
    checks = [
        Check(
            "jacobi-identity",
            algebra.jacobi_holds(),
            f"every triple of the {size} basis elements",
        ),
        Check(
            "killing-form-nondegenerate",
            signature[2] == 0,
            f"Killing signature (positive, negative, zero) = {signature}",
        ),
    ]
    if signature[2]:
        raise RepresentationEvidenceError(
            f"{algebra.name} is not semisimple: its Killing form has a "
            f"{signature[2]}-dimensional kernel"
        )
    if stored is None:
        found = ls.root_decomposition(algebra)
        torus: tuple[Vector, ...] = found.torus
    else:
        torus = tuple(_vectors(stored.get("torus"), "output.torus", size))
        clashes = [
            f"[h{a}, h{b}]"
            for a in range(len(torus))
            for b in range(a + 1, len(torus))
            if any(algebra.bracket(torus[a], torus[b]))
        ]
        if clashes:
            raise RepresentationEvidenceError(
                "the stored Cartan subalgebra basis does not commute: "
                + ", ".join(clashes[:5])
                + " are nonzero"
            )
        found = ls.root_decomposition(algebra, torus=torus)
    checks.append(
        Check(
            "cartan-basis-commutes",
            not any(
                any(algebra.bracket(a, b)) for a in found.torus for b in found.torus
            ),
            f"{found.rank} basis elements bracket to zero",
        )
    )
    checks.append(
        Check(
            "dimension-equals-rank-plus-roots",
            found.torus == torus and size == found.rank + len(found.roots),
            f"{size} = {found.rank} + {len(found.roots)} with one-dimensional root "
            "spaces and the stored basis kept",
        )
    )
    checks.append(_chevalley_check(found))
    components = found.components()
    central = found.rank - len(found.simple)
    expected_roots = 2 * sum(len(LieType([part]).positive_roots) for part in components)
    expected_size = sum(LieType([part]).algebra_dimension for part in components)
    checks.append(
        Check(
            "type-matches-dimension-and-root-count",
            expected_size + central == size and expected_roots == len(found.roots),
            f"{found.type} has dimension {expected_size + central} and "
            f"{expected_roots} roots",
        )
    )
    identification = f"{found.type}, real form " + " + ".join(found.summands())
    output: Json = {
        "identification": identification,
        "components": [f"{family}{rank}" for family, rank in components],
        "cartanMatrix": [_vector_text(row) for row in found.cartan_matrix()],
        "torus": [_vector_text(vector) for vector in found.torus],
        "kinds": list(found.kinds),
        "simpleRoots": [_vector_text(root) for root in found.simple],
        "rootCount": len(found.roots),
        "killingSignature": list(signature),
    }
    return _Computed(
        output,
        tuple(checks),
        f"dimension {size}: {identification}",
        f"Identify the Lie algebra of dimension {size} given by the stored "
        "structure constants.",
    )


# --- kinds and contracts ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Kind:
    inputs: frozenset[str]
    outputs: frozenset[str]
    algorithms: tuple[tuple[str, str], ...]
    assumptions: tuple[tuple[str, str], ...]
    compute: Callable[[Mapping[str, object], Mapping[str, object] | None], _Computed]
    remedy: str


_WEIGHTS = (
    "weights",
    "Dynkin labels of each simple factor in Bourbaki order, then one charge per U1",
)
_KINDS: dict[str, _Kind] = {
    "branching": _Kind(
        frozenset(("embedding", "source", "target", "projection", "highestWeight")),
        frozenset(
            ("components", "sourceDimension", "embeddingIndex", "sourceDynkinIndex")
        ),
        (
            ("character", "anyalgebra.weights.freudenthal.v1"),
            ("checks", "anyalgebra.representation_evidence.branching.v1"),
            ("decomposition", "anyalgebra.weights.dominant-peeling.v1"),
        ),
        (
            _WEIGHTS,
            ("projection", "row k gives target label k from the source labels"),
        ),
        _branching,
        "certify_branching",
    ),
    "tensor": _Kind(
        frozenset(("type", "first", "second")),
        frozenset(("components", "dimension", "dynkinIndex")),
        (
            ("character", "anyalgebra.weights.freudenthal.v1"),
            ("checks", "anyalgebra.representation_evidence.tensor.v1"),
            ("tensor", "anyalgebra.weights.klimyk.v1"),
        ),
        (_WEIGHTS,),
        _tensor,
        "certify_tensor",
    ),
    "identification": _Kind(
        frozenset(("name", "dimension", "structureConstants")),
        frozenset(
            (
                "identification",
                "components",
                "cartanMatrix",
                "torus",
                "kinds",
                "simpleRoots",
                "rootCount",
                "killingSignature",
            )
        ),
        (
            ("checks", "anyalgebra.representation_evidence.identification.v1"),
            ("real-form", "anyalgebra.lie_structure.killing-signature.v1"),
            ("roots", "anyalgebra.lie_structure.root_decomposition.v1"),
        ),
        (
            ("basis", "[x_i, x_j] = sum_k c x_k with zero-based i < j"),
            ("roots", "a root lists alpha(h_k), times i for an imaginary direction"),
        ),
        _identification,
        "certify_identification",
    ),
}


def _contract(
    kind: str, input_hash: SemanticHash, computed: _Computed
) -> CalculationContract:
    spec = _KINDS[kind]
    return CalculationContract.create(
        contract_name=f"anyalgebra.representation.{kind}.v1",
        project_id="anyalgebra.representation_evidence",
        question=computed.question,
        acceptable_outcomes=("constructed",),
        input_hashes=((_INPUT_ROLE, input_hash),),
        source_anchors=(),
        convention_manifests=(),
        algorithms=spec.algorithms,
        backend_request="exact",
        backend_name="anyalgebra-python-reference",
        backend_version="1",
        assumptions=spec.assumptions,
        theorem_hypotheses=(),
        bounds=(),
        required_cross_checks=tuple(check.name for check in computed.checks),
        expected_artifacts=(_OUTPUT_ROLE,),
        acceptance_predicates=(
            "the recomputed output equals the stored output",
            "every listed direct check passes",
        ),
    )


def _environment(role: str) -> ExecutionEnvironment:
    return ExecutionEnvironment.create(
        platform=sys.platform if role == "certify" else f"{sys.platform}+replay",
        python_version=_platform.python_version(),
        software_revision=f"anyalgebra-{__version__}",
    )


def _seal(
    contract: CalculationContract,
    computed: _Computed,
    output_hash: SemanticHash,
    role: str,
) -> ResultReceipt:
    packet = CalculationResult.create(
        outcome="constructed",
        summary=computed.summary,
        artifacts=(output_hash,),
        checks_performed=tuple(check.name for check in computed.checks),
    )
    return run_calculation(contract, lambda _: packet, environment=_environment(role))


# --- the record -------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class RepresentationEvidence:
    """A statement with its sealed receipt.

    ``input`` holds everything needed to recompute the statement and
    ``output`` everything it claims; both are plain JSON objects with exact
    rationals written as text.  ``receipt`` binds their hashes.  Use
    :meth:`to_record` to store it and :func:`replay` to check it.
    """

    kind: str
    input_text: str
    output_text: str
    receipt: ResultReceipt

    @property
    def input(self) -> Json:
        """Return a fresh copy of the stored input."""
        return cast(Json, json.loads(self.input_text))

    @property
    def output(self) -> Json:
        """Return a fresh copy of the stored output."""
        return cast(Json, json.loads(self.output_text))

    @property
    def summary(self) -> str:
        """Return the one-line statement sealed in the receipt."""
        return self.receipt.summary

    @property
    def evidence_id(self) -> str:
        """Return the content address of the whole record."""
        digest = hashlib.sha256(self.canonical_bytes()).hexdigest()
        return f"representation-evidence:sha256:{digest}"

    def to_record(self) -> Json:
        """Return the record as JSON-ready data (ADR-0007)."""
        return _REGISTRY.to_record(self)

    def canonical_bytes(self) -> bytes:
        """Return the canonical UTF-8 JSON bytes of the record."""
        return canonical_json(self, registry=_REGISTRY)

    def show(self) -> str:
        """Return a short report: the statement, the receipt, and the checks."""
        checks = ", ".join(self.receipt.checks_performed)
        return (
            f"{self.kind}: {self.summary}\n"
            f"  receipt {self.receipt.receipt_id} ({self.receipt.evidence_tier}, "
            f"{self.receipt.mathematical_outcome})\n"
            f"  checks: {checks}"
        )

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is RepresentationEvidence
            and self.canonical_bytes() == other.canonical_bytes()
        )

    def __hash__(self) -> int:
        return hash(self.canonical_bytes())

    def __repr__(self) -> str:
        return f"RepresentationEvidence({self.kind!r}, {self.summary!r})"


def _encode(value: RepresentationEvidence) -> Json:
    return {
        "kind": value.kind,
        "statement": {"input": value.input, "output": value.output},
        "receipt": cast(JSONValue, result_receipt_record(value.receipt)),
        "receiptId": value.receipt.receipt_id,
    }


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if type(value) in (tuple, list):
        return [_plain(item) for item in cast(Sequence[object], value)]
    return value


def _decode(record: Mapping[str, object]) -> RepresentationEvidence:
    return evidence_from_record(_plain(record))


_REGISTRY = SerializerRegistry().with_codec(
    _TAG, _VERSION, RepresentationEvidence, _encode, _decode
)


def representation_evidence_registry() -> SerializerRegistry:
    """Return the allow-listed codec registry for evidence records."""
    return _REGISTRY


def _keys(value: object, expected: frozenset[str], field: str) -> Mapping[str, object]:
    if type(value) is not dict:
        raise RepresentationEvidenceError(f"{field} must be a JSON object")
    found = set(cast(dict[str, object], value))
    if found != expected:
        missing, extra = sorted(expected - found), sorted(found - expected)
        raise RepresentationEvidenceError(
            f"{field} has the wrong fields"
            + (f"; missing {', '.join(missing)}" if missing else "")
            + (f"; unexpected {', '.join(map(str, extra))}" if extra else "")
        )
    return cast(dict[str, object], value)


def evidence_from_record(record: object) -> RepresentationEvidence:
    """Read a record written by :meth:`RepresentationEvidence.to_record`.

    This checks the shape of the record and the integrity of its receipt; it
    does not recompute anything.  Use :func:`replay` for that.
    """
    fields = _keys(
        record,
        frozenset(
            ("schemaType", "schemaVersion", "kind", "statement", "receipt", "receiptId")
        ),
        "the record",
    )
    if fields["schemaType"] != _TAG:
        raise RepresentationEvidenceError(
            f"this is not a representation evidence record; schemaType must be {_TAG}"
        )
    if fields["schemaVersion"] != _VERSION:
        raise RepresentationEvidenceError(
            "the record has a schemaVersion this version of anyalgebra does not "
            "read; upgrade anyalgebra"
        )
    kind = fields["kind"]
    if type(kind) is not str or kind not in _KINDS:
        raise RepresentationEvidenceError(
            f"kind must be one of {', '.join(sorted(_KINDS))}"
        )
    spec = _KINDS[kind]
    statement = _keys(fields["statement"], frozenset(("input", "output")), "statement")
    data = cast(Json, _keys(statement["input"], spec.inputs, "statement.input"))
    claimed = cast(Json, _keys(statement["output"], spec.outputs, "statement.output"))
    _part_hash(kind, _INPUT_ROLE, data)
    _part_hash(kind, _OUTPUT_ROLE, claimed)
    try:
        receipt = result_receipt_registry().from_record(fields["receipt"])
    except (SchemaError, ReceiptError) as error:
        raise RepresentationEvidenceError(
            "the embedded receipt is not a valid ResultReceipt record "
            f"({getattr(error, 'code', 'invalid')}); it was damaged or edited"
        ) from error
    assert type(receipt) is ResultReceipt
    if fields["receiptId"] != receipt.receipt_id:
        raise RepresentationEvidenceError(
            "the receipt was edited after it was sealed: its content address is "
            f"{receipt.receipt_id}, but the record names {fields['receiptId']!r}"
        )
    return RepresentationEvidence(
        kind, _canonical_text(data), _canonical_text(claimed), receipt
    )


# --- certification ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Certified(Generic[T]):
    """A plain result together with its evidence record."""

    value: T
    evidence: RepresentationEvidence


def _certify(kind: str, data: Json) -> RepresentationEvidence:
    computed = _KINDS[kind].compute(data, None)
    failed = [check for check in computed.checks if not check.passed]
    if failed:
        raise RepresentationEvidenceError(
            "no evidence was produced because a check failed: "
            + "; ".join(f"{check.name}: {check.detail}" for check in failed)
        )
    input_hash = _part_hash(kind, _INPUT_ROLE, data)
    output_hash = _part_hash(kind, _OUTPUT_ROLE, computed.output)
    receipt = _seal(
        _contract(kind, input_hash, computed), computed, output_hash, "certify"
    )
    if receipt.execution_status != "completed":
        raise RepresentationEvidenceError(
            "the receipt could not be sealed: " + ", ".join(receipt.warnings)
        )
    evidence = RepresentationEvidence(
        kind, _canonical_text(data), _canonical_text(computed.output), receipt
    )
    try:
        evidence.canonical_bytes()
    except SchemaError as error:
        raise RepresentationEvidenceError(
            f"the record is too large for one ADR-0007 record ({error.code}): "
            + _LIMITS
        ) from error
    return evidence


def certify_branching(
    embedding: Embedding | BranchingPath, highest: Sequence[Number]
) -> Certified[Character]:
    """Branch a representation as :meth:`Embedding.branch` does, with evidence.

    ``value`` is exactly ``embedding.branch(highest)``.  A path is branched
    through its composite embedding.
    """
    step = embedding.embedding if isinstance(embedding, BranchingPath) else embedding
    if not isinstance(step, Embedding):
        raise RepresentationEvidenceError(
            "certify_branching needs an Embedding or a BranchingPath"
        )
    weight = step.source.check(highest)
    data: Json = {
        "embedding": step.identifier[:_MAX_NAME],
        "source": step.source.name,
        "target": step.target.name,
        "projection": [_vector_text(row) for row in step.projection],
        "highestWeight": _vector_text(weight),
    }
    return Certified(step.branch(weight), _certify("branching", data))


def certify_tensor(
    kind: LieType | str, first: Sequence[Number], second: Sequence[Number]
) -> Certified[Character]:
    """Decompose a tensor product as :meth:`LieType.tensor` does, with evidence."""
    checked = lie_type(kind) if isinstance(kind, str) else kind
    a, b = checked.check(first), checked.check(second)
    data: Json = {
        "type": checked.name,
        "first": _vector_text(a),
        "second": _vector_text(b),
    }
    return Certified(checked.tensor(a, b), _certify("tensor", data))


def certify_identification(algebra: LieAlgebra) -> Certified[str]:
    """Identify an algebra as :func:`~anyalgebra.lie_structure.identify` does.

    The record stores the structure constants, the Cartan subalgebra basis
    that was found, its root data, and the Killing signature.
    """
    data: Json = {
        "name": algebra.name[:_MAX_NAME] or "g",
        "dimension": algebra.dimension,
        "structureConstants": _pack(algebra),
    }
    evidence = _certify("identification", data)
    return Certified(cast(str, evidence.output["identification"]), evidence)


# --- replay -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepresentationReplay:
    """What :func:`replay` found.

    ``ok`` is true exactly when there are no ``problems``: the stored output
    equals the recomputed one, every check passed, the statement matches its
    receipt, and the general replay comparison reports ``exact_match``.
    """

    kind: str | None
    ok: bool
    checks: tuple[Check, ...]
    problems: tuple[str, ...]
    report: ReplayReport | None

    def show(self) -> str:
        """Return the outcome, each check, and each problem, one per line."""
        lines = [
            f"replay of {self.kind or 'a'} record: {'OK' if self.ok else 'FAILED'}"
        ]
        lines += [
            f"  [{'pass' if check.passed else 'FAIL'}] {check.name}: {check.detail}"
            for check in self.checks
        ]
        lines += [f"  problem: {problem}" for problem in self.problems]
        return "\n".join(lines)


def _rendered(
    kind: str, data: Mapping[str, object], output: Mapping[str, object]
) -> str:
    """Show stored components as a rule when they can be read, else as data."""
    try:
        target = _type(data["target" if kind == "branching" else "type"], "input")
        return target.show(_parse_components(output["components"], target, "output"))
    except (EasyError, KeyError, ArithmeticError):
        return json.dumps(output.get("components"))[:200]


def _explain(report: ReplayReport) -> str:
    if report.status == "stale":
        return (
            "the stored receipt was made under a different contract ("
            + ", ".join(report.stale_edges)
            + "): the input was changed or the record was made by other "
            "versions of these checks"
        )
    if report.status == "mismatch":
        return "the recomputed result differs from the sealed receipt in " + ", ".join(
            report.mismatch_fields
        )
    return "the stored receipt did not complete, so there is nothing to compare"


def replay(evidence: object) -> RepresentationReplay:
    """Recompute a record and say whether it holds.

    ``evidence`` is a :class:`RepresentationEvidence` or a record from
    :meth:`~RepresentationEvidence.to_record` (for example after
    ``json.load``).  Nothing is trusted: the output is recomputed from the
    stored input, every check is rerun, the statement is compared with the
    hashes in its receipt, and a fresh receipt is compared with the stored one
    by :func:`~anyalgebra.evidence.replay.verify_replay`.  Problems are
    returned, not raised.
    """
    try:
        record = (
            evidence.to_record()
            if type(evidence) is RepresentationEvidence
            else evidence
        )
        checked = evidence_from_record(record)
    except (RepresentationEvidenceError, SchemaError, ReceiptError) as error:
        return RepresentationReplay(None, False, (), (str(error),), None)
    kind, spec = checked.kind, _KINDS[checked.kind]
    data, claimed, receipt = checked.input, checked.output, checked.receipt
    remedy = f"make a new record with {spec.remedy}() instead of editing one"
    problems: list[str] = []
    input_hash = _part_hash(kind, _INPUT_ROLE, data)
    if receipt.input_hashes != ((_INPUT_ROLE, input_hash),):
        problems.append(
            "statement.input does not match the hash sealed in the receipt; "
            f"the input was edited after the record was made; {remedy}"
        )
    if receipt.artifacts != (_part_hash(kind, _OUTPUT_ROLE, claimed),):
        problems.append(
            "statement.output does not match the hash sealed in the receipt; "
            f"the output was edited after the record was made; {remedy}"
        )
    try:
        computed = spec.compute(data, claimed)
    except (EasyError, ArithmeticError) as error:
        problems.append(f"the stored input cannot be recomputed: {error}")
        return RepresentationReplay(kind, False, (), tuple(problems), None)
    problems += [
        f"check {check.name} failed: {check.detail}"
        for check in computed.checks
        if not check.passed
    ]
    if _canonical_text(computed.output) != _canonical_text(claimed):
        fields = sorted(
            key for key in claimed if claimed[key] != computed.output.get(key)
        )
        detail = ""
        if "components" in fields:
            detail = (
                f": stored {_rendered(kind, data, claimed)}, recomputed "
                f"{_rendered(kind, data, computed.output)}"
            )
        problems.append(
            "the recomputed output differs from the stored output in "
            + ", ".join(fields)
            + detail
        )
    output_hash = _part_hash(kind, _OUTPUT_ROLE, computed.output)
    rerun = _seal(
        _contract(kind, input_hash, computed), computed, output_hash, "replay"
    )
    report: ReplayReport | None = None
    try:
        report = verify_replay(
            receipt,
            resolver=ReplayResolver.create(
                receipts=(receipt, rerun),
                reruns=((receipt.semantic_hash, rerun.semantic_hash),),
            ),
        )
    except ReplayError as error:
        problems.append(f"the receipts could not be compared: {error}")
    if report is not None and report.status != "exact_match":
        problems.append(_explain(report))
    if rerun.summary != receipt.summary:
        problems.append(
            f"the receipt summary {receipt.summary!r} differs from the recomputed "
            f"{rerun.summary!r}"
        )
    return RepresentationReplay(
        kind, not problems, computed.checks, tuple(problems), report
    )
