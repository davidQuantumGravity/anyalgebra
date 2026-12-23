# Representations, branching and subalgebras

Status: implemented through v0.1.13 for complex simple Lie algebras and
their real forms; see the limits at the end.

```python
import anyalgebra.branching as ab
import anyalgebra.real_forms as rf
import anyalgebra.representations as ar
import anyalgebra.weights as aw
```

## Types and weights

A type is a sum of simple factors and `U1` factors: `aw.lie_type("E6")`,
`aw.lie_type("A2+A1+U1")`. A weight is a tuple: the Dynkin labels of each
simple factor in the Bourbaki numbering, in order, then one charge per `U1`.
An irreducible representation is named by its highest weight.

```python
E6 = aw.lie_type("E6")
first = (1, 0, 0, 0, 0, 0)
print(E6.dimension(first))                       # 27
print(E6.show(E6.tensor(first, first)))          # 351 + 351' + 27*
print(E6.show(E6.symmetric_power(first, 3)))     # 3003 + 650 + 1
print(E6.reality(first), E6.index(first))        # complex 6
```

| Call | Result |
|---|---|
| `T.dimension(w)` | Weyl's dimension formula |
| `T.character(w)`, `T.dominant_character(w)` | every weight, or the dominant ones, with multiplicities (Freudenthal) |
| `T.tensor(v, w)` | the content of a tensor product (Klimyk) |
| `T.symmetric_power(w, k)`, `T.exterior_power(w, k)` | the content of a power, for any `k` |
| `T.decompose(character)` | the irreducible content of a set of weights |
| `T.dual(w)`, `T.reality(w)` | the dual; `real`, `pseudoreal` or `complex` |
| `T.casimir(w)`, `T.index(w)` | `(w, w + 2 rho)` and the Dynkin index, 1 for the defining representation of `A_n` |
| `T.orbit(w)`, `T.to_dominant(w)`, `T.inner(v, w)` | the Weyl group and the invariant form, long roots of squared length 2 |
| `T.label(w)`, `T.show(content)` | names by dimension, such as `(3*,2)(1)` |

Weights come back as `al.RationalVector`, a tuple of exact fractions that
prints as `(0, 1, 0, 0, 0, 0)` or `(1, -1/3)` and otherwise behaves as the
plain tuple: it compares and hashes the same, so either can be a dictionary
key.

A representation is named by its dimension. A complex representation whose
highest weight is smaller than that of its dual, in the order of tuples, is
marked `*`; a second representation with the same name gets a prime. These
are conventions of this package: the tables in the literature differ among
themselves on which member of a pair carries the bar.

The evaluator works with integer Dynkin labels and separate rational
charges. It reuses the root data and dominant multiplicities of each type.
For multiples of a fundamental weight, the factors in Weyl's dimension
formula that are independent of the multiple cancel. Small Weyl orbits
can be shared by several characters. For an A1 factor with only abelian
charges alongside it, the multiplicity of a summand of highest label
`n` is `m(n) - m(n+2)` at fixed charges. Each A1 string has step two.

For symmetric and exterior powers it expands the base representation
only. Newton's identities combine earlier irreducible multiplicities
with the base weights multiplied by the order of each Adams operation.
Shifted Weyl reflections give the signs. In unshifted Dynkin labels a
coordinate of `-1` puts the shifted weight on a wall, so its contribution
vanishes. The final division at each degree must be exact.

For example, the adjoint representation of E8 has 241 distinct weights.
Its square needs 482 shifted terms before reflections. As dimension
checks, the symmetric square gives `27000 + 3875 + 1 = 30876` and the
exterior square gives `30380 + 248 = 30628`. The cost of higher powers
also depends on the number of intermediate irreducible summands.

## Global questions

The centre of the simply connected group is the weight lattice modulo the
root lattice. It is computed from the Cartan matrix by Smith normal form.

```python
D4 = aw.lie_type("D4")
vector, spinor, adjoint = (1, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0)
print(D4.center())                               # (2, 2)
print(D4.congruency(vector), D4.congruency(spinor))
print(D4.fundamental_group([vector]))            # 2: the group SO(8)
print(D4.fundamental_group([vector, spinor]))    # 1: the group Spin(8)
print(D4.fundamental_group([adjoint]))           # 4: the adjoint group
```

| Call | Answers |
|---|---|
| `T.center()` | the orders of the cyclic factors of the centre |
| `T.congruency(w)` | the class of a weight; zero exactly on the root lattice, and additive |
| `T.acting_center(reps)` | how much of the centre acts nontrivially on some representations |
| `T.fundamental_group(reps)` | the order of the fundamental group of the group that acts faithfully on them |

So a set of representations determines the global form of the group: the
one on which they are all single-valued and together faithful.

## Subalgebras and branching

An embedding of `h` in `g` is a projection matrix from weights of `g` to
weights of `h`. Branching projects the weights of a representation and
decomposes the result.

```python
for step in ab.maximal_subalgebras(E6):
    print(step.target.name, "|", step.show(first))
```

The regular, representation-defined, folding, and structure-constant rules
derive their projection matrices. The complete exceptional catalog also
contains verified standard projection data for the special maximal
embeddings that cannot be generated by those constructions alone.

| Call | Subalgebra |
|---|---|
| `ab.regular(T, node)` | delete a node of the extended Dynkin diagram: semisimple of the same rank |
| `ab.regular(T, node, extended=False)` | delete a node of the diagram and keep a `U1`: a Levi subalgebra with its charge |
| `ab.via_representation(sub, [w, ...])` | `sub` inside `sl(N)`, `so(N)` or `sp(N)` by an `N`-dimensional representation |
| `ab.principal_sl2(T)`, `ab.folding(T)` | the principal `A1`; `F4` in `E6` and `G2` in `D4` |
| `ab.from_subalgebra(g, vectors)` | any subalgebra given by explicit elements of a Lie algebra |
| `ab.on_factor(T, k, step)` | an embedding applied to one simple factor of a larger type |

Nodes count from zero in the Bourbaki numbering; the extra node of the
extended diagram has the number `rank`. `ab.marks(T)` gives the coefficients
of the highest root. Deleting a node with a prime mark from the extended
diagram gives a maximal subalgebra, and so does replacing a node with mark 1
by a `U1` (Borel and de Siebenthal).

`ab.from_subalgebra` is the one that does not rest on any table. It extends
a Cartan subalgebra of the subalgebra to one of the whole algebra and
expresses the coroots of one in the coroots of the other, so a branching
rule follows from structure constants alone:

```python
import anyalgebra.lie as al

so5 = al.so(5)
inside = [
    tuple(int(i == k) for i in range(so5.dimension))
    for k, label in enumerate(so5.labels)
    if "5" not in label
]
step = ab.from_subalgebra(so5, inside)
print(step.source.name, ">", step.target.name, "|", step.show((0, 1)))
```

An embedding has `step.branch(w)`, `step.show(w)`, `step.project(weight)`,
`step.then(next_step)` and `step.index()`, the embedding index of each
simple factor. A composite built with `then` is labelled by the types along
the way, such as `E6 > D5+U1 > A4+U1+U1`, exactly like a path found by
`ab.explore`; its `identifier` joins the identifiers of the steps.

Along a chain the `U1` charges are listed oldest first: after
`E6 > D5+U1 > A4+U1+U1` the first charge is the one inside `E6` and the
second the one inside `D5`. A new `U1` is appended after the charges that
the source already has.

## Chains

```python
D5 = aw.lie_type("D5")
for chain in ab.chains(D5, aw.lie_type("A2+A1+U1+U1"), max_steps=2):
    print(chain.label, "|", chain.show((0, 0, 0, 0, 1)))
```

`ab.chains(source, target, max_steps)` walks down through
`ab.maximal_subalgebras` and returns every composite embedding that reaches
the target type; `chain.label` records the path. `ab.regular_subalgebras(T)`
lists the types of all regular semisimple subalgebras by Dynkin's procedure.

## Explore one path or every path

`ab.explore` is the friendly interface for discovering the catalog before
choosing a branching. It preserves distinct embeddings with the same target
type and assigns every embedding a stable identifier.

```python
E8 = aw.lie_type("E8")
explorer = ab.explore(E8)

print(explorer.tree(max_depth=1))
print(explorer.show_paths("A1", E8.highest_root(), max_steps=1))
```

The tree uses portable ASCII by default. Use
`explorer.tree(max_depth=2, style="unicode")` when the output supports box
drawing characters. `max_depth` controls the displayed tree and `max_steps`
controls path search; neither search is unbounded.

Select the deterministic first path or inspect every catalogued path:

```python
first = explorer.path("A1", max_steps=1)
all_paths = explorer.paths("A1", max_steps=1)

print(first.identifier)                         # E8.A1.v
print(first.diagram())
for number, path in enumerate(all_paths, start=1):
    print(number, path.identifier, path.show(E8.highest_root()))
```

`path.branch(w)` and `path.show(w)` branch through that exact sequence.
`explorer.compare(w, target, max_steps=...)` computes every endpoint
character and groups paths that agree. This matters because the same target
type does not determine an embedding: the three maximal `A1` subalgebras of
`E8`, for example, give different adjoint branchings.

Routes to a target with several `U1` factors usually reach it with
different bases for the charges. `charges="basis"` groups the branchings
that agree after an invertible rational change of the `U1` basis, and
`charges="drop"` compares only the semisimple part. From `E6` to
`A2+A1+U1+U1+U1` in at most four steps the 41 routes give 35 branchings as
written but only 2 up to a change of basis, and those two differ by the
conjugation `3 <-> 3*` of `A2`. `ab.same_up_to_charge_basis(a, b, rank)` is
the exact test behind `charges="basis"`.

`explorer.coverage` has `complete`, `scope`, `summary`, `partial`, and
`separate_projects` fields. `coverage.show()` renders them for a report. For
an exceptional source the one-step connected reductive catalog is complete.
Longer paths may enter a classical algebra. The catalog now generates the
square and orthogonal/symplectic tensor families at arbitrary supported rank,
reproduces the published abnormal special entries through ambient rank
fifteen, and includes the spin route `E8 > D8 > B4`. It does not call the
remaining general Weyl-dimension enumeration above rank fifteen complete.
Displayed reports also identify the supported real-form compatibility layer,
real representation structures, disconnected groups, and finite subgroups.

## Large representations

Weights are never written out one by one unless the method needs them.
Dominant weights carry the multiplicities, and there are few of them: the
146,325,270-dimensional representation of `E8` has 14.

```python
E8, large = aw.lie_type("E8"), (0, 0, 0, 0, 1, 0, 0, 0)
to_d8 = next(
    e for e in ab.maximal_subalgebras(E8) if e.identifier == "E8.extended.node0.D8"
)
content = to_d8.branch(large)
print(E8.dimension(large), len(content))         # 146325270 46
print(to_d8.target.total_dimension(content))     # 146325270
```

A subalgebra of equal rank whose roots are roots of the larger algebra has a
dominant chamber made of `|W| / |W'|` chambers of the larger one, 135 for
`D8` in `E8`. One image per chamber replaces the whole orbit. Every other
embedding still runs through the orbits, which takes a fraction of a second
for the 779,247-dimensional representation of `E8` and grows with the
number of distinct weights.

## Explicit matrices and invariants

`ar.irrep` writes the matrices of a representation, with rational entries.

```python
V = ar.irrep("E6", (1, 0, 0, 0, 0, 0))
print(V.dimension, V.relations_hold())           # 27 True
cubic = V.symmetric_invariants(3)[0]
print(len(cubic.terms), set(cubic.terms.values()) == {1, -1})  # 45 True

ten, five = ar.irrep("A4", (0, 1, 0, 0)), ar.irrep("A4", (1, 0, 0, 0))
print(len(ar.invariant_tensors(ten, ten, five)))  # 1: the coupling 10 10 5
```

| Call | Result |
|---|---|
| `ar.irrep(T, w)` | the module with `e`, `f`, `h` (one matrix per simple root), `weights` and `charge` |
| `V.relations_hold()` | checks the Chevalley and Serre relations on the matrices |
| `V.root_vectors` | a matrix for every root, with integer structure constants |
| `V.form` | the invariant bilinear form, or `None` for a complex module |
| `V.symmetric_invariants(d)`, `V.antisymmetric_invariants(d)` | a basis of the invariant polynomials or alternating forms of degree `d` |
| `ar.invariant_tensors(U, V, W)` | a basis of the invariant couplings of several modules |
| `V.twist(p)` | the matrix of a diagram automorphism that fixes the module |
| `ar.split_algebra("E8")` | the split real form with integer structure constants, as a `LieAlgebra` |

An invariant is a callable with integer `terms`. A module may have up to
4,000 dimensions; the number of unknowns in an invariant grows with the
number of index tuples of zero weight, so high degrees need small modules.

## Real forms

`rf.real_form(name)` builds a real form from its Cartan involution, which is
given by a symmetry of the Dynkin diagram and at most one painted node.

```python
g = rf.real_form("su(7,2)")
print(g.show())
print(g.reality((1, 0, 0, 0, 0, 0, 0, 0)))       # complex
h = g.algebra()                                  # rational structure constants
print(h.dimension, h.killing_signature())        # 80 (28, 52, 0)

e7 = rf.real_form("e7(-25)")
print(e7.label((0, 0, 0, 0, 0, 0, 1)))           # 56 (real)
```

| Call | Result |
|---|---|
| `rf.real_form(name)`, `rf.all_real_forms("E7")` | one real form by name, or all of a type |
| `g.character`, `g.compact_dimension`, `g.maximal_compact` | the noncompact minus the compact dimension, and the maximal compact subalgebra |
| `g.real_rank`, `g.restricted_type`, `g.restricted_roots` | the split torus, and the restricted roots with multiplicities |
| `g.satake`, `g.diagram()` | the Satake and Vogan diagrams |
| `g.reality(w)`, `g.conjugate(w)` | `real`, `complex` or `quaternionic`, and the conjugate module |
| `g.algebra()`, `g.parts()` | structure constants in a basis adapted to `k + p`, and the part of each basis element |
| `rf.embedding_forms(step)` | for each real form of the source, the real forms of the embedded subalgebra |

Names that share a character, such as `so(12,6)` and `so*(18)`, are separate
objects here. `e8(-24)` takes about twenty seconds to write out; the diagrams
and the reality of a module are immediate.

`ls.maximal_compact(name)` gives the type of the maximal compact subalgebra
of a named real form, for example `F4` for `e6(-26)` and `B4` for `so(9,1)`.
Together with `ls.identify`, an algebra given by structure constants can be
named and its maximal compact subalgebra read off. The tests check, for
every real form of fourteen types, that the dimension of this subalgebra is
the one the character requires.

The branching explorer also answers the separate embedding-existence
question for every real form of every simple type:

```python
real = ab.explore("E8").real_form("E8(-24)")
print(real.show(include_incompatible=True))

d8 = real.compatibility("E8.extended.node0.D8")
print(d8.target_forms)  # ('so(4,12)', 'so*(16)')
print(d8.embedding.show(E8.highest_root()))
```

`real.maximal()` returns compatible rows. Use
`real.maximal(target_form="so*(16)")` to filter by a target real form, or
`include_incompatible=True` to see certified negative rows. The compact,
split, and E8(-24) compatibility tables cover all eleven complex maximal E8
embeddings. For every other source the rows are computed by
`rf.embedding_forms`, which goes through the involutions that preserve the
embedding. The tests check that it reproduces the published E8 tables and
known symmetric subalgebras of `F4`, `E6` and `E7`. A row is labelled
`unresolved` when the method does not apply, which happens for no embedding
in the catalog up to rank nine.

The compatibility row answers whether a real embedding exists. Its
`branch()` method deliberately returns the same exact complex-character
decomposition as the underlying `Embedding`. For the reality of a summand, ask
the real form of the target. Conjugacy classes inside the real group are not
counted. See the
[real-form compatibility contract](../specifications/real-form-compatibility.md).

## Evidence records

A branching rule, tensor product, or identification quoted in a paper can
carry a record that anyone can replay. The plain calls are unchanged; the
`certify_*` functions return the same value together with the record.

```python
import json
import anyalgebra.representation_evidence as rev

E6, w27 = aw.lie_type("E6"), (1, 0, 0, 0, 0, 0)
certified = rev.certify_branching(ab.folding(E6), w27)
print(certified.value == ab.folding(E6).branch(w27))    # True
print(certified.evidence.summary)                       # E6 > F4: 27 = 26 + 1

text = json.dumps(certified.evidence.to_record())       # store with the paper
result = rev.replay(json.loads(text))
print(result.ok)                                        # True
print(result.show())
```

| Call | Record |
|---|---|
| `rev.certify_branching(step_or_path, w)` | the projection matrix, `w`, and the target irreducibles, with the embedding index |
| `rev.certify_tensor(T, v, w)` | the two highest weights and the irreducible content |
| `rev.certify_identification(g)` | the structure constants, the Cartan subalgebra basis, root data, and the `identify` text |
| `rev.replay(record)` | recomputes, reruns the checks, compares hashes and receipts; `ok`, `checks`, `problems` |

Replay recomputes the output from the stored input and reruns direct exact
checks: dimensions, the projected character against the target characters,
the restriction of the invariant form and the Dynkin indices for a branching;
the Jacobi identity, the Chevalley relations, and the root count for an
identification. An edited record fails with a message that says which part
was edited. The receipt is E1 evidence in the sense of the
[evidence model](../evidence/evidence-model.md): replay is a recomputation
with this package, not an independent proof. The
[design note](../specifications/representation-evidence.md) lists what is
recorded, what replay checks, and what it does not establish.

## Limits

- The maximal connected reductive catalog is complete for exceptional
  complex sources `G2`, `F4`, `E6`, `E7`, and `E8`, including the distinct
  maximal `A1` classes. The classical catalog includes regular and Levi
  embeddings, defining-form families, linear tensor-product families, and
  odd-orthogonal direct sums, parameterized square families, and all three
  orthogonal/symplectic tensor families. It also includes the verified
  abnormal special irreducible entries through ambient rank fifteen. Other
  simple irreducible embeddings remain available through
  `ab.via_representation`; automatically enumerating every matching highest
  weight above rank fifteen remains separate.
- Stable identifiers distinguish catalogued embeddings with the same target
  type. The package does not yet compute conjugacy from first principles for
  an arbitrary user-supplied embedding.
- Real-form compatibility covers one step at a time. Chains of real
  subalgebras after the first step, conjugacy classes in the real group, and
  explicit real matrices of a representation are not computed. The Cartan
  involution of an algebra given by structure constants is not computed
  either: `ls.identify` names it, and `rf.real_form` builds the same form in
  its own basis.
- Disconnected groups and finite subgroups are out of scope here and are
  planned separately.
