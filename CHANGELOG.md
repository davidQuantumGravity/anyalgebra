# Changelog

## Unreleased

Nothing yet.

## 0.1.13 - 2026-12-23

- `ls.identify` now names a semisimple Lie algebra in every basis. Before, it
  gave up when no basis element, or sum of two, had eigenvalues in `Q` or `iQ`.
  It also separates algebras that are simple over `Q` but not over the reals,
  and it is faster.
- New: `ls.cartan_type(g)` and `ls.simple_ideals(g)`.
- `ls.root_decomposition` passes over unsuitable elements quickly and no longer
  stops at large coefficients. `RootDecomposition.summands()` lists the
  simple ideals in an order that does not depend on the basis.
- New: `ls.structure(g)` splits any Lie algebra into a semisimple subalgebra
  and its radical, with `levi_subalgebra`, `nilradical`, `derived_series` and
  `lower_central_series`.
- New: `ls.is_isomorphic(g, h)` answers yes, no, or `None` when the invariants
  do not decide. `ls.isomorphism(g, h)` gives an explicit map between two
  semisimple algebras that are split over `Q`.
- New module `anyalgebra.representations`: the matrices of any irreducible
  representation of moderate size, invariant tensors such as the cubic form
  of the 27 of `E6`, Chevalley bases, and `split_algebra(name)` up to `E8`.
- New module `anyalgebra.real_forms`: every real form of a simple type with
  its Vogan and Satake diagram, restricted roots, rational structure
  constants, and the reality of its representations.
- `ab.explore(T).real_form(name)` now answers for every noncompact real form
  of every simple type. Before, only the forms of `E8` were covered. The new
  calculation reproduces the published `E8` tables.
- Branching to a subalgebra of equal rank whose roots are roots of the larger
  algebra no longer writes out the weights. The 146,325,270-dimensional
  representation of `E8` branches to `D8` in under a second.
- The README names the copyright holder.
- Added the Zenodo DOI, 10.5281/zenodo.25565562 for all versions, to the
  README and `CITATION.cff`, with a section on how to cite AnyAlgebra.

## 0.1.12 - 2026-12-23

- This release is about speed; every result stays exact. In a comparison
  with 0.1.11, more than 19,000 results agreed exactly. Products in the
  built-in algebras were roughly 10 to 25 times faster, and a set of `E6`
  characters, tensor products and powers took 0.04 seconds instead of 11.
- Reduced repeated work in signed polynomial products, Walsh transforms,
  rational matrices, sparse operator actions, octonion tensor products and
  Albert arithmetic. The ordinary by split octonion tensor formula now
  uses 2,840 additions and subtractions, down from 3,512, with the same
  840 scalar products.
- Added shared diagonal products for standard Cayley–Dickson multiplication
  from dimension 16, bounded packing for cyclic and polynomial products,
  and exact recurrences for left-nested powers.
- Made irreducible multiplicities the working representation for symmetric
  and exterior powers. Reused integer root data in characters and branching.
- Reduced repeated work in algebra reports, identity checks, exact solves,
  matrix closure, Lie trace forms and matrix products. Added a Jacobi
  certificate with separate direct and inferred coverage.
- Indexed rule closure, streamed finite permutations, grouped congruence
  checks, and reused verified atlas views when the inputs remain unchanged.
- Made automatic exact multiplication the default for algebra elements
  and the built-in integer and rational multilinear operations.
  `A.multiplication()` returns a callable product with formula inspection,
  operation counts, exact verification and an independent reference method.
- Reduced repeated work in matrix products, Lie brackets, sparse operators,
  commutators, polynomial coordinates and trace forms. Integer matrices
  now support multiplication and scaling directly over `ZZ()`.
- Added a table-free standard Cayley–Dickson product, exact dense
  univariate polynomial convolution and specialized Clifford and Albert
  products. Tensor and doubling constructors now build their tables from
  nonzero cells.
- Corrected the README and status page, which still called v0.1.11 untagged.
- Set the version to `0.1.12`.

## 0.1.11 - 2026-12-22

- Completed the maximal connected reductive subalgebra catalog for every
  exceptional complex Lie algebra, including the three distinct maximal
  `A1` embeddings of `E8`, with stable identifiers and dimension- and
  index-checked adjoint branchings.
- Added `ab.explore(T)` for a readable maximal-subalgebra tree, deterministic
  one-path selection, bounded all-path search, path diagrams, endpoint
  branching, and comparison of results along different chains. Its output
  reports whether the relevant catalog is complete or partial.
- Extended the classical automatic catalog with linear tensor-product
  embeddings, odd-orthogonal direct sums, parameterized symmetric-square,
  exterior-square, orthogonal-tensor, symplectic-tensor, and mixed
  orthogonal-symplectic families. Added the abnormal simple irreducible cases
  needed to reproduce the published catalog through ambient rank fifteen,
  including the `E8 > D8 > B4` spin path. General Weyl-dimension enumeration
  above rank fifteen remains an explicit partial boundary.
- Made explorer coverage machine-readable and explicit about the independent
  real-form, disconnected-group, and finite-subgroup projects.
- Added `explore(T).real_form(name)` with complete compatibility rows for the
  compact, split, and `E8(-24)` forms of E8, compact-form generation for other
  simple sources, target-form filtering, explicit negative rows, and honest
  unresolved status outside the source-locked tables.
- Added a portable ASCII display style by default, with optional Unicode box
  drawing, so branching trees print in an ordinary Windows terminal.
- Prepared the first package-index release: `python -m pip install anyalgebra`.
  Pushing a version tag now builds the package once, creates the GitHub
  release (which Zenodo archives with a DOI) and uploads the same files to
  PyPI by trusted publishing. Added authors, keywords, classifiers and links
  to the package metadata, and the PyPI description now links back to
  GitHub for every relative link and image in the README.
- Added a documentation website, built with MkDocs and published to GitHub
  Pages by a new workflow, with generated reference pages for the
  convenience layer, weights, branching and Lie structure modules.
- Added `anyalgebra.representation_evidence`: `certify_branching`,
  `certify_tensor` and `certify_identification` return the usual result
  together with a JSON evidence record (the statement, direct exact checks,
  and a sealed receipt), and `replay(record)` recomputes and rechecks it.
  Existing return types are unchanged.
- Added five notebooks, stored with their outputs and runnable in Google
  Colab: octonions, your own structure, identifying a Lie algebra,
  representations of E6, and a chain of subalgebras to the Standard Model.
  A test re-runs them and compares every printed output.
- Research milestones are now named `R1`, `R2`, ... instead of `v0.2`,
  `v0.3`, ..., so they cannot be mistaken for package versions. The README
  states the versioning policy: `0.1.x` patches add features and fixes,
  `0.2.0` follows once `anyalgebra.easy` and the family modules are declared
  stable, and after that only a minor release may break working code.
- Moved the four longest explorer checks (about 70 seconds) to the slow lane.
- Smoothed the rough edges found while writing the notebooks:
  - Added `al.from_algebra(A)`, which reads a table typed with
    `aa.algebra` as a Lie bracket (or, with `bracket="commutator"`, takes
    the commutators of an associative algebra). Antisymmetry and the Jacobi
    identity are checked, and a failure names the basis elements;
    `g.jacobi_failure()` returns the first failing triple.
  - `aa.algebra` now fills in the products `1*x = x*1 = x` of its declared
    unit (`"1"` by default) that the table leaves out, so the report no
    longer says `unit absent` for such a table. A table that gives a product
    of the unit differently is an error with code `unit`; pass `unit=None`
    when a label `"1"` is not meant as the unit.
  - Added `anyalgebra.census.magmas`: `classify_magmas(n, "associative",
    ...)` runs a complete census of binary tables from law names in one
    call, `orbit.magma()` turns a canonical representative back into an
    `aa.magma`, and `outputs(m)`, `from_outputs(table)` and
    `isomorphism(m1, m2)` move tables between the two. Added the
    `CensusConstraint.associative()` helper, and canonical orbits and their
    members now print their tables instead of an object address.
  - Roots and weights print readably, as `(1, 3/2)` rather than tuples of
    `Fraction(...)`: they are returned as `al.RationalVector`, a tuple
    subclass that compares and hashes like the plain tuple. This covers the
    roots of `ls.root_decomposition`, the weights returned by `aw.LieType`
    (characters, tensor products, orbits, duals) and
    `Embedding.project` and `Embedding.index`.
  - **Changed:** along a chain of embeddings the `U1` charges are now listed
    oldest first: after `E6 > D5+U1 > A4+U1+U1` the first charge is the one
    inside `E6`. They used to be newest first, which was undocumented.
    Code that picks a charge by position, such as a hypercharge projection
    row, must move that entry; the branchings themselves are unchanged.
  - `explore(T).compare` takes `charges="basis"` to group routes whose
    branchings agree after a change of the `U1` basis, and `charges="drop"`
    to compare only the semisimple part. The 41 routes from `E6` to
    `A2+A1+U1+U1+U1` give 35 branchings as written but 2 up to a change of
    basis, related by the conjugation of `A2`.
    `ab.same_up_to_charge_basis` is the exact test.
  - A composite built with `Embedding.then` is labelled by its types, such
    as `E6 > D5+U1 > A4+U1+U1`, like a path found by the explorer, instead
    of carrying `(node 0)` from its first step. `Embedding.types` lists them.
  - The explorer's coverage footer says "Not covered here:" instead of
    "Separate projects:", and names noncompact real forms without a
    certified table instead of a particular exceptional type.
  - Building `sl(3,O)` exactly takes about 4 seconds instead of 35 to 45,
    and identifying it about 3 seconds instead of 6, on the development
    machine: the Lie closure multiplies sparse matrices and keeps the commutators it computes
    instead of computing them twice, the action on 3-by-3 Hermitian
    octonionic matrices uses the cached structure constants, and the Killing
    form is computed once from the nonzero structure constants. The
    structure constants are identical to those computed before.
  - The notebooks use these routes, and notebook 03 now identifies
    `sl(3,O)` instead of skipping it.

## 0.1.10 - 2026-10-10

- Colored the README figures by the Fano plane: `e1`, `e2`, `e3` red, green
  and blue, their complements `e6`, `e5`, `e4` cyan, magenta and yellow, and
  `e7` pink.
- Added `anyalgebra.weights` (v0.1.10): weights, characters by
  Freudenthal's formula, tensor products, symmetric and exterior powers,
  reality, Dynkin index, and the global questions: centre, congruency
  classes and the fundamental group of the group that acts faithfully on
  given representations.
- Added `anyalgebra.branching`: projection matrices derived from Dynkin
  diagrams, from a representation, from foldings, and from explicit
  elements of a Lie algebra; branching rules; maximal subalgebras; chains;
  and regular subalgebras by type. Added `ls.maximal_compact`,
  `ls.subalgebra` and a required torus for `ls.root_decomposition`.

## 0.1.9 - 2026-10-10

- Reworded the License section of the README: academic and research use is
  free without a request, with a table of what each kind of use requires.
- Colored `e1`, `e2`, `e3` red, green and blue in the README figures.
- Added `anyalgebra.lie_structure` (v0.1.9): Cartan subalgebras of any
  Lie algebra, the radical, root decompositions over the Gaussian
  rationals, Cartan matrices from root strings, recognition of every
  Cartan type, Chevalley generators, and the real form of each simple
  ideal from its Killing signature. `ls.identify(g)` names an algebra
  from its structure constants, for example `sl(3, O)` as `e6(-26)`.
- Second round of the family modules (v0.1.9). Clifford: primitive
  idempotents, minimal left ideals, the division ring of a signature, real
  spinor and Majorana representations. Gamma matrices: dense complex
  matrices, the change between Weyl and Dirac bases, and vectors as slashed
  matrices. Lie: the Cayley transform and exact rotations and boosts.
  Jordan: reports and a proof table. Matrix Lie: multiplication algebras
  and `so(n, A)`. Tensor products of three factors with factor-wise
  conjugations. The exact Killing signatures of `su(3, O)` and `sl(3, O)`
  are now tested.

## 0.1.8 - 2026-10-10

- Licensed the repository under `AGPL-3.0-only` and documented the option to
  request separately negotiated proprietary terms.
- Restored strict MyPy compatibility with the current development toolchain by
  removing two casts that are now inferred as redundant.
- Prepared the repository for public visibility. Internal process records
  (`.agents/`), unpublished research notes and manuscripts (`docs/research/`),
  and rendered PDFs are no longer tracked. Tests that audit those records
  carry the `internal_records` marker and skip with an explicit reason when
  the records are absent.
- Rewrote the README around installation and a first calculation, added
  `CITATION.cff`, removed the CI steps that required the internal records, and
  raised the CI job time limits to fit the neutral suite.
- Made two coverage tests independent of how the interpreter checks runtime
  protocols. Before Python 3.12 that check reads each protocol property, so
  the tests failed on Python 3.11 although the library behaved correctly.
- Corrected the README command for the atlas example, which needs an output
  folder, and separated the status-page checks that run in any checkout from
  the two that read maintainer records.
- Added the convenience layer `anyalgebra.easy` (v0.1.1): basis symbols by
  unpacking, attribute, index, or injection; the operators `*`, `+`, `-`, `/`
  and `**` on elements; four print forms (sum, vector, sparse, LaTeX) chosen
  per call, block, handle, or session, with a registry for more; multiplication
  tables and one-call reports. It wraps the kernel and changes nothing in it.
  `Matrix` gained `subtract`, `negate`, `scale`, and the operators `+`, `-`
  and `@`. The README first calculation uses the layer.
- Added `anyalgebra.composition` (v0.1.2): the Cayley--Dickson doubling with
  the division and split chains through the sedenions, sign involutions,
  norms, inverses and division, tensor products with factor-wise
  conjugations, and exact tests for commutativity, associativity,
  alternativity, the composition law, involutions, and automorphisms.
- Set the package version to `0.1.8` and tagged the source `v0.1.8`. The
  0.1.0 milestone was never tagged.
- Completed the interface work (v0.1.8, second part). `aa.structure` builds
  finite structures with several sets and operations of any arity, with
  laws written as functions. `A.generic()` gives an element symbolic
  coordinates, and `A.identity(name, law)` decides an identity for every
  element at once, using the new exact `anyalgebra.polynomials`. Added
  `aa.compare` for fingerprints side by side, ruled tables, an HTML form
  and notebook display, `aa.explain` and a readable `str()` for kernel law
  validation reports, and two more generated figures: the Fano plane and a
  notebook cell. The code blocks of the three API guides now run in the
  tests.
- Reworked the interface and the README (v0.1.8, first part). The README is
  now a short course: what an algebraic structure is, a built-in algebra, an
  algebra from a table, a structure from any set and function, and the
  default set, with a wordmark, badges and a figure generated from the
  package's own octonion table. Every README code block runs in the tests
  and its output is compared with the text shown. Added `aa.magma` with
  sentence-style law checks, `aa.catalog()`, the `pretty` and `wolfram`
  print forms, and a readable `str()` for kernel elements and scalars.
- Added five family modules (v0.1.3 to v0.1.7), each checked exactly against
  textbook statements: `anyalgebra.matrices` (matrices over any algebra with
  ordered products, conjugations and Hermitian bases), `anyalgebra.lie`
  (classical Lie algebras, structure constants from matrices, Killing-form
  inertia, root systems and Weyl dimensions for types A to G),
  `anyalgebra.clifford` (Clifford and Grassmann algebras, the three
  involutions, and exact gamma matrices for any signature),
  `anyalgebra.jordan` (Hermitian Jordan algebras, the Freudenthal product
  and cubic norm, tensor-Jordan carriers) and `anyalgebra.matrix_lie`
  (`su(n, A)` and `sl(n, A)` over the composition algebras).
- Gave every legacy symbol that the v0.0 parity ledger defers a current owner.
  `docs/legacy/deferred-ownership.json` assigns the 304 deferred symbols to
  eleven work packages without release labels, and a test fails when a symbol
  has no owner or two. The release labels in the frozen ledger had gone stale.
- Repaired the legacy AlgMul lane, which CI does not run. One of its test files
  is hash-bound as evidence and had lost a redundant cast, so 23 tests failed;
  the evidence registry is bound to the current file again. In a fresh
  checkout the lane failed for two more reasons, both fixed: the captured
  runtime receipt was stored with converted line endings, which broke its
  pinned hash, and tests that read maintainer records failed instead of
  skipping.

### Experimental namespace review

An adversarial review checked the exact claims of `anyalgebra.experimental`
against independent computations and fixed the defects it found.

- Replaced the numerical exponential with one norm-scaled routine,
  `exact_linear.scaled_taylor_action`. The previous series returned wrong
  values without warning for large parameters (for example a rotation by 40)
  and was not linear in the vector at small scales. `one_parameter_action`
  now uses it.
- Added exact checks for tables of structure constants to
  `exact_linear`: the Jacobi identity on every basis triple, trace forms,
  inertia of a symmetric form, and modular rank.
- Hardened validation: operator entries are stored as exact fractions even
  when given as equal integers, non-finite coordinates are rejected, and the
  Albert derivation-dimension certificate requires a real prime and verifies
  its upper bound.
- The Baker--Campbell--Hausdorff evaluator now takes its coefficients from the
  exact Hall-basis derivation instead of repeating them.
- Attributed the 2-by-2 magic-square entries to their sources case by case.
- Made the exact computations faster without changing results: operator
  hashes are cached and operators are canonicalised once.
- Split continuous integration into a fast lane and a full lane. Tests marked
  `slow` run only in the full lane. Subprocess tests use one generous hang
  guard instead of per-test time budgets.
- Constructions of exceptional Lie algebras built on these tools are
  maintained privately until they are published.

## 0.1.0 - locally complete source milestone (2026-08-16)

Implemented the bounded `NEW-01` finite nonassociative-algebra census and
fingerprint atlas. V01-060 passed the final readiness and milestone-closure
gate. No Git tag or package-index publication is claimed.

- Added exact arbitrary-arity sparse multilinear evaluation with explicit
  operation, parent, ordered-basis, and coercion checks.
- Added immutable content-addressed census specifications, exhaustive reference
  enumeration, sound local pruning, exact orbit classification, canonical
  labels, and constructive positive, exhaustive negative, invariant-negative,
  and bounded-inconclusive isomorphism outcomes.
- Added complete or explicitly bounded finite laws, element profiles, nuclei,
  centers, substructures, congruences, module-backed ideals and derivations,
  rejection fingerprints, and uniform evidence-role records.
- Added pinned `H`, `Hs`, `O`, and `Os` controls for conjugation, norms,
  associativity or alternativity, Moufang identities, derivations, split
  isotropy, zero divisors, idempotents, and exact basis transport.
- Added an atomic content-addressed atlas format, strict loader, deterministic
  queries, evidence replay, command-line workflow, and executable manual.
- Exhausted the declared order-three binary commutative corpus: 19,683 raw
  tables, 729 accepted labeled tables, and 129 certified relabeling orbits.
- Added deterministic property, mutation, resource-bound, hostile-input,
  traceability, artifact, and cross-install reproduction gates.

The final post-close neutral selection contains 2,423 tests: 2,421 passed with
two platform-conditional symlink skips and 302 external-evidence tests
deselected. The coverage-instrumented V01-056 run passed 2,392 tests. Coverage is
20,320/21,093 statements and 6,529/7,052 branches. Ruff lint and formatting pass
over 314 files. Strict MyPy passes over 277 files.

Temporary 0.1.0 wheel and sdist candidates built, inspected, and clean-installed
without runtime dependencies or optional mathematics imports. Both reproduced
the same 862-object, 129-representative atlas tree and query results. These
artifacts were not retained, signed, tagged, or published.

The separate AlgMul lane remains fail-closed because the active external source
does not match its historical receipt: 265 tests pass, 36 source-bound tests
fail, and one licensed-Wolfram replay skips. No v0.1 result establishes general
classification, literal AlgMul parity, or a mathematical or scientific claim
outside the declared corpus.

## 0.0.1 - 2026-08-05

Coverage-hardening patch milestone, completed and locally verified.

Distribution note: the source and current UV editable-install metadata report
0.0.1. No retained 0.0.1 release archive, Git tag, or package-index publication
is claimed by this changelog entry.

Current-tree note: post-milestone experimental Albert-algebra and compact-F4
files were present during the 2026-08-12 audit, and further experimental
research modules were added later. These files remain outside the stable root
API and closed 60-file coverage record. On 2026-08-15 the neutral current-tree selection reported 1,745 passed
and 302 legacy tests deselected. The exceptional selection passed 111 focused
tests. Ruff format and lint pass for 220 scoped `src`, `tests`, `examples`, and
`tools` files; strict MyPy passes across 188 package/test files and 23 example
files.

After that clean run, an external Mathematica 12.0 save changed the linked
parent-folder `AlgMul.wl` from its pinned receipt. A deliberately unfiltered
rerun failed 33 legacy source-binding checks for that reason; the AnyAlgebra
implementation and 111-test exceptional selection did not regress. Neutral CI
now path-marks and deselects the complete legacy lane instead of depending on
individual marker coverage.

- Added meaningful boundary and failure-path tests across the neutral core,
  generalized structures, presentations, linear algebra, validation, evidence,
  backends, and legacy capture layers.
- Fixed malformed semantic-report input handling and removed defensive checks
  proven unreachable behind validated immutable constructors.
- Added an exact canonical-source coverage gate that excludes temporary package
  copies and requires every source statement and branch to be covered.
- Reached 100 percent statement and branch coverage over all 60 canonical
  `src/anyalgebra` files.

This patch increases execution-path evidence only. It does not claim literal
AlgMul behavioral parity, prove mathematical correctness, add specialized
algebra APIs, or establish any scientific result.

## 0.0.0 - 2026-07-25

Initial neutral AnyAlgebra foundation release.

- Exact `ZZ` and `QQ` domains, immutable parents and elements, explicit
  coercions, arbitrary many-sorted structures, partial operations, finite
  multilinear structures, conversions, exact recovery, bounded validation,
  fingerprints, safe records, receipts, replay, and a reference backend.
- Executable, bounded infrastructure examples and clean-install artifact
  verification.
- Static/evaluated AlgMul capture and v0.0-owned disposition coverage,
  including the missing `MakeProperty` factory and 128 intended names.

This is not a declaration of correctness for AlgMul, a specialized Lie,
Clifford, Jordan, exceptional, geometry, or physics API, or any scientific or
portfolio-project result. Licensed Wolfram live replay remains an opt-in
maintainer check.
