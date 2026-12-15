# Replayable evidence for branching rules and identifications

Status: implemented in `anyalgebra.representation_evidence` (after 0.1.11).

## Goal

A branching rule, tensor-product decomposition, or identification quoted in a
paper should come with a record that anyone can replay and check with nothing
but the record and this package. The record reuses the general evidence model
([evidence model](../evidence/evidence-model.md), ADR-0006) and the canonical
JSON rules of ADR-0007. It is opt-in: `Embedding.branch`, `LieType.tensor`,
and `identify` keep their plain return values.

## Public behavior

- `rev.certify_branching(embedding_or_path, highest)`,
  `rev.certify_tensor(type, first, second)`, and
  `rev.certify_identification(algebra)` return `Certified(value, evidence)`.
  `value` is exactly what the plain call returns. If a check fails, no record
  is made and the error names the check.
- `evidence.to_record()` gives JSON-ready data; `rev.evidence_from_record`
  reads it back through an allow-list and never imports or runs code named by
  the data.
- `rev.replay(record)` returns `ok`, the rerun `checks`, plain-language
  `problems`, and the general `ReplayReport`. It reports problems; it does not
  raise them.

## What is recorded

Each record holds a statement and an E1 `ResultReceipt`. The statement has an
`input` with everything needed to recompute it and an `output` with everything
it claims. Exact rationals are written as text such as `-1/2` in lowest
terms, and weights in Dynkin labels in Bourbaki order, then one charge per
`U1`.

| Kind | Input | Output |
|---|---|---|
| branching | source and target types, projection matrix, highest weight, embedding identifier | target irreducibles with multiplicities, source dimension, embedding index of each simple target factor, source Dynkin index |
| tensor | type and two highest weights | irreducibles with multiplicities, dimension, Dynkin index |
| identification | dimension and every nonzero structure constant `c_ij^k` with `i < j` | the `identify` text, simple components, Cartan matrix, the Cartan subalgebra basis that was used, real or imaginary direction of each basis element, simple roots, number of roots, Killing signature |

The receipt's contract binds the hash of the input, the outcome
`constructed`, and the hash of the output, and lists the checks. The record
also names the receipt's own content address.

## What replay checks

1. The record has the expected shape, and the receipt is intact and is the one
   the record names.
2. The input and output hashes match the ones sealed in the receipt. An edited
   statement fails here with a message saying which half was edited.
3. The output is recomputed from the stored input and compared field by
   field. For an identification the stored Cartan subalgebra basis is reused,
   so the check does not depend on how the search chose it.
4. Each direct check is rerun:
   - branching: the Freudenthal weight count equals the Weyl dimension; the
     dimensions add up; the projected character equals the sum of the target
     characters, weight by weight; the invariant form of the source restricts
     to the Cartan subalgebra of each simple target factor as a positive
     multiple of its own form (integral for a simple source), with no cross
     terms; and, for a simple source, the Dynkin indices of the components
     add up to the embedding index times the index of the representation;
   - tensor: the weight counts, the dimension product, the dominant weights
     of the product of the two characters (enough, because both sides are
     Weyl invariant), and the Dynkin index rule
     `I(V x W) = dim W I(V) + dim V I(W)` for a simple type;
   - identification: the Jacobi identity on every basis triple, a
     nondegenerate Killing form, a commuting Cartan basis whose root spaces
     are one-dimensional and fill the algebra, the Chevalley relations
     `[e_i, f_j]`, `[h_i, e_j]`, `[h_i, f_j]` for the computed Cartan matrix,
     and agreement of the dimension and root count with the classified type.
5. A fresh receipt is made from the recomputation and compared with the
   stored one by `verify_replay`. A record made by other versions of these
   checks reports `stale` with the changed contract field.

## What is not proven

- The receipt is E1, as the evidence model requires for a single run. Replay
  is a recomputation with the same package, not an independent
  implementation, so it does not promote the record to E4.
- Receipts are not signatures. Anyone can make a consistent record for a
  false statement with private functions; replay catches it because it
  recomputes, not because the hashes match.
- A branching record shows the rule for the stored projection matrix. It does
  not show that the matrix belongs to a particular subalgebra, its conjugacy
  class, or a real form. The form check is a necessary condition only.
- An identification is checked for the stored structure constants as exact
  rationals. It says nothing about another basis or about how the constants
  were obtained.
- The checks share the Freudenthal multiplicities with the computation they
  check; the Weyl dimension, form, Dynkin index, and Chevalley checks are the
  parts computed by other formulas.
- A record must fit the ADR-0007 limits: at most 256 entries in a list,
  4,096 JSON values, and 1 MiB of canonical bytes. A decomposition into more
  than 256 distinct irreducibles is refused with a message rather than
  truncated. The structure constants of `E6` take about 31 kB; the cost of an
  identification grows quickly with dimension, because the Jacobi check
  visits every basis triple.
