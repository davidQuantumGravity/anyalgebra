# Classical irreducible embedding catalog

Status: implemented through the published rank-fifteen benchmark, with
parameterized families continuing beyond it, in v0.1.11.

## Goal

Make the low-rank special irreducible classical embeddings needed while
descending from an exceptional algebra discoverable without requiring users to
construct each projection matrix by hand.

## Public behavior

1. `maximal_subalgebras(T)` includes the tabulated special irreducible
   embeddings with a stable identifier of the form
   `SOURCE.irreducible.TARGET.HIGHEST`.
2. Every table entry is constructed by `via_representation`, so its projection
   is derived from the exact character of the stated target representation.
3. The defining representation of the source restricts to the stated
   irreducible target representation, and the source adjoint restriction
   preserves its exact dimension.
4. `explore(T)` includes these embeddings in trees and bounded path searches
   without any separate user action.
5. Symmetric-square, exterior-square, orthogonal-tensor,
   symplectic-tensor, and orthogonal-symplectic-tensor families are generated
   from their dimension formulas rather than stopped at a rank table.
6. Coverage output distinguishes the unbounded generated families, the
   tabulated abnormal entries through ambient rank fifteen, and the remaining
   general Weyl-dimension enumeration problem.

## Initial table

The first bounded slice records the special irreducible cases through source
rank eight that were absent from the automatic catalog:

- `A5 > A2` through highest weight `(2,0)`;
- `B7 > A3` through `(1,0,1)`;
- `C7 > C3` through `(0,0,1)` and `C8 > C2` through `(1,1)`;
- `D4 > A2` through `(1,1)` and `D5 > C2` through `(2,0)`;
- `D7 > C3`, `C2`, and `G2` through `(0,1,0)`, `(0,2)`, and `(0,1)`;
- `D8 > B4` through the spin highest weight `(0,0,0,1)`.

## Higher-rank extension

The abnormal simple irreducible table continues through ambient rank fifteen:

- `A9 > A2`, `A14 > A2` in two inequivalent classes, and `A15 > D5`;
- `B10 > B3,C3` and `B13 > A2,B3,C4`;
- `C10 > A5`;
- `D10 > A3`, `D12 > A4`, `D13 > F4`, and `D14 > D4`.

The square and form-tensor series are parameterized and therefore continue
beyond rank fifteen. Low-dimensional accidental isomorphisms are represented
by a canonical supported type, for example `B2` rather than the isomorphic
`C2` when it is used as `so(5)`.

## Acceptance criteria

- Every listed identifier occurs exactly once.
- Every defining restriction is the exact stated irreducible character.
- Every adjoint restriction has the source algebra dimension.
- `E8 > D8 > B4` is found as a two-step explorer path.
- Rank-nine through rank-fifteen abnormal entries reproduce the special
  targets in LieART 2.0 Table 6.3.
- Generated family controls above rank fifteen have exact defining
  restrictions.
- Existing representation-built embeddings and explorer calls remain
  compatible.

## Boundaries

This table concerns connected complex Lie algebras.  It does not infer a
compatible real form from a complex projection. Automatic Weyl-dimension
enumeration and Dynkin-exception filtering for isolated entries above ambient
rank fifteen, non-E8 noncompact real-form compatibility, disconnected groups,
and finite subgroups require separate evidence and remain explicitly partial.
The E8 real-form compatibility layer can filter a chain's first complex step;
it does not infer compatible real forms for later classical steps.

## Classification controls

The table was cross-checked against Dynkin's classification, the
rank-at-most-eight maximal-subgroup data used by SageMath's Weyl-character
branching implementation, and LieART 2.0's rank-fifteen benchmark. Those
sources select the cases; AnyAlgebra derives each actual projection from its
own exact character calculation and tests the result independently.

- [Dynkin, Semisimple subalgebras of semisimple Lie algebras](https://www.mathnet.ru/eng/mmo3)
- [SageMath branching rules source](https://github.com/sagemath/sage/blob/develop/src/sage/combinat/root_system/branching_rules.py)
- [LieART 2.0](https://arxiv.org/abs/1912.10969)
