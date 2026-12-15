# Complex branching explorer

Status: implemented in v0.1.11.

## Goal

Let a Python user inspect maximal connected reductive subalgebras of a
finite-dimensional complex simple Lie algebra, branch representations along one
chosen chain or every catalogued chain, and see exactly what the catalog does
and does not claim to cover.

## Public behavior

1. `maximal_subalgebras(T)` returns distinct catalogued embeddings, including
   distinct conjugacy classes when the target type is the same.
2. The exceptional catalog contains every maximal connected reductive
   embedding recorded for `G2`, `F4`, `E6`, `E7`, and `E8`.  Each special
   embedding has a stable identifier and, where needed, a conjugacy label.
3. The classical catalog includes regular and Levi embeddings, defining-form
   embeddings, tensor-product embeddings, odd-orthogonal direct sums, and the
   parameterized square and form-tensor families and the abnormal
   rank-fifteen benchmark specified in
   `classical-irreducible-embeddings.md`. Other special irreducible embeddings
   remain constructible through `via_representation`; catalog status must not
   silently call the remaining Weyl-dimension search complete.
4. `explore(T)` returns an explorer with:
   - `maximal()` for one-step choices;
   - `paths(target, max_steps=..., mode="all" | "first")`;
   - `path(target, index=...)` for one deliberate choice;
   - `tree(max_depth=..., style="ascii" | "unicode")` for a readable
     hierarchy with a Windows-terminal-safe default;
   - `show_paths(...)` for numbered paths and optional branchings;
   - `compare(...)` for grouping equal and different endpoint branchings.
5. Every path retains its individual steps and stable path identifier.  Two
   different paths are not discarded just because their composite projection
   is equal.
6. Coverage output separately identifies partial catalog families, the
   source-locked real-form compatibility layer, real representation reality
   structures, disconnected groups, and finite subgroups.
7. Search is deterministic, bounded by `max_steps`, and fails with a typed
   `EasyError` for an unknown mode, an unreachable target, or an invalid path
   index.

## Acceptance criteria

- The `E8` one-step catalog contains `D8`, `A8`, `A4+A4`, `E6+A2`,
  `E7+A1`, `F4+G2`, `A2+A1`, `B2`, and three distinct maximal `A1`
  embeddings.
- The `E8` adjoint branches dimension-preservingly through every entry; the
  three `A1` entries have Dynkin indices 1240, 760, and 520.
- The exceptional catalog produces the published adjoint restrictions used as
  regression controls.
- An explorer can show one path and all paths to the same target without
  changing the underlying branching result.
- Output identifies path number, intermediate types, embedding identifiers,
  endpoint branching, and catalog coverage.
- Existing `Embedding`, `chains`, `regular`, `via_representation`, and
  `from_subalgebra` calls remain compatible.

## Boundaries

This feature computes characters for complex Lie algebras and connected
reductive subalgebras. The companion real-form compatibility contract records
which real embeddings exist for all E8 forms, but does not turn a complex
character decomposition into irreducible real modules. Disconnected and
finite subgroups and unbounded performance for very large representations are
separate contracts. The explorer must state these boundaries rather than
implying them away.
