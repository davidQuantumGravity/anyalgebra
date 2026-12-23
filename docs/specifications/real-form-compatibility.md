# Real-form compatibility for branching embeddings

Status: E8 compatibility implemented in v0.1.11 from published tables;
computed for every other simple source since v0.1.13.

## Goal

Let a researcher start from a named real form, inspect which real subalgebras
realize each catalogued complex maximal embedding, distinguish a proved
negative result from missing local data, and reuse the exact complex branching
without pretending that it determines a real representation structure.

## Public behavior

1. `ab.explore(T).real_form(name)` validates that `name` is a real form of the
   simple complex source `T`.
2. `maximal()` returns the compatible one-step embeddings. Passing
   `include_incompatible=True` also returns certified negative or unresolved
   rows.
3. `compatibility(identifier)` preserves the complex embedding identifier and
   reports `compatible`, `incompatible`, or `unresolved`.
4. `target_forms` lists every certified target real form for that complex
   embedding. `maximal(target_form=...)` filters these rows case-insensitively.
5. `branch(highest)` delegates to the existing exact complex-character
   restriction. The result is not relabelled as a decomposition into real,
   complex, or quaternionic irreducible modules.
6. Coverage is complete for all eleven catalogued maximal complex embeddings
   in each of `e8`, `e8(8)`, and `e8(-24)`. In the two noncompact forms the
   rows reproduce de Graaf--Marrani Tables 133 and 134. An omitted E8 row is
   therefore reported as incompatible.
7. For a compact simple source, every catalogued complex embedding has the
   corresponding compact target real form.
8. For every other noncompact source the rows are computed by
   `anyalgebra.real_forms.embedding_forms`. A row is `unresolved` only when a
   restriction has repeated summands and the method does not apply.

## Method for computed rows

A real subalgebra of `g0` that complexifies to `h` in `g` corresponds to an
involution of `g` that preserves `h`. The involutions of `h` are listed up to
conjugacy: a diagram symmetry, possibly an exchange of isomorphic factors, and
a painted node for each factor that is kept.

- For a classical `g`, the embedding is a representation `V` of `h`. The
  square of the involution on the summands of `V`, or the symmetry of the form
  it defines, selects the family of real forms, and its trace the signature.
- For an exceptional `g`, involutions inner on `h` are elements of order two
  of its torus, all of which are listed. The others must permute the summands
  of the complement of `h` and square to one on each summand they fix; the
  character of `g0` follows from twisted traces.

The step from an involution of `h` to one of an exceptional `g` checks the
conditions above and that the resulting character belongs to a real form. It
does not write the extended involution down. The comparison with the published
E8 tables, which cover both cases, and with known symmetric subalgebras is the
evidence that these conditions suffice.

## Acceptance criteria

- E8(8) has a compatible row for every catalogued E8 complex embedding.
- E8(-24) exposes the two D8 forms, two A8 forms, four E6+A2 forms, three
  E7+A1 forms, two A4+A4 forms, one A2+A1 form, and three F4+G2 forms.
- E8(-24) marks B2 and the three maximal A1 classes incompatible rather than
  silently omitting them.
- Compact E8 maps every complex target to its compact real form.
- The computed rows equal the stored rows for E8(8) and E8(-24).
- Invalid ambient real forms and unknown embedding identifiers fail with a
  typed `EasyError`.
- The complex branching returned through a compatible row is exactly the
  existing embedding branching.

## Mathematical boundary

A real form of an embedding means real Lie algebras
`a subset g` whose complexifications give the selected complex embedding.
Compatibility is an existence claim. It does not count conjugacy classes
inside the real group or construct the embedded real basis. It also does not enumerate real-maximal
subalgebras whose complexification is not a maximal complex subalgebra.

## Source

W. A. de Graaf and A. Marrani, *Real forms of embeddings of maximal reductive
subalgebras of the complex simple Lie algebras of rank up to 8*, Journal of
Physics A 53 (2020) 155203, DOI 10.1088/1751-8121/ab7c8c. The definition and
scope are stated in Section 1; the E8(8) and E8(-24) data are Tables 133 and
134.

