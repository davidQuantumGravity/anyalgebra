# Composition algebras and involutions: `anyalgebra.composition`

Status: implemented in the v0.1.2 patch. It owns the work package
`wp.composition-operations` of the [parity contract](../legacy/algmul-parity.md).

```python
import anyalgebra.composition as ca

O, S = ca.octonions(), ca.sedenions()
print(ca.is_alternative(O), ca.is_composition(O))   # True True
print(ca.is_alternative(S), ca.is_composition(S))   # False False
```

Algebra constructors return handles of the [convenience layer](easy.md).
Their elements multiply with `*` and print in every form.

## The doubling chain

`ca.cayley_dickson(A, gamma=-1, name=...)` doubles an algebra with involution:

```text
(a, b)(c, d) = (a c + gamma d* b,  d a + b c*)        (a, b)* = (a*, -b)
```

The new basis is the old one followed by the old one times a new unit `l`
with `l*l = gamma`, labeled `1, e1, e2, ...`.

| Call | Algebra | Dimension | Commutative | Associative | Alternative | Composition |
|---|---|---:|---|---|---|---|
| `ca.reals()` | R | 1 | yes | yes | yes | yes |
| `ca.complexes()`, `ca.split_complexes()` | C, Cs | 2 | yes | yes | yes | yes |
| `ca.quaternions()`, `ca.split_quaternions()` | H, Hs | 4 | no | yes | yes | yes |
| `ca.octonions()`, `ca.split_octonions()` | O, Os | 8 | no | no | yes | yes |
| `ca.sedenions()` | S | 16 | no | no | no | no |

The table is not asserted by the constructors. The tests compute each entry
exactly and compare it with the textbook statement. They also check that the
division forms have a positive norm on every basis element, that each split
form has signature half and half with an isotropic element, that the
derivation algebras of H and O have dimensions 3 and 14, and that the
sedenions contain zero divisors.

The ordinary quaternion and octonion products agree by index with the
pinned fixtures in `anyalgebra.easy`. The two split-octonion conventions
differ by signs on coordinates 5, 6 and 7. Keep one convention within a
calculation. The [multiplication method](easy.md#exact-multiplication)
checks these tables separately.

For an octonion product, the output index of each basis pair is the
bitwise XOR of the input indices. Its sign also depends on the pair.
The dense transform uses eight Walsh–Hadamard products with input and
output signs, then corrects each disagreeing cell with twice its signed
contribution. The ordinary table needs 22 corrections and the split table
needs 20. For background see [Cariow and Cariowa on Walsh transforms](https://pubmed.ncbi.nlm.nih.gov/34739385/)
and [Cariow, Cariowa and Kubsik on split octonions](https://arxiv.org/abs/1503.01058).

### Standard tower without a table

When only a product is needed, `ca.cayley_dickson_product(x, y)` accepts two
coordinate sequences of equal power-of-two length and returns a tuple of
fractions. Inputs must be integers or fractions in the standard basis
obtained by repeated doubling with `gamma=-1`.

```python
x = tuple(range(1, 17))
y = tuple(range(-16, 0))
assert ca.cayley_dickson_product(x, y) == (S(*x) * S(*y)).vector
```

From dimension 16 the dense rule keeps the alternating product in
transformed coordinates and shares each diagonal product across levels.
For `N = 2^k` it takes `N (9k - 13) / 4 + 6` variable products and
`O(N log N)` total scalar arithmetic operations. See the
[derivation and operation counts](../guides/tower-products.md).
With integer inputs the evaluator checks that every transformed output
is divisible by `N/4` before removing the common power of two. The
returned coordinates are still fractions. Integer bit costs, Python
allocations and table construction are separate. Sparse inputs and
inputs with excessive common-denominator growth can use direct signed
basis products. For other doubling parameters use algebra handles.

## Involutions, norms, and division

An involution is one sign per basis element. That covers the standard
conjugation of every algebra above and the factor-wise conjugations of
tensor products. A general matrix involution is not part of this patch.

| Call | Meaning |
|---|---|
| `x.conj()`, `x.norm()`, `x.inv()` | conjugate, quadratic norm, inverse |
| `ca.conjugate(x, signs)` | apply any sign involution |
| `ca.inner(x, y)` | the symmetric form `(x y* + y x*) / 2` |
| `ca.left_divide(a, b)`, `ca.right_divide(b, a)` | solve `a x = b` and `x a = b` |
| `ca.is_involution(A, signs=None)` | exact test of `(x y)* = y* x*` |
| `ca.is_automorphism(A, images)` | exact test that basis images define an automorphism |
| `ca.is_commutative`, `ca.is_associative`, `ca.is_alternative`, `ca.is_composition` | exact law tests |

Each test is exact: the law is multilinear or is replaced by its
linearization, and the basis grid then decides it over the rationals.

## Tensor products

`ca.tensor(A, B)` is the tensor product with factor-wise multiplication. The
basis runs with the right factor fastest. Labels read `a.b` with unit factors
left out, and where the factors share a label the right factor's `e1, e2, ...`
become `f1, f2, ...`.

```python
C, H = ca.complexes(), ca.quaternions()
CH = ca.tensor(C, H)
print(CH.labels)      # ('1', 'f1', 'f2', 'f3', 'e1', 'e1.f1', 'e1.f2', 'e1.f3')
first = ca.factor_conjugation(C, H, first=True)
print(ca.is_involution(CH, first), ca.is_involution(CH))   # False True
```

The declared conjugation of a tensor product conjugates both factors.
`ca.factor_conjugation(A, B, first=..., second=...)` gives the one-sided
ones. Conjugating a commutative factor alone is an automorphism, so it is an
anti-automorphism only together with the other factor's conjugation; the test
above shows this for `C tensor H`.

The tensor product applies each factor's linear transforms along its own
axis. For ordinary tensor split octonions this takes `30 * 28 = 840`
scalar products.

## Coming from AlgMul

| AlgMul | Here |
|---|---|
| `CConj`, `HConj`, `OConj`, `Conj` | `x.conj()` |
| `TConj1`, `TConj2`, `TConjAll`, `CHConj`, `COConj`, `HOConj` | `ca.conjugate(x, ca.factor_conjugation(A, B, ...))` |
| `Norm2`, `Mag` | `x.norm()` (the squared magnitude; no square root is taken) |
| `Inv`, `DvdL`, `DvdR` | `x.inv()`, `ca.left_divide`, `ca.right_divide` |
| `InnerProd` | `ca.inner(x, y)` |
| `TMul`, `MakeTMul` | `ca.tensor(A, B)` and `*` |
| `IsAutomorphism` | `ca.is_automorphism(A, images)` |
| `G2Der` | `O.report()` for the dimension; `derivation_algebra` for the derivations |

Not covered yet: three-factor conjugations such as `CHOConj` as named calls
(nest `ca.tensor`), the left and right conjugate-norm variants
(`LConjNorm2`, `RConjNorm2`, ...), and normalization by a square root, which
is not rational.
