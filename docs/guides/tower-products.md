# Exact Cayley–Dickson products

For dense standard coordinates of length `n = 2^k` with `n ≥ 16`, AnyAlgebra
uses **`n(9k − 13)/4 + 6` products of input-dependent scalars**.
The fused evaluation uses a linear number of live scalar slots and
`O(n log n)` scalar operations. These are arithmetic counts. The time to
multiply integers depends on their bit lengths.

Use [the coordinate API](../api/composition.md#standard-tower-without-a-table)
when the multiplication table itself would be too large. Algebra handles
use the same formula after identifying the doubling convention from the
coefficients. The formula assumes a standard basis and every doubling
parameter equal to −1. Sparse inputs can use signed basis pairs directly.

| Coordinates | Products | Additions and subtractions |
|---:|---:|---:|
| 4 | 8 | 28 |
| 8 | 30 | 94 |
| 16 | 98 | 471 |
| 32 | 262 | 1,361 |
| 64 | 662 | 3,597 |
| 128 | 1,606 | 8,981 |
| 256 | 3,782 | 21,573 |
| 1,024 | 19,718 | 115,365 |

Four and eight coordinates have separate formulas. The counts exclude
multiplication by constants, signs and denominator handling. They are
upper bounds for the respective bilinear ranks.

## Start with the alternating product

The following derivation starts from the split alternating recursion
in [Lemley, sections 2 and 3](https://arxiv.org/abs/2609.11588v5).
Use `B_m` for the imaginary part of the product of imaginary inputs
in the all-split algebra of dimension `m`. Each input has `m − 1`
coordinates numbered from 1. Let `E_m` be diagonal with entry
`(−1)^popcount(j)`, where `popcount` counts the set bits in an index.

At dimension two, `B_2 = 0`. At a node of dimension `2m`, write the
inputs as `(u, a, s)` and `(v, b, t)`, with scalar middle entries.
The two smaller products give

```text
C₊ = B_m(u+s, v+t)          C₋ = B_m(u−s, v−t)

B_{2m} = (sb − at + (C₊ + C₋)/2,
          sᵀ E_m v − uᵀ E_m t,
          ub − av + (C₋ − C₊)/2).
```

## Keep the change of basis through every level

Set `F_2 = I` and define the larger transforms by

```text
F_{2m}(u,a,s) = (F_m(u+s), a, F_m(u−s)).
```

Write `l(j)` for the largest power of two dividing `j` and `J_m` for
the reversal `j ↦ m−j`. On indices with the same `l(j)`, the transform
is a symmetric Walsh matrix of size `m/(2 l(j))`. Its square is that
size times the identity. Therefore, with `D_m[j,j] = 2 l(j)/m`,

```text
F_m⁻¹ = F_m D_m                 F_m⁻ᵀ F_m⁻¹ = D_m
F_m E_m F_m⁻¹ = −J_m            F_m⁻ᵀ E_m F_m⁻¹ = −D_m J_m.
```

The reversal follows by induction. The two children in
`E_{2m} = diag(E_m, −1, −E_m)` have opposite signs, so taking sums
and differences interchanges them, and the middle changes sign.

Write `H_m(x,y) = F_m B_m(F_m⁻¹ x, F_m⁻¹ y)`. After the change of basis,
the inputs at a node are `(P,a,Q)` and `(V,b,W)`. Substitution into
the recursion gives

```text
upper  = bP − aV + H_m(Q,W)
lower  = H_m(P,V) − bQ + aW
middle = −sum_i l(i) (P_i W_{m−i} − Q_{m−i} V_i) / m.
```

Precompute the diagonal products `d_j = x_j y_j`. Each minor in these
three lines needs one additional product because

```text
x_j y_k − x_k y_j = (x_j + x_k)(y_k − y_j) + d_j − d_k.
```

The same diagonals work at every ancestor. Including the diagonals,
one real transformed alternating product costs

```text
R(2) = 1
R(2m) = 2 R(m) + 3(m−1) + 1
R(m) = (3/2) m log₂(m) − 2m + 2.
```

## Recover the standard signs and the scalar part

Write `n = 2h`. For the original operands `(x₀,u,a,s)` and `(y₀,v,b,t)`
introduce a formal imaginary unit `i` and a diagonal rotation
`Ω[j,j] = i^popcount(j)`. Each complex coordinate is a pair of integers
after clearing bounded denominators. This rotation only exchanges and
negates coordinates. For lengths 32 through 2,048, the implementation
reuses the coordinate indices. Exchanging the real and imaginary parts
before and after the rotation gives its inverse.

Define

```text
L = x₀ − i a       X = F_h Ω (u + i s)
R = y₀ + i b       Y = F_h Ω (v + i t).
```

In the doubling convention `(a,b)(c,d) = (ac − conj(d)b, da + b conj(c))`,
the scalar and middle coordinates are the dot product and signed area
terms. In the other two blocks conjugating the inverse rotation introduces
`Ω² = E_h`. Its transformed action is the negative reversal above.
With bars denoting formal complex conjugation this gives

```text
z₀ + i z_h        = conj(L) R − conj(X)ᵀ D_h Y
F_h Ω (z_u+i z_s) = R X + L Y − J_h conj(H_h(X,Y)).
```

For `X = P + i Q` and `Y = V + i W`, compute three real alternating
products on `(P,V)`, `(Q,W)` and `(P+Q,V+W)`. Their diagonals recover
every `X_j Y_j`. Four products at index zero supply both scalar products
`LR` and `conj(L) R`. At each remaining index, three real products give
`(X_j+L)(Y_j+R)`. Subtracting `X_j Y_j` and `LR` gives the symmetric
terms. One more product supplies the missing area through
`(P_j+Q_j)(V_j−W_j) − P_j V_j + Q_j W_j`.
The total is `3 R(h) + 4h = n(9k−13)/4 + 6`.

## Exact scaling and verification

The implementation keeps coordinate `j` of each transformed cross product
multiplied by `l(j)`. Corresponding indices `j`, `m+j` and `2m−j` share
that factor. At the middle, `l(m) = m` cancels the only division. The
weights commute with the Walsh transforms, so every output has a common
integer scale `h/2` before the final rational normalization. This also
makes the output transform linear on arbitrary integer arrays, as required
when a matrix dot product sums transformed products before decoding.

The fused evaluator computes minor products as needed, overwriting the
two child answers after reading both. Matrix and tensor operations may
instead materialize the linear forms. On an algebra handle,
[`A.multiplication().verify()`](../api/easy.md#exact-multiplication)
checks every ordered basis pair through both evaluation paths against
the declared table. Bilinearity then gives equality for arbitrary inputs
in that basis.
