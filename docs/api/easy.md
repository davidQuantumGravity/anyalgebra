# The convenience layer: `anyalgebra.easy`

The convenience layer wraps the kernel for everyday calculations.
`x.raw` is the kernel element and `A.structure` the kernel structure.

```python
import anyalgebra.easy as aa
```

## Algebras

| Call | Result |
|---|---|
| `aa.quaternions()`, `aa.split_quaternions()` | `H`, `Hs` in the pinned `algmul.*.v1` conventions |
| `aa.octonions()`, `aa.split_octonions()` | `O`, `Os` |
| `aa.algebra(labels, table, name="A", unit="1")` | an algebra from a table of basis products |
| `aa.wrap(structure)` | a handle on any binary kernel algebra |
| `aa.over_rationals(structure)` | the same kernel algebra with rational coefficients |

Every handle uses exact rational coefficients, so the center, nucleus,
derivation, and fingerprint solvers apply directly.

A table maps a pair of labels to a product: a label (`"z"`), a signed label
(`"-z"`), `0`, or a mapping from labels to coefficients. A pair that is left
out has product zero, except for the unit: when `unit` names a basis label
(`"1"` by default), the products `1*x = x*1 = x` that the table omits are
filled in, and a table that gives one of them differently is an error with
code `unit`. Pass `unit=None` when a label `"1"` is not meant as the unit.

```python
cross = aa.algebra(
    ("x", "y", "z"),
    {("x", "y"): "z", ("y", "x"): "-z", ("y", "z"): "x",
     ("z", "y"): "-x", ("z", "x"): "y", ("x", "z"): "-y"},
    name="cross", unit=None,
)
print(cross.report())
```

## Symbols

Python has no automatic symbols, so a handle offers four ways to name its
basis elements.

| Way | Example | Use |
|---|---|---|
| unpacking | `one, i, j, k = H.basis` | scripts and functions |
| attribute | `O.e3`, `H.one` | one-off access |
| index | `O[3]`, `O["e3"]` | loops |
| injection | `O.inject()` | interactive sessions |

`O.inject()` defines `e1` to `e7` and `one` in the calling module. Inside a
function, pass the dictionary to fill: `O.inject(namespace)`. The unit label
`"1"` is not a Python name, so the unit is available as `one`.

Symbolic coefficients, as in a generic `a0 + a1*e1 + a2*e2`, are described
under [Symbolic elements](#symbolic-elements) below.

## Operators

| Expression | Meaning |
|---|---|
| `x * y` | the algebra product |
| `x + y`, `x - y`, `-x` | module arithmetic |
| `3 * x`, `x * 3`, `x / 2` | exact scalar action; scalars are `int` or `Fraction` |
| `x ** n` | the left-nested power `((x*x)*x)...`, `n >= 1` |
| `x + 1`, `x == 1` | the scalar as a multiple of the unit, only if the algebra declares one |
| `x == y`, `bool(x)` | exact equality; nonzero test |
| `aa.comm(x, y)`, `aa.anticomm(x, y)` | `x*y - y*x`, `x*y + y*x` |
| `aa.assoc(x, y, z)` | `(x*y)*z - x*(y*z)` |
| `x.conj()`, `x.norm()`, `x.inv()` | conjugate, quadratic norm, inverse, where an involution is declared |

Python evaluates `a * b * c` from left to right, so it means `(a * b) * c`.
In a nonassociative algebra, write the parentheses.

The native rational evaluator can iterate the linear map `R(v) = v * x`.
For short powers it can follow a single nonzero basis product at a time
until a product branches into a sum. When the table proves that the first
basis vector is a unit, all other basis squares are scalar, and distinct
nonunit vectors anticommute, the span of the unit and `x` is closed under
`R`. This gives a recurrence of degree at most two.
For longer powers a proved dependence among `x, R(x), R²(x), …` gives a
recurrence. Reducing `t^(n-1)` modulo that recurrence takes
`O(d² log n)` scalar operations after discovering a relation of degree `d`.
The size of the exact answer can still grow with `n`. The search is bounded
and keeps the same left-nested order even when no short relation is found.

Elements of two different handles never combine, even when the handles were
built the same way. A float is not a scalar.

## Exact multiplication

Write `x * y` for ordinary multiplication. Use `A.multiplication()` to
inspect the operation, verify its formula or call it directly.

```python
O = aa.octonions()
x = O(*range(1, 9))
y = O(*range(-8, 0))
mul = O.multiplication()
assert mul.algorithm == "octonion"
assert (mul.scalar_multiplications, mul.additions) == (30, 94)
assert mul.method_for(x, y) == "bilinear"
assert mul.method_for(O.e1, O.e2) == "indexed"
assert mul.verify()
reference = O.multiplication("reference")
assert x * y == mul(x, y) == reference(x, y)
```

Both inputs must belong to the same handle as the operation. All methods
use exact arithmetic. Selecting a particular method leaves `x * y`
unchanged. Writing `mul.multiply(x, y)` also works.

| Method | How it evaluates a product |
|---|---|
| `auto` | Choose per pair using support sizes, denominator growth, coefficient sizes and the detected formula. |
| `indexed` | Look up a single basis pair directly, or visit active pairs and accumulate their rational contributions. |
| `integer` | Clear denominators in both inputs and the table, accumulate integer products, then restore fractions. |
| `bilinear` | Apply two linear input transforms, multiply corresponding terms and reconstruct outputs. Falls back to one product per nonzero cell when no reduction is found. |
| `reference` | Independently expand the original ordered terms using the module operations. This bypasses the cached table and formulas. |

`mul.algorithm` names the dense formula. The two counts describe that
formula for dense inputs. A product counts once if both factors depend on
the inputs. Additions include subtractions and exclude signs, constant
factors, denominator handling and object construction. Neither count
predicts elapsed time. Use `method_for(x, y)` to see the actual route.
For instance, a sparse basis pair can take a single lookup, and direct
integer accumulation can beat a shorter formula with many additions.
When unrelated denominators would inflate the integers, `auto` uses
the indexed method. It can accumulate a separate fraction for each
output coordinate. Only terms reaching that coordinate affect its
denominator. If an unreduced denominator would exceed 512 bits or
an input is too wide, the method uses ordinary fraction arithmetic
with reduction at each step. Explicit integer and bilinear methods
force clearing and can be expensive on such inputs.

The automatic method recognizes the ordered coefficients independently of names.
It checks both split-octonion conventions, standard doublings, row-major
tensor factors, Albert products, nondegenerate Clifford blades, and power-of-two
XOR convolution. It can also recognize a cyclic table of any length.
For the two built-in octonion tables, discovery compares all 64 ordered
cells directly. Calling `verify()` also evaluates each formula on every
ordered basis pair, checking both the expanded and fused evaluations.
For dense cyclic inputs of lengths 4 through 11, the integer method
takes dot products against a rotated vector. On larger, sufficiently dense
inputs with small coefficients it packs signed digits and folds the product
modulo `B^n - 1`. A bound on every coefficient determines the base `B`.
For wide coefficients at length `n = 2^k`, the bilinear method splits
`t^n - 1` into `t^(n/2) - 1` and `t^(n/2) + 1`. It needs
`(3^k + 1) / 2` scalar products. The counts below describe the bilinear
formula even when `method_for` selects integer packing.

On custom tables the evaluator shares proportional cross
terms. If the two reversed cells are `a D` and `b D`, a single product
`(a x_i + b x_j)(y_i + y_j) D` supplies both terms. The formula corrects
the two diagonal coefficients and keeps the change only when the number
of products falls.

| Dense formula | Scalar products | Additions |
|---|---:|---:|
| Quaternions | 8 | 28 |
| Split quaternions | 7 | 30 |
| Octonions | 30 | 94 |
| Split octonions | 28 | 92 |
| Ordinary tensor split octonions | 840 | 2,840 |
| Split tensor ordinary octonions | 840 | 2,792 |
| Sedenions | 98 | 471 |
| Standard 32-coordinate doubling | 262 | 1,361 |
| Cyclic convolution of length 16 | 41 | 215 |
| Compact Albert algebra | 152 | 851 |
| Split Albert algebra | 146 | 821 |

The octonion tensor formulas transform eight Walsh combinations and eight
original rows per input. The coordinate corrections reuse those transformed
rows. Reversing the factors changes the number of output additions because
the two octonion formulas have different numbers of corrections.

These are upper bounds on the number of products. They need not give the
minimum tensor rank. The dispatch rules are deterministic heuristics and
can vary with operand density and bit length. To compare two methods on
your own inputs, request both methods on the same handle and call
each on the same pair. First calls may include indexing and
formula recognition.

`verify()` checks the full coefficient index and any integer scaling.
For a transformed formula it checks every ordered basis pair, including
zero outputs, with the sparse shortcut disabled. This suffices by
bilinearity. Verification can be much more expensive than a single product.
The formula is built lazily and can be reused.

### Where the default applies

The ordinary operators and named products select their methods automatically.
You only need `A.multiplication()` to inspect a method, verify a formula or
reuse an explicit choice.

| Operation | How work is reduced |
|---|---|
| `evaluate_multilinear` over the built-in `ZZ()` and `QQ()` | After parent and coercion checks, binary operations share the algebra table. A ternary operation with full input support can reuse a bounded index of scaled nonzero coefficients. Other arities also share the coefficient product across outputs of one input tuple. |
| `X @ Y` | Scalar matrices skip zeros. Algebra matrices can share linear transforms across a row or column and reconstruct each dot product once. |
| `aa.comm(x, y)` and `aa.anticomm(x, y)` | Combine the two orders of the table when useful, including for polynomial coordinates. |
| Lie brackets | Check antisymmetry on construction, then use one contribution per active unordered pair. Equal supports use the upper triangle directly. |
| Experimental sparse rational operators | Accumulate each row of a product or commutator with integer coefficients. Normalize its surviving entries in column order. |
| Jordan trace forms and matrix inner products | Project the required scalar outputs directly from the defining coefficients. |
| Experimental compact Albert algebra | Evaluate the cubic norm with three squared norms and one ordered octonion product. Construct the left multiplication matrix from its 76 distinct nonzero linear forms. |
| Experimental Albert operator commutators | When both exact matrices are self-adjoint for the trace form `D`, form `H = Xᵀ D Y` once and recover `D [X,Y] = H - Hᵀ`. Check each matrix before using this identity. |
| Polynomial coordinates | For symbols and other monomials with coefficient one, collect the table coefficients directly. Reuse equal scalar products within a single multiplication. When many coordinates repeat, combine their weights in each output before expanding the surviving products. Only the scalar polynomials commute. Pack dense grids using a radix for each variable, with the full product degree as the bound. |
| `A.facts()` | Compute just the seven displayed invariants, using sparse exact equations for dimensions. The full fingerprint still returns its ordered counterexamples and unit witness. |

Repeated algebra matrix products can retain a bounded transform on each
operand. Each use checks the table and the immutable coordinate tuples.
Changing an entry forces a fresh calculation. Within one multiplication,
equal sums of ordered products can share a result. For example, `ab + cd`
and `cd + ab` agree, even when `ab` and `ba` differ.

These operations keep the declared parent, basis order and parentheses.
Custom coefficient domains retain their own module operations. When
a coefficient overrides rational arithmetic, the product uses the ordered
reference evaluator even if a formula is requested. For a table containing
such coefficients, `verify()` returns `False` because comparing rational
values alone cannot certify a custom method. Where an
experimental API accepts floating point, it keeps its floating-point
evaluation order.

## Print forms

One element can be printed in several forms without changing it.

| Form | Short | `x = -1/2*j + 3/2*k` in `H` |
|---|---|---|
| `sum` | `s` | `-1/2*j + 3/2*k` |
| `vector` | `v` | `[0, 0, -1/2, 3/2]` |
| `sparse` | `d` | `{j: -1/2, k: 3/2}` |
| `latex` | `l` | `-\frac{1}{2}\,j + \frac{3}{2}\,k` |

A form is chosen in four places, the first that applies winning:

1. per call: `format(x, "v")` or `f"{x:v}"`;
2. per block: `with aa.display("vector"): ...`;
3. per handle: `H.display = "vector"`;
4. per session: `aa.set_display("vector")`. The initial default is `sum`.

`repr(x)` is always `H(-1/2*j + 3/2*k)`, and notebooks render the LaTeX form.

A further form is one function:

```python
@aa.register_form("words")
def words(x):
    return " plus ".join(f"{value} of {label}" for label, value in x.coefficients.items())
```

`x.vector` returns the coordinates as a tuple of `Fraction`, and
`x.coefficients` the nonzero ones keyed by label.

## More forms

| Form | Short | The same `x` |
|---|---|---|
| `pretty` | `p` | subscripts, vulgar fractions and a true minus sign |
| `wolfram` | `w` | `-1/2 j + 3/2 k`, which can be pasted into Mathematica |
| `html` | `h` | subscripts as `<sub>` tags and `&minus;` for the sign |

`H.table(rules=True)` draws the table with rules. In a notebook an element
displays as LaTeX and an algebra or a magma as an HTML table, with no call.

## Any finite structure

`aa.magma(elements, function)` builds a finite set with a binary operation.
The function may return `None` where the operation is undefined.

```python
game = aa.magma(
    ("rock", "paper", "scissors"),
    lambda a, b: a if a == b or (a, b) in {("paper", "rock"), ("scissors", "paper"), ("rock", "scissors")} else b,
    name="RPS",
)
print(game.check("associative"))
```

`game.check(law)` returns a result that is truthy when the law holds and
prints as a sentence, with the first counterexample when it fails. The laws
are `commutative`, `associative` and `idempotent`. `game.table()` prints the
operation table, `game.identity()` finds a two-sided identity, and
`game.report()` gathers all of it.

## Several sets and any arity

`aa.structure(sorts, operations)` builds finite sets with operations of any
number of arguments. Each operation is a pair: a signature such as
`"turn corner -> corner"`, and a rule. The rule is a function, or a mapping
from argument tuples to values. `None`, or a missing entry, means undefined,
and an undefined argument gives an undefined result.

```python
corners = "abc"
triangle = aa.structure(
    {"turn": (0, 1, 2), "corner": tuple(corners)},
    {
        "add": ("turn turn -> turn", lambda m, n: (m + n) % 3),
        "move": ("turn corner -> corner", lambda n, p: corners[(corners.index(p) + n) % 3]),
        "flip": ("corner -> corner", {("a",): "a", ("b",): "c", ("c",): "b"}),
        "zero": ("-> turn", lambda: 0),
    },
    name="triangle",
)
print(triangle.move(1, "a"))
print(triangle.check(
    "action",
    lambda m, n, p: (triangle.move(m, triangle.move(n, p)), triangle.move(triangle.add(m, n), p)),
    "turn turn corner",
))
```

Every operation is a method of the structure. `check(name, law, over)` runs
the law on every assignment. The law is a function of the variables that
returns the two sides of an equation as a pair, or a truth value; `over`
names the sort of each variable and may be left out when there is one sort.
The result is truthy when the law holds and prints as a sentence with the
first counterexample otherwise. `table(operation)` prints a binary operation
and `report()` lists the sorts and the signatures.

## Symbolic elements

`A.generic("a")` is an element whose coordinates are the symbols `a0`, `a1`,
and so on. Arithmetic on such elements is exact polynomial arithmetic, so an
expression that comes out zero is an identity for every element, over any
commutative ring that contains the rationals.

```python
O = aa.octonions()
x, y = O.generic("a"), O.generic("b")
print(aa.assoc(x, x, y) == 0)
print((x * y).norm() == x.norm() * y.norm())
print(O.identity("associative", lambda x, y, z: aa.assoc(x, y, z)))
```

`A.identity(name, law)` wraps this. The law is a function of elements that
returns an expression expected to vanish, or the two sides of an equation.
It is evaluated once on generic elements. If the result is not zero, basis
elements are tried, so that the failure is reported on named elements.

A generic element supports `+`, `-`, `*`, powers, `conj()`, `norm()`,
`coefficients`, `subs(a0=1, ...)`, and `element()` once no symbol is left.
The polynomials are in `anyalgebra.polynomials`, with `symbols("s t")` for
free scalars. They add, multiply, substitute and print; they do not factor.

For sufficiently dense polynomials in one variable, multiplication clears
denominators and packs the signed coefficients into integers. The slot
width accounts for signs and the maximum number of summands. Sparse or
multivariate inputs and excessive denominator growth use term-by-term
multiplication.

## Comparison

`aa.compare(A, B, ...)` prints the exact fingerprints side by side, one
column per algebra. `A.facts()` returns the same values as pairs.

## Kernel validation in words

`str()` of a kernel law validation report states the outcome and the
location of a counterexample by index. `aa.explain(report)` names the
elements: `commutative fails at x = 0, y = 1: op(x, y) = 0, but op(y, x) = 1`.

## The catalog

`aa.catalog()` returns every built-in structure and constructor across the
modules, one per line.

## Kernel values

`str()` of a kernel element or scalar is now readable, for example `2*e7`
and `3/2`. `repr()` is unchanged and remains the stable record.

## Tables and reports

`H.table()` returns the multiplication table as aligned text, and
`H.table("vector")` the same table in another form. `H.report()` returns the
exact fingerprint: dimension, commutativity, associativity, unit, and the
dimensions of the center, nucleus, and derivation algebra.

## Errors

A request with no unambiguous meaning raises `aa.EasyError`, a `TypeError`
with a `code`: `parent`, `unit`, `form`, `symbol`, `coordinates`, `division`,
`power`, `involution`, `norm`, `table`, `structure`, `signature`, `law`, or
`symbolic`. An unknown multiplication method raises `aa.EasyError` with
code `method`.

## Coming from AlgMul

Only the legacy names that already have a replacement are listed. The other
families are scheduled as work packages in the
[parity contract](../legacy/algmul-parity.md).

| AlgMul | Here |
|---|---|
| `HMul[x, y]`, `OMul[x, y]`, `HsMul`, `OsMul` | `x * y` |
| `MakeAlg`, `MakeChar` | `aa.algebra(labels, table)` |
| `ListToSym`, `SymToList` | `H(1, 2, 0, -3)` and `x.vector`; `str(x)` |
| `MulTable` | `H.table()` |
| `Comm`, `AntiComm`, `Assoc` | `aa.comm`, `aa.anticomm`, `aa.assoc` |
| `Conj`, `Norm2`, `Inv` | `x.conj()`, `x.norm()`, `x.inv()` for `H`, `Hs`, `O`, `Os` |
| `G2Der` | the derivation dimension in `aa.octonions().report()`; the derivations themselves from `anyalgebra.analysis.fingerprint.derivation_algebra` |
| `AlgebraReport` | `H.report()` |
| generic elements with symbolic coefficients | `H.generic("a")`, `H.identity(name, law)` |
| `MatrixToLieStruct` | `anyalgebra.linear.recovery.recover_structure_constants` |

## Kernel additions in the same patch

`anyalgebra.linear.matrix.Matrix` gained `subtract`, `negate`, and `scale`,
with the operators `+`, `-`, unary `-`, and `@`. A matrix commutator is now
`a @ b - b @ a`.
