# AnyAlgebra

![AnyAlgebra: exact arithmetic for arbitrary algebraic structures](assets/wordmark.svg){ width="560" }

AnyAlgebra is a Python package for exact work with algebraic structures: the
ones in the textbooks, and any you care to invent. You describe a structure,
and the package multiplies in it, checks its laws, finds counterexamples, and
prints the results readably. All arithmetic is exact, in integers and
fractions. It has no dependencies and needs Python 3.11 or newer.

## Install

AnyAlgebra needs Python 3.11 or newer and nothing else. Install it from PyPI:

```bash
python -m pip install anyalgebra
```

or from a clone, if you want the examples and tests as well:

```bash
git clone https://github.com/davidQuantumGravity/anyalgebra.git
cd anyalgebra
python -m pip install -e .
```

## Three small examples

### Multiply octonions

```python
import anyalgebra.easy as aa

O = aa.octonions()
O.inject()                      # defines e1 ... e7

print(e1 * e2)
print((e1 * e2) * e4 - e1 * (e2 * e4))
```

```text
e3
2*e7
```

The second line is not zero, so the octonions are not associative, and the
package has shown it with a concrete triple.

### Build your own algebra

Give the basis labels and say what each pair multiplies to. A pair you leave
out multiplies to zero. This is the cross product of three-dimensional space:

```python
cross = aa.algebra(
    ("x", "y", "z"),
    {("x", "y"): "z", ("y", "z"): "x", ("z", "x"): "y",
     ("y", "x"): "-z", ("z", "y"): "-x", ("x", "z"): "-y"},
    name="cross", unit=None,
)
print(cross.table())
```

```text
      x   y   z
x     0   z  -y
y    -z   0   x
z     y  -x   0
```

### Check the laws of any structure

Any finite set and any function of two elements will do. Here is
rock-paper-scissors, with "the winner" as the operation:

```python
hands = ("rock", "paper", "scissors")
beats = {("paper", "rock"), ("scissors", "paper"), ("rock", "scissors")}
game = aa.magma(hands, lambda a, b: a if a == b or (a, b) in beats else b, name="RPS")
print(game.report())
```

```text
RPS: 3 elements, total operation *
  identity: none
  commutative: all 9 pairs agree
  not associative: (rock*paper)*scissors = scissors, but rock*(paper*scissors) = rock
  idempotent: x*x = x for every element
```

Every line is a proof over all cases or a counterexample you can check by
hand.

## Where to go next

- [What can AnyAlgebra do today?](capabilities.md) maps tasks to the modules
  that handle them.
- [The convenience layer](api/easy.md) is the quickest way in.
- [Quaternions and octonions](guides/quaternions-and-octonions.md) and the
  [finite algebra census](guides/finite-algebra-census.md) are worked guides.
- [Algebra families](api/families.md) covers matrices, Lie, Clifford and
  Jordan algebras; [representations and branching](api/representations.md)
  covers weights, branching rules and subalgebras.
- [Current status](status.md) says exactly what is released and what is not.
- The source code, issues and changelog are on
  [GitHub](https://github.com/davidQuantumGravity/anyalgebra).
