"""Integer linear transforms for exact rational bilinear maps.

A formula multiplies corresponding entries of two lists of linear forms.
The output transform includes a common integer scale. Its only division
happens at the rational boundary, even for nested tensor products.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import chain
from math import gcd
from operator import add, itemgetter, mul, sub

from anyalgebra.fixtures.composition import OCTONION_TABLE, SPLIT_OCTONION_TABLE

Vector = tuple[int, ...]
Transform = Callable[[Vector], Vector]
IntCell = tuple[tuple[int, int], ...]
IntCells = dict[tuple[int, int], IntCell]


@dataclass(frozen=True, slots=True)
class Formula:
    name: str
    dimension: int
    products: int
    input_additions: int  # both sides combined
    output_additions: int
    divisor: int
    left: Transform
    right: Transform
    output: Transform
    # Optional fused evaluation of the same scaled formula for a single pair.
    fused: Callable[[Vector, Vector], Vector] | None = None

    def apply(self, x: Vector, y: Vector) -> Vector:
        if self.fused is not None:
            return self.fused(x, y)
        a, b = self.left(x), self.right(y)
        if len(a) != self.products or len(b) != self.products:
            raise ValueError("input transform has the wrong number of products")
        return self.output(tuple(map(mul, a, b)))

    def matches(self, scale: int, cells: IntCells) -> bool:
        """Check every tensor coefficient, including absent and zero cells."""
        basis = tuple(
            tuple(int(i == j) for j in range(self.dimension))
            for i in range(self.dimension)
        )
        left = [self.left(e) for e in basis]
        right = [self.right(e) for e in basis]
        if any(len(row) != self.products for row in left + right):
            return False
        for i, u in enumerate(left):
            for j, v in enumerate(right):
                z = self.output(tuple(a * b for a, b in zip(u, v, strict=True)))
                if len(z) != self.dimension:
                    return False
                if self.fused is not None and self.fused(basis[i], basis[j]) != z:
                    return False
                got = tuple((k, t * scale) for k, t in enumerate(z) if t)
                want = tuple((k, c * self.divisor) for k, c in cells.get((i, j), ()))
                if got != want:
                    return False
        return True


def _complex_in(x: Vector) -> Vector:
    a, b = x
    return a, b, a + b


def _complex_out(p: Vector) -> Vector:
    u, v, w = p
    return u - v, w - u - v


_COMPLEX = Formula("complex", 2, 3, 2, 3, 1, _complex_in, _complex_in, _complex_out)


# Eight-product Hamilton rule (Howell and Lafon, Cornell TR 75-245).
def _h_left(x: Vector) -> Vector:
    a, b, c, d = x
    return a + b, d - c, a - b, c + d, b + d, b - d, a + c, a - c


def _h_right(x: Vector) -> Vector:
    a, b, c, d = x
    return a + b, c - d, c + d, a - b, b + c, b - c, a - d, a + d


def _h_out(p: Vector) -> Vector:
    a, b, c, d, e, f, g, h = p
    u, v, w, z = e + f, e - f, g + h, g - h
    return 2 * b - u + w, 2 * a - u - w, 2 * c + v + z, 2 * d + v - z


_H = Formula("quaternion", 4, 8, 16, 12, 2, _h_left, _h_right, _h_out)


# Split H is M_2(Q). Apply Strassen in matrix coordinates.
def _matrix(x: Vector) -> Vector:
    a, b, c, d = x
    return a + c, b - d, -b - d, a - c


def _hs_left(x: Vector) -> Vector:
    a, b, c, d = _matrix(x)
    return a + d, c + d, a, d, a + b, c - a, b - d


def _hs_right(x: Vector) -> Vector:
    a, b, c, d = _matrix(x)
    return a + d, a, b - d, c - a, d, a + b, c + d


def _hs_out(p: Vector) -> Vector:
    a, b, c, d, e, f, g = p
    r, s, t, u = a + d - e + g, c + e, b + d, a - b + c + f
    return r + u, s - t, r - u, -s - t


_HS = Formula("split-quaternion", 4, 7, 18, 12, 2, _hs_left, _hs_right, _hs_out)


def _bar(x: Vector) -> Vector:
    return (x[0], *(-a for a in x[1:]))


def _double(base: Formula, gamma: int, name: str) -> Formula:
    """(ac + gamma d* b, da + bc*). Only exchange the linear forms.

    Reversing entire blocks instead would give the wrong inner factor when
    the outer rule is lifted to a noncommutative tensor product.
    """
    n, r = base.dimension, base.products
    lft, rgt = base.left, base.right

    def left(x: Vector) -> Vector:
        a, b = x[:n], x[n:]
        return lft(a) + rgt(b) + rgt(a) + lft(b)

    def right(y: Vector) -> Vector:
        c, d = y[:n], y[n:]
        return rgt(c) + lft(_bar(d)) + lft(d) + rgt(_bar(c))

    def output(p: Vector) -> Vector:
        ac, db, da, bc = (base.output(p[i : i + r]) for i in range(0, 4 * r, r))
        return tuple(a + gamma * b for a, b in zip(ac, db, strict=True)) + tuple(
            a + b for a, b in zip(da, bc, strict=True)
        )

    return Formula(
        name,
        2 * n,
        4 * r,
        4 * base.input_additions,
        4 * base.output_additions + 2 * n,
        base.divisor,
        left,
        right,
        output,
    )


@dataclass(frozen=True, slots=True)
class OctonionSigns:
    left: Vector
    right: Vector
    output: Vector
    corrections: tuple[tuple[int, int, int, int], ...]


@cache
def octonion_signs(
    *, split: bool, imaginary: bool = False, cd: bool = False
) -> OctonionSigns:
    """Signed XOR convolution plus corrections for the pinned octonions.

    For a fixed right-input sign pattern b, choose each output sign c_k
    by majority vote among the eight entries with i XOR j = k. The
    Hadamard convolution supplies b_j c_k. A mismatch needs one extra
    product with weight twice the true sign. Imaginary projections can
    omit all corrections to the scalar output.
    """
    table = SPLIT_OCTONION_TABLE if split else OCTONION_TABLE
    if split:
        b = (1, 1, 1, 1, -1, 1, 1, 1)
    elif imaginary:
        b = (1, 1, 1, 1, -1, -1, -1, -1)
    else:
        b = (1,) * 8
    # The doubled split convention negates the last three coordinates.
    change = (1, 1, 1, 1, 1, -1, -1, -1) if cd else (1,) * 8
    entries = []
    scores = [0] * 8
    for i, row in enumerate(table):
        for j, (sign, k) in enumerate(row):
            assert k == i ^ j
            scores[k] += sign * b[j]
            entries.append((i, j, sign, k))
    signs = tuple(-1 if score < 0 else 1 for score in scores)
    wrong = [
        (i, j, sign * change[i] * change[j] * change[k], k)
        for i, j, sign, k in entries
        if sign != b[j] * signs[k] and (k or not imaginary)
    ]
    return OctonionSigns(
        change,
        tuple(b[j] * change[j] for j in range(8)),
        tuple(signs[k] * change[k] for k in range(8)),
        tuple(wrong),
    )


def _compact_output(p: Vector) -> Vector:
    """Corrections grouped by output have signs +, then seven triples of -."""
    v = _walsh(p[:8])
    return (
        16 * p[8] - v[0],
        v[1] - 16 * (p[9] + p[10] + p[11]),
        v[2] - 16 * (p[12] + p[13] + p[14]),
        v[3] - 16 * (p[15] + p[16] + p[17]),
        v[4] - 16 * (p[18] + p[19] + p[20]),
        v[5] - 16 * (p[21] + p[22] + p[23]),
        v[6] - 16 * (p[24] + p[25] + p[26]),
        v[7] - 16 * (p[27] + p[28] + p[29]),
    )


def _split_output(p: Vector) -> Vector:
    """Each group of four outputs has correction signs +---, --, --, --."""
    v = _walsh(p[:8])
    return (
        v[0] + 16 * (p[8] - p[9] - p[10] - p[11]),
        v[1] - 16 * (p[12] + p[13]),
        v[2] - 16 * (p[14] + p[15]),
        v[3] - 16 * (p[16] + p[17]),
        v[4] + 16 * (p[18] - p[19] - p[20] - p[21]),
        v[5] - 16 * (p[22] + p[23]),
        v[6] - 16 * (p[24] + p[25]),
        v[7] - 16 * (p[26] + p[27]),
    )


def _imaginary_compact(x: Vector, y: Vector) -> Vector:
    """Fuse the 8 Walsh products and 19 corrections from octonion_signs."""
    a, b, c, d, e, f, g, h = x
    p, q, r, s, t, u, v, w = y
    z = _walsh(tuple(map(mul, _walsh(x), _walsh((p, q, r, s, -t, -u, -v, -w)))))
    return (
        0,
        z[1] + 16 * (e * u + h * v - d * r),
        z[2] + 16 * (e * v + f * w - b * s),
        z[3] + 16 * (e * w + g * u - c * q),
        z[4] + 16 * (a * t),
        16 * (f * p + h * r - c * w) - z[5],
        16 * (f * s + g * p - d * u) - z[6],
        16 * (g * q + h * p - b * v) - z[7],
    )


def _split_product(x: Vector, y: Vector, imaginary: bool = False) -> Vector:
    """The imaginary projection omits the four scalar corrections."""
    a, b, c, d, e, f, g, h = x
    p, q, r, s, t, u, v, w = y
    z = _walsh(tuple(map(mul, _walsh(x), _walsh((p, q, r, s, -t, u, v, w)))))
    return (
        0 if imaginary else z[0] + 16 * (e * t - b * q - c * r - d * s),
        z[1] - 16 * (d * r + h * v),
        z[2] - 16 * (b * s + f * w),
        z[3] - 16 * (c * q + g * u),
        z[4] + 16 * (a * t - f * q - g * r - h * s),
        z[5] - 16 * (c * w + g * s),
        z[6] - 16 * (d * u + h * q),
        z[7] - 16 * (b * v + f * r),
    )


def _octonion(*, split: bool, imaginary: bool = False, cd: bool = False) -> Formula:
    signs = octonion_signs(split=split, imaginary=imaginary, cd=cd)
    # Sum corrections to the same coordinate before scaling by sixteen.
    wrong = sorted(signs.corrections, key=lambda t: (t[3], -t[2]))
    # The inverse Hadamard transform has divisor eight.
    corrections = tuple((16 * sign, k) for _, _, sign, k in wrong)
    flips = tuple(k for k in range(8) if signs.output[k] < 0)

    def inputs(pattern: Vector, indices: Vector) -> Transform:
        negate = tuple(i for i, s in enumerate(pattern) if s < 0)
        # Both octonion conventions have multiple corrections. Compile their
        # fixed gather once, including repeated indices in the original order.
        assert len(indices) > 1
        gather = itemgetter(*indices)

        def apply(x: Vector) -> Vector:
            v = x
            if negate:
                u = list(x)
                for i in negate:
                    u[i] = -u[i]
                v = tuple(u)
            extra: Vector = gather(x)
            return _walsh(v) + extra

        return apply

    def output(p: Vector) -> Vector:
        v = list(_walsh(p[:8]))
        for k in flips:
            v[k] = -v[k]
        for (weight, k), value in zip(corrections, p[8:], strict=True):
            v[k] += weight * value
        if imaginary:
            v[0] = 0
        return tuple(v)

    name = "split-octonion" if split else "octonion"
    fused = None
    if split and not cd:
        fused = (
            (lambda x, y: _split_product(x, y, True)) if imaginary else _split_product
        )
    elif imaginary and not cd:
        fused = _imaginary_compact
    return Formula(
        "imaginary-" + name if imaginary else name,
        8,
        8 + len(wrong),
        48,
        24 + len(wrong),
        8,
        inputs(signs.left, tuple(i for i, _, _, _ in wrong)),
        inputs(signs.right, tuple(j for _, j, _, _ in wrong)),
        output if imaginary or cd else _split_output if split else _compact_output,
        fused,
    )


OCTONION = _octonion(split=False)
SPLIT_OCTONION = _octonion(split=True)
_CD_SPLIT = _octonion(split=True, cd=True)
IM_OCTONION = _octonion(split=False, imaginary=True)
IM_SPLIT_OCTONION = _octonion(split=True, imaginary=True)


def tensor(a: Formula, b: Formula) -> Formula:
    """Apply separable transforms along one factor at a time, right index fast."""

    gathered = a is OCTONION or a is SPLIT_OCTONION or a is _CD_SPLIT

    def inputs(f: Transform, g: Transform) -> Transform:
        if gathered:
            # After its first eight Walsh forms, f only selects unmodified
            # coordinates. Apply g once per original row, then gather those
            # transformed rows in exactly the order of f's correction terms.
            gather = itemgetter(*f(tuple(range(8)))[8:])
            n = b.dimension

            def shared(x: Vector) -> Vector:
                columns = [f(x[j::n])[:8] for j in range(n)]
                leading = [g(row) for row in zip(*columns, strict=True)]
                raw = [g(x[i : i + n]) for i in range(0, len(x), n)]
                return tuple(chain.from_iterable(chain(leading, gather(raw))))

            return shared

        def apply(x: Vector) -> Vector:
            columns = [f(x[j :: b.dimension]) for j in range(b.dimension)]
            return tuple(
                chain.from_iterable(g(row) for row in zip(*columns, strict=True))
            )

        return apply

    def output(p: Vector) -> Vector:
        rows = [b.output(p[i : i + b.products]) for i in range(0, len(p), b.products)]
        columns = [a.output(c) for c in zip(*rows, strict=True)]
        return tuple(chain.from_iterable(zip(*columns, strict=True)))

    return Formula(
        f"tensor({a.name}, {b.name})",
        a.dimension * b.dimension,
        a.products * b.products,
        a.input_additions * b.dimension
        + (16 if gathered else a.products) * b.input_additions,
        b.output_additions * a.products + b.dimension * a.output_additions,
        a.divisor * b.divisor,
        inputs(a.left, b.left),
        inputs(a.right, b.right),
        output,
    )


def _walsh(x: Vector) -> Vector:
    """Unnormalized Hadamard transform, in bit-mask order."""
    if len(x) == 2:
        return x[0] + x[1], x[0] - x[1]
    if len(x) == 8:
        # The octonion and tensor kernels use just these three stages.
        a, b, c, d, e, f, g, h = x
        a, b, c, d, e, f, g, h = a + b, a - b, c + d, c - d, e + f, e - f, g + h, g - h
        a, b, c, d, e, f, g, h = a + c, b + d, a - c, b - d, e + g, f + h, e - g, f - h
        return a + e, b + f, c + g, d + h, a - e, b - f, c - g, d - h
    if len(x) == 16:
        # Merge the two eight-point transforms in one output tuple.
        a, b, c, d, e, f, g, h = _walsh(x[:8])
        p, q, r, s, t, u, v, w = _walsh(x[8:])
        return (
            a + p,
            b + q,
            c + r,
            d + s,
            e + t,
            f + u,
            g + v,
            h + w,
            a - p,
            b - q,
            c - r,
            d - s,
            e - t,
            f - u,
            g - v,
            h - w,
        )
    values = list(x)
    stride = 1
    while stride < len(values):
        for start in range(0, len(values), 2 * stride):
            for i in range(start, start + stride):
                a, b = values[i], values[i + stride]
                values[i], values[i + stride] = a + b, a - b
        stride *= 2
    return tuple(values)


def _xor(n: int) -> Formula:
    cost = n * (n.bit_length() - 1)
    return Formula("walsh", n, n, 2 * cost, cost, n, _walsh, _walsh, _walsh)


@cache
def _negacyclic(n: int) -> Formula:
    """Even/odd Karatsuba modulo t^n + 1. The shifted last term wraps negatively."""
    if n == 2:
        return _COMPLEX
    half = _negacyclic(n // 2)
    r = half.products

    def inputs(x: Vector) -> Vector:
        a, b = x[::2], x[1::2]
        return half.left(a) + half.left(b) + half.left(tuple(map(add, a, b)))

    def output(p: Vector) -> Vector:
        u, v, w = half.output(p[:r]), half.output(p[r : 2 * r]), half.output(p[2 * r :])
        z = [0] * n
        z[0], z[1] = u[0] - v[-1], w[0] - u[0] - v[0]
        for i in range(1, n // 2):
            z[2 * i] = u[i] + v[i - 1]
            z[2 * i + 1] = w[i] - u[i] - v[i]
        return tuple(z)

    return Formula(
        "negacyclic",
        n,
        3 * r,
        3 * half.input_additions + n,
        3 * half.output_additions + 3 * (n // 2),
        1,
        inputs,
        inputs,
        output,
    )


@cache
def _cyclic(n: int) -> Formula:
    """Split t^(2h)-1 into t^h-1 and t^h+1 before using Karatsuba.

    With n=2^k, this takes (3^k+1)/2 products. Recombine the sum and
    difference at a common scale, including for integer-domain matrices.
    """
    if n == 2:
        return _xor(2)
    h = n // 2
    plus, minus = _cyclic(h), _negacyclic(h)
    r = plus.products

    def inputs(x: Vector) -> Vector:
        a, b = x[:h], x[h:]
        return plus.left(tuple(map(add, a, b))) + minus.left(tuple(map(sub, a, b)))

    def output(p: Vector) -> Vector:
        u = plus.output(p[:r])
        v = tuple(t * plus.divisor for t in minus.output(p[r:]))
        return tuple(map(add, u, v)) + tuple(map(sub, u, v))

    return Formula(
        "cyclic-karatsuba",
        n,
        r + minus.products,
        2 * n + plus.input_additions + minus.input_additions,
        n + plus.output_additions + minus.output_additions,
        2 * plus.divisor,
        inputs,
        inputs,
        output,
    )


def _polarize(n: int, d: int, cells: IntCells) -> Formula:
    """Share proportional cross terms and fold corrections into squares.

    For T_ij = a D, T_ji = b D, compute (a x_i + b x_j)(y_i + y_j) D.
    This also emits T_ij x_i y_i and T_ji x_j y_j. Correct the two
    diagonal cells once, after all such pairs have been collected.
    """
    squares = [dict(cells.get((i, i), ())) for i in range(n)]
    mixed: list[tuple[int, int, int, int, IntCell]] = []
    singles: list[tuple[int, int, IntCell]] = []
    for (i, j), cell in cells.items():
        if i == j:
            continue
        other = cells.get((j, i))
        if not other:
            singles.append((i, j, cell))
            continue
        if i > j:
            continue
        u, v = cell[0][1], other[0][1]
        g = gcd(u, v)
        a, b = u // g, v // g
        if len(cell) != len(other) or any(
            k != h or b * s != a * t for (k, s), (h, t) in zip(cell, other, strict=True)
        ):
            singles.extend(((i, j, cell), (j, i, other)))
            continue
        # Coprimality of a,b guarantees every coefficient is divisible by a.
        column = tuple((k, s // a) for k, s in cell)
        mixed.append((i, j, a, b, column))
        for k, w in column:
            squares[i][k] = squares[i].get(k, 0) - a * w
            squares[j][k] = squares[j].get(k, 0) - b * w
    for i, row in enumerate(squares):
        diagonal = tuple((k, v) for k, v in row.items() if v)
        if diagonal:
            singles.append((i, i, diagonal))
    if len(singles) + len(mixed) >= len(cells):
        mixed = []
        singles = [(i, j, c) for (i, j), c in cells.items()]
    columns = [c for _, _, c in singles] + [c for _, _, _, _, c in mixed]

    def left(x: Vector) -> Vector:
        return tuple(x[i] for i, _, _ in singles) + tuple(
            a * x[i] + b * x[j] for i, j, a, b, _ in mixed
        )

    def right(y: Vector) -> Vector:
        return tuple(y[j] for _, j, _ in singles) + tuple(
            y[i] + y[j] for i, j, _, _, _ in mixed
        )

    def output(p: Vector) -> Vector:
        result = [0] * n
        for t, column in zip(p, columns, strict=True):
            for k, v in column:
                result[k] += v * t
        return tuple(result)

    additions = sum(map(len, columns)) - len({k for col in columns for k, _ in col})
    return Formula(
        "polarization" if mixed else "table",
        n,
        len(columns),
        2 * len(mixed),
        additions,
        d,
        left,
        right,
        output,
    )


def _tensor_factors(
    width: int, d: int, cells: IntCells
) -> tuple[IntCells, IntCells] | None:
    """Recognize a row-major tensor by exact factorization, not its name.

    With idempotents first, both tables occur as slices. Check the full support
    and all weights, so even a single exceptional cell defeats recognition.
    """
    if cells.get((0, 0)) != ((0, d),):
        return None
    outer: IntCells = {}
    inner: IntCells = {}
    for (i, j), terms in cells.items():
        if i % width == j % width == 0:
            if any(k % width for k, _ in terms):
                return None
            outer[i // width, j // width] = tuple((k // width, v) for k, v in terms)
        if i < width and j < width:
            if any(k >= width for k, _ in terms):
                return None
            inner[i, j] = terms
    if len(outer) * len(inner) != len(cells):
        return None
    for (i, j), a in outer.items():
        for (u, v), b in inner.items():
            cell = cells.get((i * width + u, j * width + v))
            if cell is None or len(cell) != len(a) * len(b):
                return None
            for h, (k, c) in enumerate(cell):
                p, x = a[h // len(b)]
                q, y = b[h % len(b)]
                if k != p * width + q or c * d != x * y:
                    return None
    return outer, inner


def _doubling(n: int, cells: IntCells) -> Formula | None:
    """Recognize exact standard doubling with either sign of gamma."""
    h = n // 2
    if cells.get((h, h)) not in (((0, 1),), ((0, -1),)):
        return None
    gamma = cells[h, h][0][1]
    base: IntCells = {}
    for i in range(h):
        for j in range(h):
            cell = cells[i, j]
            if len(cell) != 1 or cell[0][0] >= h:
                return None
            ((k, c),) = cell
            if (
                cells[j, h + i] != ((h + k, c),)
                or cells[h + i, j] != ((h + k, -c if j else c),)
                or cells[h + j, h + i] != ((k, gamma * (-c if i else c)),)
            ):
                return None
            base[i, j] = cell
    plan = discover(h, 1, base)
    if gamma == -1 and plan.name in ("octonion", "sedenion", "cayley-dickson"):
        from anyalgebra._dickson import standard

        return standard(n)
    return _double(plan, gamma, f"double({plan.name})")


def _clifford(n: int, cells: IntCells) -> Formula | None:
    """Split nondegenerate grade-ordered blades into commuting factors.

    Given anticommuting a,b, the remaining generators (ab)c commute with
    both a and b. Candidate images are signed basis permutations. Verify
    the full reindexed tensor before using them on an arbitrary algebra.
    """
    if not all(len(c) == 1 and abs(c[0][1]) == 1 for c in cells.values()):
        return None

    def mul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
        ((k, s),) = cells[x[0], y[0]]
        return k, s * x[1] * y[1]

    one = (0, 1)
    generators = [(i, 1) for i in range(1, n.bit_length())]
    if any(mul(x, x)[0] != 0 for x in generators):
        return None
    basis = [one]
    factors = []
    while len(generators) >= 2:
        a, b, *rest = generators
        ab = mul(a, b)
        if mul(a, a) == one:
            # Put a negative-square generator first, even for (+,+).
            i, j = (ab, b) if mul(b, b) == one else (b, a)
        else:
            i, j = a, b
        factors.append(_HS if mul(j, j) == one else _H)
        basis = [mul(x, y) for x in basis for y in (one, i, j, mul(i, j))]
        generators = [mul(ab, c) for c in rest]
    if generators:
        z = generators[0]
        factors.append(_xor(2) if mul(z, z) == one else _COMPLEX)
        basis = [mul(x, y) for x in basis for y in (one, z)]
    inverse = {k: i for i, (k, _) in enumerate(basis)}
    if len(inverse) != n:
        return None
    moved: IntCells = {}
    for h, x in enumerate(basis):
        for col, y in enumerate(basis):
            k, s = mul(x, y)
            p = inverse[k]
            moved[h, col] = ((p, s * basis[p][1]),)
    width = n
    for f in factors[:-1]:
        width //= f.dimension
        split = _tensor_factors(width, 1, moved)
        if split is None or not f.matches(1, split[0]):
            return None
        moved = split[1]
    rule = factors[-1]
    if not rule.matches(1, moved):
        return None
    for f in reversed(factors[:-1]):
        rule = tensor(f, rule)

    def change(x: Vector) -> Vector:
        return tuple(s * x[k] for k, s in basis)

    def output(q: Vector) -> Vector:
        result = [0] * n
        for (k, s), t in zip(basis, rule.output(q), strict=True):
            result[k] = s * t
        return tuple(result)

    return Formula(
        f"clifford({rule.name})",
        n,
        rule.products,
        rule.input_additions,
        rule.output_additions,
        rule.divisor,
        lambda x: rule.left(change(x)),
        lambda x: rule.right(change(x)),
        output,
    )


def discover(n: int, d: int, cells: IntCells) -> Formula:
    """Derive a formula using only the ordered, scaled coefficient tensor."""
    # A factor sliced out of a rational tensor may have borrowed a
    # denominator from the other factor. Restore its primitive scale.
    if d != 1:
        common = d
        for cell in cells.values():
            for _, value in cell:
                common = gcd(common, value)
            if common == 1:
                break
        if common > 1:
            d //= common
            cells = {
                pair: tuple((k, c // common) for k, c in cell)
                for pair, cell in cells.items()
            }
    full = len(cells) == n * n
    if n == 27 and d == 2 and len(cells) == 507:
        from anyalgebra._albert import recognize

        candidate = recognize(cells)
        if candidate is not None:
            return candidate
    if full and d == 1:
        if n == 8:
            # These formulas have fixed tables. Compare all 64 ordered
            # cells here, including signs, and leave the independent checks
            # of the expanded and fused formulas to Multiplication.verify().
            for table, rule in (
                (OCTONION_TABLE, OCTONION),
                (SPLIT_OCTONION_TABLE, SPLIT_OCTONION),
            ):
                if all(
                    cells.get((i, j)) == ((k, sign),)
                    for i, row in enumerate(table)
                    for j, (sign, k) in enumerate(row)
                ):
                    return rule
        candidates = {
            2: (_COMPLEX,),
            4: (_H, _HS),
            8: (_CD_SPLIT,),
        }
        for rule in candidates.get(n, ()):
            if rule.matches(d, cells):
                return rule
        if n >= 2 and n & (n - 1) == 0:
            if all(c == ((i ^ j, 1),) for (i, j), c in cells.items()):
                return _xor(n)
            if all(c == (((i + j) % n, 1),) for (i, j), c in cells.items()):
                return _cyclic(n)
            if n >= 8:
                doubled = _doubling(n, cells)
                if doubled is not None:
                    return doubled
    for width in range(2, n // 2 + 1):
        if n % width == 0:
            factors = _tensor_factors(width, d, cells)
            if factors is not None:
                a, b = factors
                return tensor(discover(n // width, d, a), discover(width, d, b))
    if full and d == 1 and n >= 4 and n & (n - 1) == 0:
        clifford = _clifford(n, cells)
        if clifford is not None:
            return clifford
    return _polarize(n, d, cells)
