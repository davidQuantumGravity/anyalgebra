"""Shared polarization for compact and split Albert multiplication.

Use diagonal-first coordinates (a,b,c,p,q,r) with upper edges 12,13,23.
The three off-diagonal cross terms come from one trilinear form
T(p,r,q) = <p r,q>. Its cyclic adjoints use the composition norm, whose
inverse is the same diagonal sign matrix. All calculations are integral.
"""

from __future__ import annotations

from functools import cache
from operator import mul

from anyalgebra._bilinear import Formula, IntCells, Vector, _walsh, octonion_signs
from anyalgebra.fixtures.composition import OCTONION_TABLE, SPLIT_OCTONION_TABLE


def recognize(cells: IntCells) -> Formula | None:
    """Compare with the sparse coefficients of twice the Jordan product.

    Two cells select a candidate. Compare the complete tensor, including
    both orders and all missing cells, before accepting it.
    """
    split = cells.get((7, 7)) == ((0, -2), (1, -2))
    cd = split and cells.get((4, 23)) == ((16, 1),)
    if cells == coefficients(split=split, cd=cd):
        return albert(split=split, cd=cd)
    return None


def coefficients(*, split: bool = False, cd: bool = False) -> IntCells:
    """Return the ordered sparse cells of twice the product, diagonal first."""
    table = SPLIT_OCTONION_TABLE if split else OCTONION_TABLE
    eta = (1, 1, 1, 1, -1, -1, -1, -1) if split else (1,) * 8
    sign = (1, 1, 1, 1, 1, -1, -1, -1) if cd else (1,) * 8
    expected: IntCells = {(i, i): ((i, 2),) for i in range(3)}

    def pair(i: int, j: int, k: int, s: int) -> None:
        expected[i, j] = expected[j, i] = ((k, s),)

    for h, a, b in ((3, 0, 1), (11, 0, 2), (19, 1, 2)):
        for r, t in enumerate(eta):
            expected[h + r, h + r] = ((a, 2 * t), (b, 2 * t))
            pair(a, h + r, h + r, 1)
            pair(b, h + r, h + r, 1)
    for i, row in enumerate(table):
        for j, (s, k) in enumerate(row):
            s *= sign[i] * sign[j] * sign[k]
            pair(3 + i, 19 + j, 11 + k, s)
            pair(3 + i, 11 + k, 19 + j, s * eta[k] * eta[j])
            pair(19 + j, 11 + k, 3 + i, s * eta[k] * eta[i])
    return expected


def _signed(signs: Vector, x: Vector) -> Vector:
    return x if signs == (1,) * 8 else tuple(map(mul, signs, x))


@cache
def albert(*, split: bool = False, cd: bool = False) -> Formula:
    """Factor the Jordan product in the basis of jordan.hermitian(O, 3).

    For each Walsh term of T, four products of (A +/- B +/- C) with
    the corresponding right-hand sums recover all three cross terms.
    For the coordinate corrections, the diagonal products are already
    available and only the three pair sums are needed.
    """
    signs = octonion_signs(split=split, cd=cd)
    eta = (1, 1, 1, 1, -1, -1, -1, -1) if split else (1,) * 8
    # Differentiate T in each of its three slots. Each slot in turn
    # becomes an output, so raise its index with the corresponding eta.
    c_sign = _signed(eta, signs.output)
    p_out, r_out = _signed(eta, signs.left), _signed(eta, signs.right)
    corrections = tuple(
        (
            3 + i,
            19 + j,
            11 + k,
            64 * s * eta[k] * eta[i],
            64 * s * eta[k] * eta[j],
            64 * s,
        )
        for i, j, s, k in signs.corrections
    )

    def transforms(x: Vector) -> tuple[Vector, Vector, Vector]:
        return (
            _walsh(_signed(signs.left, x[3:11])),
            _walsh(_signed(signs.right, x[19:27])),
            _walsh(_signed(c_sign, x[11:19])),
        )

    def encode(x: Vector) -> Vector:
        a, b, c = x[:3]
        edges = (a + b, a + c, b + c)
        # The first 54 products give the three diagonal entries and
        # every contribution from a diagonal element to an edge.
        result = [*x, *edges]
        for h, t in zip((3, 11, 19), edges, strict=True):
            result.extend(x[i] + t for i in range(h, h + 8))
        for u, w, z in zip(*transforms(x), strict=True):
            plus, minus = u + w, u - w
            result.extend((plus + z, plus - z, minus + z, minus - z))
        for i, j, k, _, _, _ in corrections:
            result.extend((x[j] + x[k], x[i] + x[k], x[i] + x[j]))
        return tuple(result)

    def diagonal(v: Vector) -> list[int]:
        pt, qu, rv = (sum(_signed(eta, v[h : h + 8])) for h in (3, 11, 19))
        return [64 * (v[0] + pt + qu), 64 * (v[1] + pt + rv), 64 * (v[2] + qu + rv)]

    def add_cross_terms(
        result: list[int], dp: list[int], dr: list[int], dq: list[int]
    ) -> None:
        for h, s, values in ((3, p_out, dp), (19, r_out, dr), (11, signs.output, dq)):
            for i, z in enumerate(_signed(s, _walsh(tuple(values)))):
                result[h + i] += z

    def output(v: Vector) -> Vector:
        result = diagonal(v)
        # A factor 2 comes from symmetrization, 8 from Walsh inversion
        # and 4 from polarizing the three transformed cross terms.
        for h in range(24):
            result.append(32 * (v[30 + h] - v[3 + h] - v[27 + h // 8]))
        dp, dr, dq = [], [], []
        for t in range(54, 86, 4):
            a, b, c, d = v[t : t + 4]
            u, w = a - b, c - d
            dp.append(u - w)
            dr.append(u + w)
            dq.append((a + b) - (c + d))
        add_cross_terms(result, dp, dr, dq)
        for t, (i, j, k, u, w, z) in enumerate(corrections):
            offset = 86 + 3 * t
            result[i] += u * (v[offset] - v[j] - v[k])
            result[j] += w * (v[offset + 1] - v[i] - v[k])
            result[k] += z * (v[offset + 2] - v[i] - v[j])
        return tuple(result)

    def fused(x: Vector, y: Vector) -> Vector:
        # A single product only needs the first 27 products for reuse.
        # Consume the other polarized terms immediately, without building
        # both expanded inputs and the expanded product vector.
        v = tuple(map(mul, x, y))
        result = diagonal(v)
        for h, i, j in ((3, 0, 1), (11, 0, 2), (19, 1, 2)):
            a, b = x[i] + x[j], y[i] + y[j]
            ab = a * b
            for k in range(h, h + 8):
                result.append(32 * ((x[k] + a) * (y[k] + b) - v[k] - ab))
        dp, dr, dq = [], [], []
        for p, r, q, t, w, z in zip(*transforms(x), *transforms(y), strict=True):
            plus, minus = p + r, p - r
            high, low = t + w, t - w
            a, b = (plus + q) * (high + z), (plus - q) * (high - z)
            c, d = (minus + q) * (low + z), (minus - q) * (low - z)
            u, s = a - b, c - d
            dp.append(u - s)
            dr.append(u + s)
            dq.append((a + b) - (c + d))
        add_cross_terms(result, dp, dr, dq)
        for i, j, k, u, w, z in corrections:
            result[i] += u * ((x[j] + x[k]) * (y[j] + y[k]) - v[j] - v[k])
            result[j] += w * ((x[i] + x[k]) * (y[i] + y[k]) - v[i] - v[k])
            result[k] += z * ((x[i] + x[j]) * (y[i] + y[j]) - v[i] - v[j])
        return tuple(result)

    m = len(corrections)
    return Formula(
        "split-albert" if split else "albert",
        27,
        86 + 3 * m,
        2 * (147 + 3 * m),
        227 + 9 * m,
        64,
        encode,
        encode,
        output,
        fused,
    )
