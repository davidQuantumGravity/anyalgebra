"""Integer transforms for the standard real-sign Cayley-Dickson tower.

Starting from the alternating recursion in Lemley, arXiv:2609.11588v5,
sections 2-3, keep both children in transformed coordinates. Reuse the
diagonal products in each ancestor. See docs/guides/tower-products.md.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cache, lru_cache
from operator import add, itemgetter, mul, neg, sub

from anyalgebra._bilinear import OCTONION, Formula, Vector, _COMPLEX, _H


@lru_cache(maxsize=7)
def _phase_indices(
    n: int,
) -> tuple[itemgetter[Vector], itemgetter[Vector], itemgetter[Vector]]:
    """Gather the rotation from (a, b) followed by just the needed negations."""
    real, imag, negative = [], [], []
    for i in range(n):
        phase = (i + 1).bit_count() % 4
        j, k = (n + i, i) if phase % 2 else (i, n + i)
        if phase in (1, 2):
            negative.append(j)
            j = 2 * n + len(negative) - 1
        if phase >= 2:
            negative.append(k)
            k = 2 * n + len(negative) - 1
        real.append(j)
        imag.append(k)
    return itemgetter(*real), itemgetter(*imag), itemgetter(*negative)


def _rotate(a: Vector, b: Vector, *, inverse: bool = False) -> tuple[Vector, Vector]:
    """Multiply coordinate j by i**popcount(j), or undo that basis change."""
    if len(a) == 7:
        # At dimension 16 the phases are i, i, -1, i, -1, -1, -i.
        a1, a2, a3, a4, a5, a6, a7 = a
        b1, b2, b3, b4, b5, b6, b7 = b
        if inverse:
            return (b1, b2, -a3, b4, -a5, -a6, -b7), (-a1, -a2, -b3, -a4, -b5, -b6, a7)
        return (-b1, -b2, -a3, -b4, -a5, -a6, b7), (a1, a2, -b3, a4, -b5, -b6, -a7)
    if 15 <= len(a) <= 1023:
        # Only the seven sizes 2**k - 1 in this range retain indices.
        # Swapping real and imaginary parts before and after a rotation
        # gives its inverse. Both directions therefore share one layout.
        first, second, negative = _phase_indices(len(a))
        source = b + a if inverse else a + b
        values = source + tuple(map(neg, negative(source)))
        if inverse:
            return second(values), first(values)
        return first(values), second(values)
    real, imag = [], []
    for j, (u, v) in enumerate(zip(a, b, strict=True), 1):
        phase = (-j.bit_count() if inverse else j.bit_count()) % 4
        if phase % 2:
            u, v = -v, u
        real.append(-u if phase >= 2 else u)
        imag.append(-v if phase >= 2 else v)
    return tuple(real), tuple(imag)


def _transform(v: list[int]) -> list[int]:
    """Walsh transforms on equal-lowest-set-bit classes. Reserve slot 0."""
    # Fuse the first two stages. Each eight-slot block transforms the
    # odd indices together and the two indices congruent to 2 modulo 4.
    for i in range(1, len(v), 8):
        a, b, c, d, e, f, g = v[i : i + 7]
        a, c, e, g = a + c, a - c, e + g, e - g
        v[i : i + 7] = a + e, b + f, c + g, d, a - e, b - f, c - g
    h = 8
    while h < len(v):
        for start in range(0, len(v), 2 * h):
            if h >= 64:
                # At long strides, bulk additions outweigh two short slices.
                mid = start + h
                x, y = v[start + 1 : mid], v[mid + 1 : mid + h]
                v[start + 1 : mid] = map(add, x, y)
                v[mid + 1 : mid + h] = map(sub, x, y)
                continue
            for i in range(start + 1, start + h):
                a, b = v[i], v[i + h]
                v[i], v[i + h] = a + b, a - b
        h *= 2
    return v


def _parts(x: Vector, left: bool) -> tuple[list[int], list[int], list[int], int]:
    h = len(x) // 2
    real, imag = _rotate(x[1:h], x[h + 1 :])
    p = _transform([x[0], *real])
    q = _transform([-x[h] if left else x[h], *imag])
    t = list(map(add, p, q))
    # The third diagonal at zero supplies the off-diagonal x0 * y_h.
    scalar, t[0] = t[0], p[0] if left else q[0]
    return p, q, t, scalar


def _minor_indices(n: int) -> Iterator[tuple[int, int]]:
    h = 2
    while h < n:
        for start in range(0, n, 2 * h):
            mid = start + h
            for i in range(1, h):
                yield start + i, mid
                yield mid + i, mid
                yield start + i, mid + h - i
        h *= 2


@cache
def _gather(n: int) -> tuple[itemgetter[tuple[int, ...]], itemgetter[tuple[int, ...]]]:
    # Only small fixed dimensions use the precomputed gather indices.
    j, k = zip(*_minor_indices(n), strict=True)
    return itemgetter(*j), itemgetter(*k)


def _encode(x: Vector, left: bool) -> Vector:
    """Independent input transform for tensor products and matrix dot products."""
    p, q, t, scalar = _parts(x, left)
    n = len(p)
    encoded: list[int] = []
    for part in (p, q, t):
        encoded.extend(part)
        if n == 8:
            # The fifteen pairs from _minor_indices(8), in node order.
            _, a, b, c, d, e, f, g = part
            if left:
                encoded.extend((a + b, c + b, a + c, e + f, g + f, e + g))
                encoded.extend(
                    (a + d, e + d, a + g, b + d, f + d, b + f, c + d, g + d, c + e)
                )
            else:
                encoded.extend((b - a, b - c, c - a, f - e, f - g, g - e))
                encoded.extend(
                    (d - a, d - e, g - a, d - b, d - f, f - b, d - c, d - g, e - c)
                )
        elif n <= 64:
            first, second = _gather(n)
            encoded.extend(map(add if left else sub, second(part), first(part)))
        elif left:
            encoded.extend(part[j] + part[k] for j, k in _minor_indices(n))
        else:
            encoded.extend(part[k] - part[j] for j, k in _minor_indices(n))
    encoded.append(q[0] if left else p[0])
    for i in range(1, n):
        encoded.extend(
            (t[i] if left else p[i] - q[i], p[0] + p[i], q[0] + q[i], scalar + t[i])
        )
    return tuple(encoded)


def _cross(
    diag: Sequence[int],
    products: Iterator[int] | None,
    x: Sequence[int] = (),
    y: Sequence[int] = (),
) -> list[int]:
    """Compute the transformed alternating product scaled by lowbit(i).

    Read the three minor products from a linear transform, or calculate
    them in place. All three indices share the same lowest set bit. The
    weight cancels the denominator h at the middle of each block.
    """
    n = len(diag)
    out = [0] * n
    # At a leaf the two child cross products vanish. Initialize the
    # three signed minors directly, without adding any zero terms.
    for j in range(1, n, 4):
        mid, k = j + 1, j + 2
        if products is None:
            a, b = x[mid], y[mid]
            p = (x[j] + a) * (b - y[j])
            q = (x[k] + a) * (b - y[k])
            t = (x[j] + x[k]) * (y[k] - y[j])
        else:
            p, q, t = next(products), next(products), next(products)
        out[j] = p - diag[mid] + diag[j]
        out[mid] = diag[k] - t - diag[j]
        out[k] = diag[mid] - q - diag[k]
    # Independently encoded products arrive in index order.
    stride = 2 if products is None else 1
    h = 4
    while h < n:
        for start in range(0, n, 2 * h):
            mid = start + h
            ab = diag[mid]
            total = 0
            if products is None:
                a, b = x[mid], y[mid]
                # The butterflies in a block have disjoint destinations.
                # On the fused path group the odd indices (weight one)
                # together, avoiding three scalar multiplications each.
                for i in range(1, h, 2):
                    j, k, r = start + i, mid + i, mid + h - i
                    p = (x[j] + a) * (b - y[j])
                    q = (x[k] + a) * (b - y[k])
                    t = (x[j] + x[r]) * (y[r] - y[j])
                    total -= t + diag[j] - diag[r]
                    out[j], out[k] = (
                        p - ab + diag[j] + out[k],
                        out[j] - (q - ab + diag[k]),
                    )
            for i in range(stride, h, stride):
                j, k, r = start + i, mid + i, mid + h - i
                if products is None:
                    p = (x[j] + a) * (b - y[j])
                    q = (x[k] + a) * (b - y[k])
                    t = (x[j] + x[r]) * (y[r] - y[j])
                else:
                    p, q, t = next(products), next(products), next(products)
                w = i & -i
                total -= w * (t + diag[j] - diag[r])
                out[j], out[k] = (
                    w * (p - ab + diag[j]) + out[k],
                    out[j] - w * (q - ab + diag[k]),
                )
            out[mid] = total
        h *= 2
    return out


def _recover(
    pv: Sequence[int],
    qw: Sequence[int],
    tu: Sequence[int],
    c1: list[int],
    c2: list[int],
    c3: list[int],
    qp: int,
    tail: Iterator[tuple[int, int, int, int]],
) -> Vector:
    """Recover scalar, symmetric and alternating terms at common scale h/2."""
    h = len(pv)
    lr, li = pv[0] - qw[0], tu[0] + qp
    sr, si = pv[0] + qw[0], tu[0] - qp
    dot = wedge = 0
    first, second = [0] * h, [0] * h
    for i, (area, a, b, c) in enumerate(tail, 1):
        j = h - i
        weight = i & -i
        pair = pv[i] + qw[i]
        dot += weight * pair
        wedge += weight * (area - pv[i] + qw[i])
        first[i] = weight * (a - b - lr - pv[i] + qw[i]) - c1[j] + c2[j]
        second[i] = weight * (c - a - b - li - tu[i] + pair) + c3[j] - c1[j] - c2[j]
    left, right = _rotate(
        tuple(_transform(first)[1:]), tuple(_transform(second)[1:]), inverse=True
    )
    return ((h // 2) * sr - dot, *left, (h // 2) * si + wedge, *right)


def _decode(h: int, values: Vector) -> Vector:
    products = iter(values)
    pv = [next(products) for _ in range(h)]
    c1 = _cross(pv, products)
    qw = [next(products) for _ in range(h)]
    c2 = _cross(qw, products)
    tu = [next(products) for _ in range(h)]
    c3 = _cross(tu, products)
    qp = next(products)
    tail = (
        (next(products), next(products), next(products), next(products))
        for _ in range(1, h)
    )
    return _recover(pv, qw, tu, c1, c2, c3, qp, tail)


def _dense(x: Vector, y: Vector) -> Vector:
    """Fuse encoding and reconstruction for O(n) live scalar slots."""
    p, q, t, s = _parts(x, True)
    v, w, u, r = _parts(y, False)
    pv = list(map(mul, p, v))
    qw = list(map(mul, q, w))
    tu = list(map(mul, t, u))
    c1 = _cross(pv, None, p, v)
    c2 = _cross(qw, None, q, w)
    c3 = _cross(tu, None, t, u)
    tail = (
        (
            t[i] * (v[i] - w[i]),
            (p[0] + p[i]) * (v[0] + v[i]),
            (q[0] + q[i]) * (w[0] + w[i]),
            (s + t[i]) * (r + u[i]),
        )
        for i in range(1, len(p))
    )
    return _recover(pv, qw, tu, c1, c2, c3, q[0] * v[0], tail)


@cache
def standard(n: int) -> Formula:
    """Formula for the ordinary real-sign tower, n a positive power of two."""
    if n == 1:
        return Formula("scalar", 1, 1, 0, 0, 1, tuple, tuple, tuple)
    if n == 2:
        return _COMPLEX
    if n == 4:
        return _H
    if n == 8:
        return OCTONION

    h = n // 2
    # One butterfly for every pair of noncentral positions in a node.
    butterflies = h * (h.bit_length() - 1) // 2 - h + 1
    return Formula(
        "sedenion" if n == 16 else "cayley-dickson",
        n,
        3 * (h + 3 * butterflies) + 4 * h - 3,
        26 * butterflies + 2 * h + 7 * (h - 1),
        31 * butterflies - 9 * (h // 4) + 19 * (h - 1) + 6,
        h // 2,
        lambda x: _encode(x, True),
        lambda y: _encode(y, False),
        lambda values: _decode(h, values),
        _dense,
    )
