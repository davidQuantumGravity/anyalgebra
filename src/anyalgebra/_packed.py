"""Exact signed Kronecker substitution and bounded packed residuals."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations_with_replacement
import struct

from anyalgebra._bilinear import IntCells

_UNSIGNED = {1: "B", 2: "H", 4: "I", 8: "Q"}


def pack(x: Sequence[int], width: int) -> int:
    """Evaluate signed digits at B = 256**width, with |digit| < B/2."""
    code = _UNSIGNED.get(width)
    if code is not None:
        # Offset all digits at once. Subtracting the same integer bias
        # after conversion handles borrows from negative coefficients.
        half = 1 << (8 * width - 1)
        raw = struct.pack(f"<{len(x)}{code}", *[t + half for t in x])
        bias = half.to_bytes(width, "little") * len(x)
        return int.from_bytes(raw, "little") - int.from_bytes(bias, "little")
    zero = bytes(width)
    positive = b"".join(t.to_bytes(width, "little") if t > 0 else zero for t in x)
    negative = b"".join((-t).to_bytes(width, "little") if t < 0 else zero for t in x)
    return int.from_bytes(positive, "little") - int.from_bytes(negative, "little")


def unpack(value: int, size: int, width: int, *, cyclic: bool = False) -> Iterator[int]:
    """Unpack signed digits after adding a half-slot bias to every digit."""
    half = 1 << (8 * width - 1)
    value += int.from_bytes(half.to_bytes(width, "little") * size, "little")
    if cyclic:
        # B^n = 1 modulo B^n-1. A signed high half needs at most one
        # correction because each input occupies at most n base-B digits.
        shift = 8 * width * size
        mask = (1 << shift) - 1
        value = (value & mask) + (value >> shift)
        if value < 0:
            value += mask
        if value >= mask:
            value -= mask
    raw = value.to_bytes(size * width, "little")
    code = _UNSIGNED.get(width)
    if code is not None:
        for digit in struct.unpack(f"<{size}{code}", raw):
            yield digit - half
        return
    for i in range(0, len(raw), width):
        yield int.from_bytes(raw[i : i + width], "little") - half


def cyclic(n: int, a: dict[int, int], b: dict[int, int]) -> Iterator[int] | None:
    """Fold one wide integer product in the cyclic algebra Z[t]/(t^n-1)."""
    if (
        max(map(int.bit_length, a.values())) + max(map(int.bit_length, b.values()))
        > 256
    ):
        return None
    x = [a.get(i, 0) for i in range(n)]
    y = [b.get(i, 0) for i in range(n)]
    bound = min(
        sum(map(abs, x)) * max(map(abs, y)), sum(map(abs, y)) * max(map(abs, x))
    )
    if not bound:
        return iter(())
    # Strictly |c| < B/2 - 1, so the biased integer is never B^n - 1.
    width = ((2 * bound + 2).bit_length() + 7) // 8
    if width * n > 65_536:
        return None
    return unpack(pack(x, width) * pack(y, width), n, width, cyclic=True)


def jordan(n: int, cells: IntCells) -> bool | None:
    """Pack all n² entries of [R_c, L_k] into one signed polynomial value.

    If sum_k |d C_ij^k| <= M, an associator coefficient is <= 2 M². A
    linearized Jordan coefficient is <= 12 M³. Base B above this bound
    detects zero exactly, even for signed digits (reduce mod B and repeat).
    """
    bound = max((sum(abs(c) for _, c in v) for v in cells.values()), default=0)
    width = max(1, (12 * bound**3).bit_length())
    if width * n**4 > 64_000_000:
        return None
    unique = (
        set(cells.values())
        if all(terms == cells.get((b, a)) for (a, b), terms in cells.items())
        else set()
    )
    symmetric = bool(unique) and width * n**3 * len(unique) <= 32_000_000
    # Evaluate e_k*y and y*e_c on y_j = B^j.
    left = [[0] * n for _ in range(n)]
    right = [[0] * n for _ in range(n)]
    for (a, b), terms in cells.items():
        for out, v in terms:
            left[a][out] += v << (width * b)
            if not symmetric:
                right[b][out] += v << (width * a)
    # Encode the r-th output of a map at exponent n*r.
    assoc = [[0] * n for _ in range(n)]
    if symmetric:
        # R_b = L_b. Build each composition once and antisymmetrize,
        # then reuse repeated columns of L_{ab}. The common factor two
        # in ab+ba cancels. Bound the expanded columns separately above.
        sources = [
            [(h, column[a]) for h, column in enumerate(left) if column[a]]
            for a in range(n)
        ]
        for (a, b), terms in cells.items():
            row = assoc[b]
            for out, v in terms:
                shift = width * n * out
                for h, code in sources[a]:
                    row[h] += (v * code) << shift
        for a in range(n):
            assoc[a][a] = 0
            for b in range(a):
                delta = assoc[b][a] - assoc[a][b]
                assoc[a][b], assoc[b][a] = delta, -delta
        columns = {
            cell: [sum(v * assoc[k][h] for k, v in cell) for h in range(n)]
            for cell in unique
        }
        zero = [0] * n
        products = [[zero] * n for _ in range(n)]
        for (a, b), terms in cells.items():
            products[a][b] = columns[terms]
        for a, b, c in combinations_with_replacement(range(n), 3):
            if products[a][b][c] + products[b][c][a] + products[a][c][b]:
                return False
        return True
    for (a, b), terms in cells.items():
        for out, v in terms:
            shift = width * n * out
            for h in range(n):
                if left[h][a]:
                    assoc[h][b] += (v * left[h][a]) << shift
                if right[h][b]:
                    assoc[a][h] -= (v * right[h][b]) << shift
    # L_{a*b+b*a}. Each unordered triple uses exactly three packed maps.
    pairs: dict[tuple[int, int], dict[int, int]] = {}
    for (a, b), terms in cells.items():
        key = (min(a, b), max(a, b))
        found = pairs.setdefault(key, {})
        for k, v in terms:
            found[k] = found.get(k, 0) + (2 if a == b else 1) * v
    squares: list[list[tuple[tuple[int, list[int]], ...]]] = [
        [()] * n for _ in range(n)
    ]
    for (a, b), data in pairs.items():
        squares[a][b] = tuple((v, assoc[k]) for k, v in data.items() if v)
    for a, b, c in combinations_with_replacement(range(n), 3):
        t = 0
        for v, col in squares[a][b]:
            t += v * col[c]
        for v, col in squares[b][c]:
            t += v * col[a]
        for v, col in squares[a][c]:
            t += v * col[b]
        if t:
            return False
    return True
