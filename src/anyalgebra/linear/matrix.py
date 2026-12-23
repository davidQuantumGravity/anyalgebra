"""Neutral exact finite matrices with explicit literal entry-parent ownership.

Entry parents supply ``element(value)``; owned entries supply explicit ``add``
and ``multiply`` methods.  Algebra adapters with operations separate from values
and determinant/inverse/rank semantics are intentionally deferred.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from anyalgebra._denominators import denominator, integers
from anyalgebra.core.domains import QQ, ZZ, _IntegerElement, _RationalElement
from anyalgebra.core.errors import AnyAlgebraError

_MAX_AXIS = 512
_MAX_CELLS = 65_536
_MAX_MULTIPLICATION_WORK = 65_536


class MatrixDefinitionError(AnyAlgebraError, ValueError):
    def __init__(
        self,
        reason: str,
        *,
        kind: str | None = None,
        observed: int | None = None,
        maximum: int | None = None,
    ) -> None:
        self.reason, self.kind, self.observed, self.maximum = (
            reason,
            kind,
            observed,
            maximum,
        )
        suffix = (
            ""
            if kind is None
            else f"; kind={kind}; observed={observed}; maximum={maximum}"
        )
        super().__init__(f"invalid matrix definition: {reason}{suffix}")


def _name(error: Exception) -> str:
    name = type(error).__name__
    return name if type(name) is str and name.isidentifier() else "exception"


def _number(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise MatrixDefinitionError(f"{field} must be a non-negative built-in int")
    if value > _MAX_AXIS:
        raise MatrixDefinitionError(
            f"{field} exceeds maximum {_MAX_AXIS}",
            kind="axis",
            observed=value,
            maximum=_MAX_AXIS,
        )
    return value


def _parent(value: object) -> object:
    failure = None
    if isinstance(value, type):
        raise MatrixDefinitionError("entry_parent must supply callable element(value)")
    try:
        capability = getattr(value, "element", None)
    except Exception as error:
        capability = None
        failure = _name(error)
    if failure is not None or not callable(capability):
        raise MatrixDefinitionError("entry_parent must supply callable element(value)")
    return value


def _snapshot(value: object, maximum: int, field: str) -> tuple[object, ...]:
    if isinstance(value, str | bytes | Mapping):
        raise MatrixDefinitionError(f"{field} must be an iterable")
    failure = None
    try:
        iterator = iter(cast(Iterable[object], value))
    except Exception as error:
        iterator = None
        failure = _name(error)
    if failure is not None:
        raise MatrixDefinitionError(f"{field} could not be iterated ({failure})")
    assert iterator is not None
    result = []
    for _ in range(maximum + 1):
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception as error:
            failure = _name(error)
            break
        result.append(item)
    if failure is not None:
        raise MatrixDefinitionError(f"{field} could not be iterated ({failure})")
    if len(result) > maximum:
        raise MatrixDefinitionError(
            f"{field} exceeds its declared bound",
            kind=field,
            observed=len(result),
            maximum=maximum,
        )
    return tuple(result)


def _owned(value: object, parent: object) -> bool:
    try:
        return cast(Any, value).parent is parent
    except Exception:
        return False


def _call(
    entry: object, method: str, argument: object, parent: object, stage: str
) -> object:
    failure = None
    try:
        result = getattr(entry, method)(argument)
    except Exception as error:
        result = None
        failure = _name(error)
    if failure is not None or not _owned(result, parent):
        raise MatrixDefinitionError(f"{stage} failed ({failure or 'foreign-result'})")
    return result


_Entries = tuple[tuple[object, ...], ...]


def _integer_rows(
    rows: _Entries, parent: object
) -> tuple[list[tuple[int, ...]], list[int]] | None:
    """Give each row its own denominator, with no promotion between parents."""
    kind = _IntegerElement if parent is ZZ() else _RationalElement
    for row in rows:
        for x in row:
            if type(x) is not kind:
                return None
    if parent is ZZ():
        return [
            tuple(x.value for x in row)
            for row in cast(tuple[tuple[_IntegerElement, ...], ...], rows)
        ], [1] * len(rows)
    numerators, divisors = [], []
    for rational_row in cast(tuple[tuple[_RationalElement, ...], ...], rows):
        values = [entry.value for entry in rational_row]
        d = denominator(values)
        if d is None:
            return None
        numerators.append(integers(values, d))
        divisors.append(d)
    return numerators, divisors


def _scalar_product(left: _Entries, right: _Entries, parent: object) -> _Entries | None:
    """Accumulate each output before dividing by its row and column scales."""
    a = _integer_rows(left, parent)
    b = _integer_rows(tuple(zip(*right, strict=True)), parent)
    if a is None or b is None:
        return None
    rows, dr = a
    columns, dc = b
    sparse = [
        [(j, t) for j, t in enumerate(row) if t] for row in zip(*columns, strict=True)
    ]
    result: list[tuple[object, ...]] = []
    # These literal elements are immutable and all share the same parent.
    zero = ZZ().element(0) if parent is ZZ() else QQ().element(0)
    for i, row in enumerate(rows):
        output = [0] * len(columns)
        for k, x in enumerate(row):
            if x:
                for j, y in sparse[k]:
                    output[j] += x * y
        if parent is ZZ():
            result.append(tuple(ZZ().element(t) if t else zero for t in output))
        else:
            result.append(
                tuple(
                    QQ().element((t, dr[i] * dc[j])) if t else zero
                    for j, t in enumerate(output)
                )
            )
    return tuple(result)


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class MatrixSpace:
    rows: int
    columns: int
    entry_parent: object
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, rows: object, columns: object, entry_parent: object) -> None:
        if type(self) is not MatrixSpace:
            raise MatrixDefinitionError("factory requires exact MatrixSpace")
        row, column = _number(rows, "rows"), _number(columns, "columns")
        if row * column > _MAX_CELLS:
            raise MatrixDefinitionError(
                "shape exceeds cell limit",
                kind="cells",
                observed=row * column,
                maximum=_MAX_CELLS,
            )
        object.__setattr__(self, "rows", row)
        object.__setattr__(self, "columns", column)
        object.__setattr__(self, "entry_parent", _parent(entry_parent))

    @classmethod
    def from_shape(
        cls, rows: object, columns: object, entry_parent: object
    ) -> MatrixSpace:
        if cls is not MatrixSpace:
            raise MatrixDefinitionError("factory requires exact MatrixSpace")
        return cls(rows, columns, entry_parent)

    def element(self, entries: object) -> Matrix:
        rows = _snapshot(entries, self.rows, "rows")
        if len(rows) != self.rows:
            raise MatrixDefinitionError("wrong number of rows")
        raw = []
        for i, row in enumerate(rows):
            values = _snapshot(row, self.columns, f"row {i}")
            if len(values) != self.columns:
                raise MatrixDefinitionError(f"row {i} has wrong number of columns")
            raw.append(values)
        # Structural preflight above completes before parent.element can run.
        normalized = []
        for i, row in enumerate(raw):
            output = []
            for j, item in enumerate(row):
                failure = None
                try:
                    entry = cast(Any, self.entry_parent).element(item)
                except Exception as error:
                    entry = None
                    failure = _name(error)
                if failure is not None or not _owned(entry, self.entry_parent):
                    raise MatrixDefinitionError(
                        f"entry ({i}, {j}) construction failed "
                        f"({failure or 'foreign-result'})"
                    )
                output.append(entry)
            normalized.append(tuple(output))
        return Matrix._create(self, tuple(normalized))

    def zero(self) -> Matrix:
        return self.element(
            tuple(tuple(0 for _ in range(self.columns)) for _ in range(self.rows))
        )

    def __eq__(self, other: object) -> bool:
        return self is other

    def __repr__(self) -> str:
        return f"MatrixSpace(rows={self.rows}, columns={self.columns})"


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class Matrix:
    parent: MatrixSpace
    entries: tuple[tuple[object, ...], ...]
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise MatrixDefinitionError("use MatrixSpace.element")

    @classmethod
    def _create(
        cls, parent: MatrixSpace, entries: tuple[tuple[object, ...], ...]
    ) -> Matrix:
        if cls is not Matrix:
            raise MatrixDefinitionError("factory requires exact Matrix")
        value = object.__new__(cls)
        object.__setattr__(value, "parent", parent)
        object.__setattr__(value, "entries", entries)
        return value

    def entry(self, row: object, column: object) -> object:
        if (
            type(row) is not int
            or type(column) is not int
            or row < 0
            or column < 0
            or row >= self.parent.rows
            or column >= self.parent.columns
        ):
            raise MatrixDefinitionError("entry index is outside matrix bounds")
        return self.entries[row][column]

    def transpose(self) -> Matrix:
        space = (
            self.parent
            if self.parent.rows == self.parent.columns
            else MatrixSpace(
                self.parent.columns, self.parent.rows, self.parent.entry_parent
            )
        )
        return Matrix._create(
            space,
            tuple(
                tuple(self.entries[i][j] for i in range(self.parent.rows))
                for j in range(self.parent.columns)
            ),
        )

    def add(self, other: object) -> Matrix:
        if type(other) is not Matrix or other.parent is not self.parent:
            raise MatrixDefinitionError(
                "addition requires the literal same MatrixSpace"
            )
        return Matrix._create(
            self.parent,
            tuple(
                tuple(
                    _call(
                        entry,
                        "add",
                        other.entries[i][j],
                        self.parent.entry_parent,
                        "addition",
                    )
                    for j, entry in enumerate(row)
                )
                for i, row in enumerate(self.entries)
            ),
        )

    def negate(self) -> Matrix:
        """Return the entrywise additive inverse in the same matrix space."""
        rows = []
        for row in self.entries:
            cells = []
            for entry in row:
                failure = None
                try:
                    result = cast(Any, entry).negate()
                except Exception as error:
                    result = None
                    failure = _name(error)
                if failure is not None or not _owned(result, self.parent.entry_parent):
                    raise MatrixDefinitionError(
                        f"negation failed ({failure or 'foreign-result'})"
                    )
                cells.append(result)
            rows.append(tuple(cells))
        return Matrix._create(self.parent, tuple(rows))

    def subtract(self, other: object) -> Matrix:
        """Return the entrywise difference within the literal same space."""
        if type(other) is not Matrix or other.parent is not self.parent:
            raise MatrixDefinitionError(
                "subtraction requires the literal same MatrixSpace"
            )
        return Matrix._create(
            self.parent,
            tuple(
                tuple(
                    _call(
                        entry,
                        "subtract",
                        other.entries[i][j],
                        self.parent.entry_parent,
                        "subtraction",
                    )
                    for j, entry in enumerate(row)
                )
                for i, row in enumerate(self.entries)
            ),
        )

    def scale(self, scalar: object) -> Matrix:
        """Multiply every entry on the right by one entry-parent scalar.

        A raw literal enters through the entry parent's own constructor.
        """
        parent = self.parent.entry_parent
        if not _owned(scalar, parent):
            failure = None
            try:
                scalar = cast(Any, parent).element(scalar)
            except Exception as error:
                failure = _name(error)
            if failure is not None or not _owned(scalar, parent):
                raise MatrixDefinitionError(
                    f"scalar construction failed ({failure or 'foreign-result'})"
                )
        if (
            parent is ZZ()
            and type(scalar) is _IntegerElement
            and all(type(x) is _IntegerElement for row in self.entries for x in row)
        ):
            factor = scalar.value
            return Matrix._create(
                self.parent,
                tuple(
                    tuple(
                        ZZ().element(cast(_IntegerElement, x).value * factor)
                        for x in row
                    )
                    for row in self.entries
                ),
            )
        return Matrix._create(
            self.parent,
            tuple(
                tuple(
                    _call(entry, "multiply", scalar, parent, "scaling") for entry in row
                )
                for row in self.entries
            ),
        )

    def __add__(self, other: object) -> Matrix:
        return self.add(other)

    def __sub__(self, other: object) -> Matrix:
        return self.subtract(other)

    def __neg__(self) -> Matrix:
        return self.negate()

    def __matmul__(self, other: object) -> Matrix:
        return self.matmul(other)

    def matmul(self, other: object) -> Matrix:
        if type(other) is not Matrix:
            raise MatrixDefinitionError("matmul requires an exact Matrix")
        if self.parent.entry_parent is not other.parent.entry_parent:
            raise MatrixDefinitionError("matmul requires the literal same entry parent")
        if self.parent.columns != other.parent.rows:
            raise MatrixDefinitionError("matrix multiplication shape mismatch")
        output_cells = self.parent.rows * other.parent.columns
        if output_cells > _MAX_CELLS:
            raise MatrixDefinitionError(
                "matmul output shape exceeds cell limit",
                kind="cells",
                observed=output_cells,
                maximum=_MAX_CELLS,
            )
        work = self.parent.rows * other.parent.columns * self.parent.columns
        if work > _MAX_MULTIPLICATION_WORK:
            raise MatrixDefinitionError(
                "matmul exceeds work limit",
                kind="work",
                observed=work,
                maximum=_MAX_MULTIPLICATION_WORK,
            )
        if (self.parent.rows, self.parent.columns) == (
            self.parent.rows,
            other.parent.columns,
        ):
            space = self.parent
        elif (other.parent.rows, other.parent.columns) == (
            self.parent.rows,
            other.parent.columns,
        ):
            space = other.parent
        else:
            space = MatrixSpace(
                self.parent.rows, other.parent.columns, self.parent.entry_parent
            )
        if space.entry_parent is QQ() or space.entry_parent is ZZ():
            if not work:
                return space.zero()
            entries = _scalar_product(self.entries, other.entries, space.entry_parent)
            if entries is not None:
                return Matrix._create(space, entries)
        rows = []
        for i in range(space.rows):
            row = []
            for j in range(space.columns):
                if self.parent.columns == 0:
                    failure = None
                    try:
                        total = cast(Any, space.entry_parent).element(0)
                    except Exception as error:
                        total = None
                        failure = _name(error)
                    if failure is not None or not _owned(total, space.entry_parent):
                        raise MatrixDefinitionError(
                            f"zero construction failed ({failure or 'foreign-result'})"
                        )
                else:
                    total = _call(
                        self.entries[i][0],
                        "multiply",
                        other.entries[0][j],
                        space.entry_parent,
                        "multiplication",
                    )
                    for k in range(1, self.parent.columns):
                        total = _call(
                            total,
                            "add",
                            _call(
                                self.entries[i][k],
                                "multiply",
                                other.entries[k][j],
                                space.entry_parent,
                                "multiplication",
                            ),
                            space.entry_parent,
                            "addition",
                        )
                row.append(total)
            rows.append(tuple(row))
        return Matrix._create(space, tuple(rows))

    multiply = matmul

    def __eq__(self, other: object) -> bool:
        if type(other) is not Matrix or self.parent is not other.parent:
            return False
        for left_row, right_row in zip(self.entries, other.entries, strict=True):
            for left, right in zip(left_row, right_row, strict=True):
                if left is right:
                    continue
                try:
                    equal = left == right
                except Exception:
                    return False
                if type(equal) is not bool or not equal:
                    return False
        return True

    def __repr__(self) -> str:
        return f"Matrix(rows={self.parent.rows}, columns={self.parent.columns})"
