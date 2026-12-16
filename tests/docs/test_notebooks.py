"""The notebooks run without Jupyter and still print their stored outputs."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_ROOT = REPOSITORY_ROOT / "notebooks"
COLAB = (
    "https://colab.research.google.com/github/davidQuantumGravity/anyalgebra"
    "/blob/main/notebooks/"
)
NOTEBOOKS = (
    "01_octonions.ipynb",
    "02_your_own_structure.ipynb",
    "03_which_lie_algebra.ipynb",
    "04_e6_branching.ipynb",
    "05_chain_to_the_standard_model.ipynb",
)
# Building and identifying su(3, O) and sl(3, O) exactly takes about ten seconds.
SLOW = frozenset({"03_which_lie_algebra.ipynb"})


def _cells(name: str) -> list[dict[str, Any]]:
    document = json.loads((NOTEBOOK_ROOT / name).read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    cells: list[dict[str, Any]] = document["cells"]
    return cells


def _text(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "".join(value)


def _runnable(source: str) -> str | None:
    """Return the cell without IPython magics, or None for the Colab install."""
    if "google.colab" in source:
        return None
    lines = source.splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("%"))


def _stored_stream(cell: dict[str, Any]) -> str:
    return "".join(
        _text(output["text"])
        for output in cell["outputs"]
        if output["output_type"] == "stream" and output["name"] == "stdout"
    )


def test_the_notebook_folder_and_its_index_agree() -> None:
    found = sorted(path.name for path in NOTEBOOK_ROOT.glob("*.ipynb"))
    assert found == list(NOTEBOOKS)
    index = (NOTEBOOK_ROOT / "README.md").read_text(encoding="utf-8")
    for name in NOTEBOOKS:
        assert f"]({name})" in index, name


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name in SLOW else name
        for name in NOTEBOOKS
    ],
)
def test_notebook_runs_and_prints_its_stored_output(name: str) -> None:
    cells = _cells(name)
    assert cells[0]["cell_type"] == "markdown"
    assert f"({COLAB}{name})" in _text(cells[0]["source"])
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    assert "google.colab" in _text(code[0]["source"])

    namespace: dict[str, object] = {"__name__": "__notebook__"}
    for number, cell in enumerate(code):
        assert cell["execution_count"] is not None, f"{name}: cell {number} not run"
        assert not any(output["output_type"] == "error" for output in cell["outputs"])
        source = _runnable(_text(cell["source"]))
        if source is None:
            continue
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(source, f"{name}, code cell {number}", "exec"), namespace)
        assert printed.getvalue() == _stored_stream(cell), f"{name}: cell {number}"
