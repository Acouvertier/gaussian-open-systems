"""Smoke test: every example notebook executes top to bottom. Slow; run with `pytest -m slow`."""
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(REPO.glob("notebooks/*.ipynb")) + sorted(REPO.glob("scripts/**/*.ipynb"))

TODO = "not implemented yet"


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_executes(path):
    """
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(nb, timeout=300, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}}).execute()
    Set MPLBACKEND=Agg (monkeypatch.setenv) so plots don't try to open windows.
    """
    pytest.skip(TODO)
