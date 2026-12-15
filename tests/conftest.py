"""Shared pytest fixtures.

Tests must never write outside the repository, so use ``run_dir`` (under the gitignored ``outputs/``) instead of
pytest's ``tmp_path``.

The evaluator package (``pcharness.eval``) is optional. Tests here that also exercise it (e.g. the GUI's ground-truth
toggle on manifests the evaluator builds) carry ``@pytest.mark.needs_eval`` and are skipped when it is missing.
``PCH_HIDE_EVAL=1 pytest -q tests`` runs this suite as if the folder were deleted
(:mod:`pcharness.testing.hide_eval`).
"""

import importlib.util
import os
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

if os.environ.get("PCH_HIDE_EVAL") == "1":
    from pcharness.testing.hide_eval import hide

    hide()  # for the whole session; never restored


def _evaluator_present() -> bool:
    try:
        return importlib.util.find_spec("pcharness.eval") is not None
    except ImportError:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_eval: needs the optional evaluator package pcharness.eval")


def pytest_collection_modifyitems(config, items):
    if _evaluator_present():
        return
    skip = pytest.mark.skip(reason="the optional evaluator package pcharness.eval is not installed")
    for item in items:
        if item.get_closest_marker("needs_eval") is not None:
            item.add_marker(skip)


@pytest.fixture
def run_dir(request) -> Path:
    """A fresh, empty directory ``outputs/pytest/<test id>/`` inside the repository."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)[-120:]
    d = REPO / "outputs" / "pytest" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d
