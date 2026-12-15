"""Fixtures of the evaluator tests. Outputs go under ``outputs/pytest/`` (gitignored).

These tests live inside ``pcharness/eval`` (so the package can be removed as one folder) and therefore do not see
the repo's ``tests/conftest.py``; ``run_dir`` is repeated here with the same behaviour.
"""

import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]  # the repo root (this file: pcharness/eval/tests/)


@pytest.fixture
def run_dir(request) -> Path:
    """A fresh, empty directory ``outputs/pytest/<test id>/`` inside the repository (never pytest's ``tmp_path``)."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)[-120:]
    d = REPO / "outputs" / "pytest" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


@pytest.fixture
def bench_data(run_dir, monkeypatch):
    """The hand-made original-format benchmark files (``bench_fixtures``) as the active data profile; the loaders'
    and the vertex ground truth's caches are cleared before and after."""
    from bench_fixtures import use_fixture

    from pcharness.eval.bench import loaders
    from pcharness.eval.bench.gt import load_scannet_vertex_gt

    load_scannet_vertex_gt.cache_clear()
    info = use_fixture(run_dir, monkeypatch)
    yield info
    loaders._cached.cache_clear()
    load_scannet_vertex_gt.cache_clear()
