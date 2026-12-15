"""GT isolation: nothing outside pcharness/eval may import pcharness.eval. AST scan."""

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "pcharness"
EVAL = PKG / "eval"


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative(module: str | None, level: int, current: str, is_package: bool) -> str:
    base = current.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join(base + ([module] if module else []))


def eval_imports(source: str, current: str, is_package: bool = False) -> list[str]:
    """Return the imported names in ``source`` that are ``pcharness.eval`` or inside it."""
    hits = []

    def is_eval(name: str) -> bool:
        return name == "pcharness.eval" or name.startswith("pcharness.eval.")

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            hits += [a.name for a in node.names if is_eval(a.name)]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module if node.level == 0 else _resolve_relative(node.module, node.level, current, is_package)
            if mod is None:
                continue
            if is_eval(mod):
                hits.append(mod)
            else:
                hits += [f"{mod}.{a.name}" for a in node.names if is_eval(f"{mod}.{a.name}")]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
                "import_module", "__import__"):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                if is_eval(node.args[0].value):
                    hits.append(node.args[0].value)
    return hits


def test_nothing_outside_eval_imports_eval():
    offenders = {}
    for path in sorted(PKG.rglob("*.py")):
        if EVAL in path.parents:
            continue
        found = eval_imports(path.read_text(encoding="utf-8"), _module_name(path), path.name == "__init__.py")
        if found:
            offenders[str(path.relative_to(REPO))] = found
    assert not offenders, f"modules outside pcharness/eval import it: {offenders}"


@pytest.mark.parametrize("src, current, is_pkg", [
    ("import pcharness.eval", "pcharness.agent.loop", False),
    ("import pcharness.eval.scoring as s", "pcharness.agent.loop", False),
    ("from pcharness.eval import scoring", "pcharness.agent.loop", False),
    ("from pcharness import eval", "pcharness.agent.loop", False),
    ("from pcharness import tools, eval as ev", "pcharness.cli.main", False),
    ("from ..eval import scoring", "pcharness.agent.loop", False),
    ("from .. import eval", "pcharness.agent.loop", False),
    ("from . import eval", "pcharness", True),
    ("import importlib\nimportlib.import_module('pcharness.eval.loaders')", "pcharness.gui.app", False),
    ("def f():\n    from pcharness.eval.tasks import load\n", "pcharness.tools.x", False),
])
def test_scanner_detects(src, current, is_pkg):
    assert eval_imports(src, current, is_pkg)


@pytest.mark.parametrize("src", [
    "import pcharness.evaluation", "from pcharness import tools", "from .eval_utils import x", "import eval",
    "x = 'pcharness.eval'",
])
def test_scanner_ignores(src):
    assert not eval_imports(src, "pcharness.agent.loop")
