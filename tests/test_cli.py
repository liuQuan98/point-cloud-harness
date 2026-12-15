import subprocess
import sys
from pathlib import Path

from pcharness.cli.main import main

REPO = Path(__file__).resolve().parents[1]


def test_module_help_runs():
    out = subprocess.run([sys.executable, "-m", "pcharness.cli", "--help"], cwd=REPO, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    assert "pch" in out.stdout and "contracts/0.12" in out.stdout


def test_main_stub(capsys):
    assert main([]) == 0
    assert main(["manual"]) == 1
    err = capsys.readouterr().err
    assert "--scene is required" in err and "pch manual --help" in err
