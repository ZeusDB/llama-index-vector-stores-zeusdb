# tests/test_examples.py
"""Run each example with stand-ins in place of OpenAI and dotenv."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.py"))
RUNNER = Path(__file__).resolve().with_name("example_runner.py")


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.name)
def test_the_example_runs_and_reports_no_failure(example: Path, tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [sys.executable, "-B", str(RUNNER), str(example)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    failures = [line for line in done.stdout.splitlines() if "❌" in line]
    assert failures == []
