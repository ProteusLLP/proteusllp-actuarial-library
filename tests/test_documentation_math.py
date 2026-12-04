"""Regression tests for Markdown mathematics validation."""

import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[1] / "scripts" / "check_rst_math.py"


@pytest.mark.parametrize(
    ("markdown", "valid"),
    [
        (r"For origin period $i$, let $\mu_i$ be the ultimate loss.", True),
        ("For a loss {math}`X`, calculate its expectation.", True),
        ("```{math}\nE[X] = 1\n```\n", True),
        (r"For a loss \(X\), calculate its expectation.", False),
        ("\\[\nE[X] = 1\n\\]\n", False),
        ("$$\nE[X] = 1\n$$\n", False),
        (r"Use `\(X\)` in a LaTeX document.", True),
    ],
)
def test_markdown_math_delimiters(tmp_path: Path, markdown: str, valid: bool) -> None:
    """Accept supported inline markup and reject unsupported prose delimiters."""
    source = tmp_path / "tutorial.md"
    source.write_text(markdown, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (0 if valid else 1), result.stdout + result.stderr
