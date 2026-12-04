"""Exercise the navigation guard against real Sphinx builds."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_GUARD = Path(__file__).resolve().parents[1] / "scripts" / "check_sphinx_toctree.py"


@unittest.skipUnless(importlib.util.find_spec("sphinx"), "requires the documentation extra")
class TestSphinxToctree(unittest.TestCase):
    """Keep missing pages fatal while allowing unrelated existing warnings."""

    def _build(self, *, include_page: bool) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source"
        source.mkdir()
        (source / "conf.py").write_text("project = 'Navigation test'\nshow_warning_types = True\n", encoding="utf-8")
        (source / "index.rst").write_text(
            "Tutorials\n=========\n\n.. toctree::\n\n   lessons/example\n",
            encoding="utf-8",
        )
        if include_page:
            (source / "lessons").mkdir()
            (source / "lessons" / "example.rst").write_text(".. include:: ../../content.rst\n", encoding="utf-8")
            (root / "content.rst").write_text(
                "Example\n=======\n\nIncluded tutorial text.\n\n.. image:: missing-image.png\n",
                encoding="utf-8",
            )
        warnings = root / "warnings.log"
        output = root / "html"
        result = subprocess.run(  # noqa: S603 - current Python and local Sphinx fixture paths only
            [sys.executable, "-m", "sphinx", "-N", "-b", "html", "-w", str(warnings), str(source), str(output)],
            capture_output=True,
            text=True,
            check=False,
        )
        return result, warnings, output

    def test_missing_tutorial_fails_guard_after_successful_sphinx_build(self) -> None:
        """Sphinx's ordinary successful exit must not hide a missing page."""
        build, warnings, output = self._build(include_page=False)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        self.assertFalse((output / "lessons" / "example.html").exists())
        guard = subprocess.run(  # noqa: S603 - repository script and local fixture log only
            [sys.executable, str(_GUARD), str(warnings)], capture_output=True, text=True, check=False
        )
        self.assertEqual(guard.returncode, 1, guard.stdout + guard.stderr)
        self.assertIn("lessons/example", guard.stderr)
        self.assertIn("[toc.not_readable]", guard.stderr)

    def test_valid_include_passes_guard_with_unrelated_warning(self) -> None:
        """An included page is valid; this guard does not reject image warnings."""
        build, warnings, output = self._build(include_page=True)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        self.assertIn("Included tutorial text.", (output / "lessons" / "example.html").read_text(encoding="utf-8"))
        self.assertIn("[image.not_readable]", warnings.read_text(encoding="utf-8"))
        guard = subprocess.run(  # noqa: S603 - repository script and local fixture log only
            [sys.executable, str(_GUARD), str(warnings)], capture_output=True, text=True, check=False
        )
        self.assertEqual(guard.returncode, 0, guard.stdout + guard.stderr)
