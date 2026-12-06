"""Tests for the publication archive, using synthetic non-public fixtures."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.archive_numerical import EMPTY, MARKER, REQUIRED, archive, validate


def fixture() -> dict:
    """Construct a complete synthetic publication-shaped record."""
    metrics = {
        "gamma": ("gamma_mean", "gamma_var_995"),
        "gaussian": ("gaussian_joint_tail",),
        "compound": ("compound_mean", "compound_variance", "compound_var_995",
                     "compound_tail_probability", "layer_mean"),
        "pareto": ("pareto_mean", "pareto_var_995", "pareto_tvar_995"),
        "capital": ("capital_var_995", "capital_tvar_995", "capital_diversification",
                    *(f"capital_tvar_allocation_{i}" for i in range(1, 11))),
        "mata": ("mata_lower_capped", "mata_upper_capped", "mata_combined_capped"),
    }
    sizes = [4096, 16384, 65536, 262144]
    raw, summary = [], []
    for case, names in metrics.items():
        for n in sizes:
            for method in ("MC", "RQMC"):
                for replicate in range(32):
                    raw.append({"case": case, "n": n, "method": method, "replicate": replicate,
                                "seconds": 1.0, "estimates": dict.fromkeys(names, 1.0)})
                summary.extend({"case": case, "n": n, "method": method, "metric": m} for m in names)
    return {"profile": "publication", "protocol": "PAL-NB-1", "pal_version": "0.0.test",
            "environment": {"commit": "a" * 40, "backend": "cpu"}, "sizes": sizes,
            "replicates": 32, "replicate_results": raw, "summary": summary,
            "deterministic": [{"pass": False}]}


class ArchiveTests(unittest.TestCase):
    def test_profile_validation(self):
        data = fixture()
        validate(data)
        with self.assertRaises(ValueError):
            validate({**data, "profile": "smoke"})
        with self.assertRaises(ValueError):
            validate({**data, "replicate_results": data["replicate_results"][:-1]})
        with self.assertRaises(ValueError):
            validate({**data, "summary": data["summary"][:-1]})

    def test_archive_is_immutable_and_preserves_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input"
            source.mkdir()
            index = root / "docs/source/benchmarks/results/index.md"
            index.parent.mkdir(parents=True)
            index.write_text(f"# Results\n\n{EMPTY}\n\n{MARKER}\n", encoding="utf-8")
            for filename in REQUIRED:
                (source / filename).write_text("synthetic fixture", encoding="utf-8")
            (source / "numerical.json").write_text(json.dumps(fixture()), encoding="utf-8")
            (source / "numerical.md").write_text("# Report\n\n## Accuracy\n\nSynthetic fixture\n", encoding="utf-8")
            page = archive(source, "test-cpu", "Known test failure.", root)
            self.assertIn("outside tolerance: 1", page.read_text(encoding="utf-8"))
            self.assertIn("### Accuracy", page.read_text(encoding="utf-8"))
            self.assertIn("runs/*", index.read_text(encoding="utf-8"))
            assets = root / "docs/source/_static/benchmarks/test-cpu"
            manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
            for filename in REQUIRED:
                self.assertEqual(manifest["sha256"][filename],
                                 hashlib.sha256((source / filename).read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                archive(source, "test-cpu", "Do not overwrite.", root)


if __name__ == "__main__":
    unittest.main()
