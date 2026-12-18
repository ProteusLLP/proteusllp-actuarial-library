"""Prepare immutable documentation records from reviewed publication artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

REQUIRED = ("numerical.json", "numerical.md", "convergence.html", "dependencies.txt")
MARKER = "<!-- benchmark-archive -->"
EMPTY = "The first full publication run has not yet been archived."
ROOT = Path(__file__).resolve().parents[1]


def validate(data: dict) -> None:
    """Reject smoke profiles, unknown commits and incomplete replicate sets."""
    if data.get("profile") != "publication" or data.get("protocol") != "PAL-NB-1":
        raise ValueError("Expected a full PAL-NB-1 publication profile")
    env = data["environment"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", str(env.get("commit", ""))):
        raise ValueError("A full source commit SHA is required")
    if env.get("backend") not in ("cpu", "gpu") or not data.get("pal_version"):
        raise ValueError("PAL version and CPU/GPU backend are required")
    sizes = [4096, 16384, 65536, 262144]
    if data.get("sizes") != sizes or data.get("replicates") != 32:
        raise ValueError("Unexpected publication profile dimensions")
    cases = ("gamma", "gaussian", "compound", "pareto", "capital", "mata")
    metrics = {
        "gamma": {"gamma_mean", "gamma_var_995"},
        "gaussian": {"gaussian_joint_tail"},
        "compound": {"compound_mean", "compound_variance", "compound_var_995",
                     "compound_tail_probability", "layer_mean"},
        "pareto": {"pareto_mean", "pareto_var_995", "pareto_tvar_995"},
        "capital": {"capital_var_995", "capital_tvar_995", "capital_diversification",
                    *(f"capital_tvar_allocation_{i}" for i in range(1, 11))},
        "mata": {"mata_lower_capped", "mata_upper_capped", "mata_combined_capped"},
    }
    expected = {(case, n, method, i) for case in cases for n in sizes
                for method in ("MC", "RQMC") for i in range(32)}
    seen = set()
    for row in data["replicate_results"]:
        key = (row["case"], row["n"], row["method"], row["replicate"])
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate replicate {key}")
        if set(row["estimates"]) != metrics[row["case"]]:
            raise ValueError(f"Incomplete estimands in {key}")
        if not all(math.isfinite(value) for value in row["estimates"].values()):
            raise ValueError(f"Nonfinite estimates in {key}")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError(f"Invalid timing in {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} replicates")
    expected_summary = {(case, n, method, metric) for case in cases for n in sizes
                        for method in ("MC", "RQMC") for metric in metrics[case]}
    actual_summary = {(row["case"], row["n"], row["method"], row["metric"])
                      for row in data["summary"]}
    if actual_summary != expected_summary or len(data["summary"]) != len(expected_summary):
        raise ValueError("Incomplete or duplicate summary rows")
    if not data.get("deterministic"):
        raise ValueError("Missing deterministic checks")


def archive(source: Path, slug: str, notes: str, root: Path = ROOT) -> Path:
    """Prepare one reviewed record; refuse to overwrite published data."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", slug):
        raise ValueError("Use a lower-case archive ID containing letters, digits and hyphens")
    if not notes.strip():
        raise ValueError("Review notes are required")
    for filename in REQUIRED:
        if not (source / filename).is_file():
            raise ValueError(f"Missing required artifact: {filename}")
    data = json.loads((source / "numerical.json").read_text(encoding="utf-8"))
    validate(data)
    docs = root / "docs" / "source"
    index = docs / "benchmarks" / "results" / "index.md"
    page = index.parent / "runs" / f"{slug}.md"
    assets = docs / "_static" / "benchmarks" / slug
    if page.exists() or assets.exists():
        raise FileExistsError(f"Archive {slug} already exists; use a new identifier")
    index_text = index.read_text(encoding="utf-8")
    if MARKER not in index_text:
        raise ValueError("Archive index marker is missing")
    files = sorted(p for p in source.iterdir() if p.is_file() and not p.is_symlink())
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", p.name) for p in files):
        raise ValueError("Unexpected artifact filename")
    if any(p.name == "manifest.json" for p in files):
        raise ValueError("Archive manifest must be generated from original artifacts")
    env = data["environment"]
    checks = data["deterministic"]
    failed = sum(not row["pass"] for row in checks)
    lines = [
        f"# {slug}", "",
        f"PAL {data['pal_version']} · {data['protocol']} · {env['backend'].upper()}", "",
        f"Source commit: [{env['commit'][:12]}](https://github.com/ProteusLLP/"
        f"proteusllp-actuarial-library/commit/{env['commit']})", "",
        "## Environment", "",
        "| Field | Value |", "| --- | --- |",
    ]
    for key, value in env.items():
        rendered = str(value).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {key} | {rendered} |")
    lines.extend([
        "", "## Review and limitations", "", notes.strip(), "",
        f"Deterministic checks: {len(checks)}; outside tolerance: {failed}.",
        "A deterministic failure is retained in the report and must be addressed in the review notes.", "",
        "## Convergence and computational cost", "",
        "```{raw} html",
        f'<iframe src="../../../_static/benchmarks/{slug}/convergence.html" '
        'title="Benchmark convergence and computational cost" '
        'style="width:100%;height:620px;border:0" loading="lazy"></iframe>',
        "```", "",
        "The charts show relative RMSE against path count and median runtime. "
        "Select an estimand to compare MC and RQMC.", "",
        "## Full results and downloads", "",
    ])
    for filename in [*(p.name for p in files), "manifest.json"]:
        lines.append(f"- {{download}}`{filename} <../../../_static/benchmarks/{slug}/{filename}>`")
    report = (source / "numerical.md").read_text(encoding="utf-8").splitlines()[2:]
    lines.extend(["", "## Numerical report", ""])
    lines.extend(re.sub(r"^(#{2,5}) ", r"\1# ", line) for line in report)
    lines.append("")
    assets.mkdir(parents=True)
    page.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": data["protocol"], "pal_version": data["pal_version"],
                "commit": env["commit"], "backend": env["backend"], "sha256": {}}
    for file in files:
        destination = assets / file.name
        shutil.copyfile(file, destination)
        manifest["sha256"][file.name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    page.write_text("\n".join(lines), encoding="utf-8")
    if EMPTY in index_text:
        index_text = index_text.replace(EMPTY, "Reviewed publication runs are listed below.")
        index_text = index_text.replace(MARKER, MARKER + "\n\n```{toctree}\n:maxdepth: 1\n:glob:\n\nruns/*\n```")
        index.write_text(index_text, encoding="utf-8")
    return page


def main() -> None:
    """Archive an explicitly reviewed publication run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--id", required=True)
    parser.add_argument("--notes", required=True)
    args = parser.parse_args()
    print(archive(args.source, args.id, args.notes))


if __name__ == "__main__":
    main()
