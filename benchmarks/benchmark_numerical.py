"""Publication benchmark v1: analytical references and simulation efficiency."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats

from benchmarks import numerical_extensions as extended
from benchmarks.benchmark_core import environment, synchronise
from pal import FrequencySeverityModel, set_random_seed
from pal._maths import asnumpy
from pal.config import SamplingMethod, config, set_sampling_method
from pal.contracts import XoL
from pal.copulas import GaussianCopula
from pal.distributions import Gamma, Poisson

PROTOCOL = "PAL-NB-1"
SEED = 20261206
RATE = 3.0
SHAPE = 2.0
SCALE = 1000.0
ATTACHMENT = 3000.0
LIMIT = 5000.0
P = 0.995
RHO = 0.7


def references() -> dict[str, float]:
    """Calculate reference values independently of PAL.

    The Poisson mixture retains all counts with omitted mass below 1e-14.
    """
    max_count = int(stats.poisson.isf(1e-14, RATE))
    counts = np.arange(1, max_count + 1)
    weights = stats.poisson.pmf(counts, RATE)

    def compound_sf(x: float) -> float:
        return float(weights @ stats.gamma.sf(x, a=SHAPE * counts, scale=SCALE))

    quantile = optimize.brentq(lambda x: compound_sf(x) - (1 - P), 0, 100 * SCALE, xtol=1e-9)
    layer_mean = RATE * integrate.quad(
        lambda x: stats.gamma.sf(x, a=SHAPE, scale=SCALE),
        ATTACHMENT,
        ATTACHMENT + LIMIT,
        epsabs=1e-9,
        epsrel=1e-12,
    )[0]
    z = stats.norm.ppf(0.9)
    joint_tail = integrate.quad(
        lambda x: stats.norm.pdf(x) * stats.norm.sf((z - RHO * x) / math.sqrt(1 - RHO**2)),
        z,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-12,
    )[0]
    return {
        **extended.references(),
        "gamma_mean": SHAPE * SCALE,
        "gamma_var_995": float(stats.gamma.ppf(P, a=SHAPE, scale=SCALE)),
        "compound_mean": RATE * SHAPE * SCALE,
        "compound_variance": RATE * SHAPE * (SHAPE + 1) * SCALE**2,
        "compound_var_995": quantile,
        "compound_tail_probability": 1 - P,
        "layer_mean": layer_mean,
        "gaussian_joint_tail": joint_tail,
        "poisson_omitted_mass": float(stats.poisson.sf(max_count, RATE)),
    }


def deterministic_checks() -> list[dict]:
    """Compare gamma LEV and mean excess to independent numerical integration."""
    rows = []
    for shape in (0.2, 2.0, 20.0):
        law = Gamma(alpha=shape, theta=1.0)
        for threshold in (0.01, 0.1, 1.0, 10.0, 50.0):
            survival = lambda x: stats.gamma.sf(x, a=shape)
            lev = integrate.quad(survival, 0, threshold, epsabs=1e-12, epsrel=1e-12)[0]
            # Integrate the conditional survival, avoiding a tiny absolute integral in the tail.
            log_sf = stats.gamma.logsf(threshold, a=shape)
            excess = integrate.quad(
                lambda x: math.exp(stats.gamma.logsf(threshold + x, a=shape) - log_sf),
                0,
                np.inf,
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]
            for name, actual, expected in (
                ("gamma_lev", float(law.lev(threshold)), lev),
                ("gamma_mean_excess", float(law.mean_excess(threshold)), excess),
            ):
                error = abs(actual - expected) / abs(expected)
                rows.append({
                    "case": name, "shape": shape, "threshold": threshold,
                    "estimate": actual, "reference": expected, "relative_error": error,
                    "pass": math.isfinite(error) and error <= 1e-8,
                })
    return rows


def simulate(case: str, n: int, ref: dict[str, float]) -> dict[str, float]:
    """Run one complete model and calculate all estimands on the host."""
    if case in ("pareto", "capital", "mata"):
        return extended.simulate(case, n)
    if case == "gamma":
        x = asnumpy(Gamma(alpha=SHAPE, theta=SCALE).generate(n_sims=n).values)
        return {"gamma_mean": float(x.mean()), "gamma_var_995": float(np.quantile(x, P))}
    if case == "gaussian":
        u, v = GaussianCopula([[1.0, RHO], [RHO, 1.0]]).generate(n_sims=n)
        return {"gaussian_joint_tail": float(np.mean((asnumpy(u.values) > 0.9) & (asnumpy(v.values) > 0.9)))}
    model = FrequencySeverityModel(Poisson(mean=RATE), Gamma(alpha=SHAPE, theta=SCALE))
    layer = XoL(name="Publication benchmark", limit=LIMIT, excess=ATTACHMENT, premium=1.0)
    losses = model.generate(n_sims=n)
    gross = asnumpy(losses.aggregate().values)
    ceded = asnumpy(layer.apply(losses).recoveries.aggregate().values)
    return {
        "compound_mean": float(gross.mean()),
        "compound_variance": float(gross.var(ddof=1)),
        "compound_var_995": float(np.quantile(gross, P)),
        "compound_tail_probability": float(np.mean(gross > ref["compound_var_995"])),
        "layer_mean": float(ceded.mean()),
    }


def experiments(sizes: list[int], replicates: int, ref: dict[str, float]) -> list[dict]:
    """Run independent seeds and record per-replicate estimates and timings."""
    seeds = np.random.SeedSequence(SEED).generate_state(replicates, dtype=np.uint32)
    rows = []
    previous_method, previous_dimensions, previous_seed, previous_rng = (
        config.sampling_method, config.qmc_dimensions, config.seed, config.rng
    )
    try:
        for case in ("gamma", "gaussian", "compound", "pareto", "capital", "mata"):
            for n in sizes:
                # Alternate run order to reduce systematic timing bias.
                for i, seed in enumerate(seeds):
                    methods = (SamplingMethod.MC, SamplingMethod.RQMC)
                    for method in methods if i % 2 == 0 else reversed(methods):
                        set_sampling_method(method, dimensions=32)
                        if i == 0:
                            set_random_seed(SEED + 1)
                            simulate(case, n, ref)
                            synchronise()
                        set_random_seed(int(seed))
                        synchronise()
                        start = time.perf_counter()
                        estimates = simulate(case, n, ref)
                        synchronise()
                        elapsed = time.perf_counter() - start
                        if not all(math.isfinite(value) for value in estimates.values()):
                            raise ValueError(f"Nonfinite result: {case}, {method}, {n}, {seed}")
                        rows.append({
                            "case": case, "n": n, "method": method.name,
                            "replicate": i, "seed": int(seed), "seconds": elapsed,
                            "estimates": estimates,
                        })
    finally:
        config.sampling_method = previous_method
        config.qmc_dimensions = previous_dimensions
        config.seed = previous_seed
        config.rng = previous_rng
    return rows


def summarise(rows: list[dict], ref: dict[str, float]) -> list[dict]:
    """Report bias, RMSE and the uncertainty of the replicate mean."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["case"], row["n"], row["method"]), []).append(row)
    summary = []
    for (case, n, method), group in sorted(groups.items()):
        seconds = statistics.median(row["seconds"] for row in group)
        for metric in group[0]["estimates"]:
            errors = np.array([row["estimates"][metric] - ref[metric] for row in group])
            rmse = float(np.sqrt(np.mean(errors**2)))
            summary.append({
                "case": case, "n": n, "method": method, "metric": metric,
                "reference": ref[metric], "replicates": len(group),
                "bias": float(errors.mean()), "rmse": rmse,
                "relative_rmse": rmse / abs(ref[metric]),
                "replicate_sd": float(errors.std(ddof=1)),
                "mean_se": float(errors.std(ddof=1) / math.sqrt(len(group))),
                "median_seconds": seconds,
                "rmse_squared_seconds": rmse**2 * seconds,
            })
    return summary


def report(data: dict) -> str:
    """Render the numerical results without suppressing adverse comparisons."""
    lines = [
        "# PAL numerical benchmark", "",
        f"Protocol: {PROTOCOL}; PAL {data['pal_version']}; profile: {data['profile']}", "",
        "## Environment", "",
        *[f"- {key}: {value}" for key, value in data["environment"].items()],
        "", "## Deterministic numerical accuracy", "",
        "| Metric | Cases | Maximum normalised error | Outside tolerance |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in sorted({row["case"] for row in data["deterministic"]}):
        rows = [row for row in data["deterministic"] if row["case"] == name]
        lines.append(
            f"| {name} | {len(rows)} | {max(row['relative_error'] for row in rows):.3g} | "
            f"{sum(not row['pass'] for row in rows)} |"
        )
    lines.extend([
        "", "## Simulation accuracy and runtime", "",
        "| Metric | Paths | Method | Reference | Bias | RMSE | Relative RMSE | Median ms |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in data["summary"]:
        lines.append(
            f"| {row['metric']} | {row['n']:,} | {row['method']} | {row['reference']:.6g} | "
            f"{row['bias']:.4g} | {row['rmse']:.4g} | {row['relative_rmse']:.3%} | "
            f"{1000 * row['median_seconds']:.3f} |"
        )
    lines.extend([
        "", "## MC / RQMC efficiency", "",
        "Ratios above one favour RQMC; ratios below one favour MC.",
        "Zero observed RMSE gives an undefined ratio, shown as n/a.", "",
        "| Metric | Paths | MC / RQMC RMSE | MC / RQMC error² × time |",
        "| --- | ---: | ---: | ---: |",
    ])
    index = {(r["metric"], r["n"], r["method"]): r for r in data["summary"]}
    for (metric, n, method), mc in sorted(index.items()):
        if method != "MC":
            continue
        qmc = index[(metric, n, "RQMC")]
        gain = mc["rmse"] / qmc["rmse"] if qmc["rmse"] > 0 else None
        efficiency = (mc["rmse_squared_seconds"] / qmc["rmse_squared_seconds"]
                      if qmc["rmse_squared_seconds"] > 0 else None)
        g = f"{gain:.3g}" if gain is not None else "n/a"
        e = f"{efficiency:.3g}" if efficiency is not None else "n/a"
        lines.append(f"| {metric} | {n:,} | {g} | {e} |")
    lines.extend([
        "", "Numerical errors are normalised by the reference magnitude, tail probability or declared scale.",
        "Mata (2000) references are rounded to four decimal places.",
        "Times include simulation, model construction, host transfers and statistics,",
        "but exclude seed initialisation, warmup and reference calculations.",
        "RMSE is measured across independent randomisations, not paths.",
        "Efficiency ratios are descriptive and do not imply equal-error extrapolation.",
        "The smoke profile is a functional check, not publishable evidence.", "",
    ])
    return "\n".join(lines)


def write_plots(data: dict, path: Path) -> None:
    """Create a self-contained interactive convergence and efficiency report."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    metrics = sorted({row["metric"] for row in data["summary"]})
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Convergence", "Computational cost"))
    buttons = []
    for i, metric in enumerate(metrics):
        for method, color in (("MC", "#64748b"), ("RQMC", "#167c80")):
            rows = sorted(
                (row for row in data["summary"] if row["metric"] == metric and row["method"] == method),
                key=lambda row: row["n"],
            )
            for col, field in ((1, "n"), (2, "median_seconds")):
                fig.add_trace(
                    go.Scatter(
                        x=[row[field] for row in rows],
                        y=[row["relative_rmse"] if row["relative_rmse"] > 0 else None for row in rows],
                        mode="lines+markers", name=method, legendgroup=method,
                        showlegend=col == 1, visible=i == 0, line={"color": color},
                    ),
                    row=1, col=col,
                )
        visible = [4 * i <= j < 4 * (i + 1) for j in range(4 * len(metrics))]
        buttons.append({"label": metric, "method": "update",
                        "args": [{"visible": visible}, {"title": metric}]})
    fig.update_xaxes(type="log", title_text="Simulation paths", row=1, col=1)
    fig.update_xaxes(type="log", title_text="Median runtime (seconds)", row=1, col=2)
    fig.update_yaxes(type="log", title_text="Relative RMSE", tickformat=".1%", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Relative RMSE", tickformat=".1%", row=1, col=2)
    fig.update_layout(
        title=metrics[0], template="plotly_white",
        updatemenus=[{"buttons": buttons, "x": 0, "y": 1.2, "xanchor": "left"}],
        margin={"t": 125}, height=520,
    )
    fig.write_html(path, include_plotlyjs=True)


def main() -> int:
    """Run the fixed benchmark protocol or its reduced smoke profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("pal-numerical-benchmark.json"))
    parser.add_argument("--summary", type=Path, default=Path("pal-numerical-benchmark.md"))
    parser.add_argument("--plots", type=Path, help="Optional standalone HTML convergence plots")
    args = parser.parse_args()
    sizes = [1024] if args.smoke else [4096, 16384, 65536, 262144]
    replicates = 2 if args.smoke else 32
    ref = references()
    deterministic = deterministic_checks() + extended.deterministic_checks(args.smoke)
    rows = experiments(sizes, replicates, ref)
    env = environment()
    env["threads"] = {key: __import__("os").environ.get(key) for key in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"
    )}
    data = {
        "protocol": PROTOCOL, "profile": "smoke" if args.smoke else "publication",
        "pal_version": version("proteusllp-actuarial-library"),
        "environment": env, "seed": SEED, "sizes": sizes, "replicates": replicates,
        "references": ref, "deterministic": deterministic,
        "replicate_results": rows, "summary": summarise(rows, ref),
    }
    for path in (args.output, args.summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.summary.write_text(report(data), encoding="utf-8")
    if args.plots is not None:
        args.plots.parent.mkdir(parents=True, exist_ok=True)
        write_plots(data, args.plots)
    print(report(data))
    return int(not all(row["pass"] for row in deterministic))


if __name__ == "__main__":
    raise SystemExit(main())
