"""Render interactive distribution-fitting tutorial figures in HTML builds."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from pal import FrequencySeverityModel, set_random_seed
from pal.config import set_sampling_method
from pal.distributions import GPD, Gamma, LogNormal, Poisson
from pal.fitting import empirical_mean_excess
from pal.maths import asnumpy


def _write_figure(figure: go.Figure, folder: Path, name: str) -> None:
    """Write an offline Plotly document, sharing one local JavaScript bundle."""
    figure.write_html(
        folder / f"{name}.html",
        include_plotlyjs="directory",
        config={"responsive": True, "displaylogo": False},
    )


def _generate_figures(folder: Path) -> None:
    """Reproduce the fitting tutorial's seeded samples and chart calculations."""
    folder.mkdir(parents=True, exist_ok=True)
    set_sampling_method("mc")
    set_random_seed(42)
    sample = Gamma(alpha=2.8, theta=35_000).generate(n_sims=500)
    losses = sample.tolist()
    fit = Gamma.fit(losses)
    grid = np.linspace(0, max(losses), 250)
    figure = sample.cdf_plot("Claim sizes: empirical and fitted CDF")
    figure.update_traces(name="Empirical CDF", showlegend=True)
    figure.add_scatter(x=grid, y=asnumpy(fit.distribution.cdf(grid)), mode="lines", name="Fitted Gamma CDF")
    figure.update_xaxes(title_text="Claim size (£)")
    _write_figure(figure, folder, "gamma-cdf")

    from math import log

    set_random_seed(141)
    ultimate_losses = LogNormal(mu=log(90_000), sigma=1.0).generate(n_sims=2_500).tolist()
    reporting_threshold = 75_000.0
    policy_limit = 300_000.0
    reported = [loss for loss in ultimate_losses if loss > reporting_threshold]
    censored = [loss >= policy_limit for loss in reported]
    observed = [min(loss, policy_limit) for loss in reported]
    lognormal = LogNormal.fit(observed, threshold=reporting_threshold, censored=censored)
    gpd = GPD.fit(observed, threshold=reporting_threshold, censored=censored)
    attachments = np.linspace(reporting_threshold, 380_000, 65)
    figure = go.Figure()
    figure.add_scatter(
        x=attachments, y=empirical_mean_excess(reported, attachments),
        name="Empirical (uncapped synthetic losses)", mode="lines+markers",
    )
    for name, fitted in [("LogNormal", lognormal), ("GPD", gpd)]:
        figure.add_scatter(
            x=attachments, y=fitted.distribution.mean_excess(attachments),
            name=f"Fitted {name}", mode="lines",
        )
    figure.add_vline(x=policy_limit, line_dash="dash", annotation_text="Policy limit")
    figure.update_layout(
        title="Mean excess by attachment", xaxis_title="Attachment (£)", yaxis_title="Mean excess (£)",
    )
    _write_figure(figure, folder, "mean-excess")

    set_random_seed(42)
    frequency = Poisson.fit([1, 0, 3, 2, 1, 4, 2, 0, 2, 3])
    annual_loss = FrequencySeverityModel(
        freq_dist=frequency.distribution, sev_dist=lognormal.distribution,
    ).generate(n_sims=10_000).aggregate()
    figure = annual_loss.cdf_plot("Aggregate annual losses")
    figure.update_xaxes(title_text="Annual loss (£)")
    _write_figure(figure, folder, "annual-loss-cdf")


def _build_finished(app, exception) -> None:
    """Generate the figures after a successful HTML build."""
    if exception is None and app.builder.format == "html":
        _generate_figures(Path(app.outdir) / "_static" / "fitting-plots")


def setup(app):
    """Register the HTML figure generation hook."""
    app.connect("build-finished", _build_finished)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
