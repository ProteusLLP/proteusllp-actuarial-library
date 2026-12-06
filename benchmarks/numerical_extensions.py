"""Extended PAL publication workloads and independent references."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import integrate, optimize, stats

from pal import FreqSevSims, FrequencySeverityModel
from pal._maths import asnumpy, xp
from pal.contracts import XoL, XoLTower
from pal.copulas import GaussianCopula
from pal.correlation import complete_corr, nearest_correlation
from pal.distributions import Gamma, GPD, LogNormal, Normal, Pareto, Poisson
from pal.risk_measures import tvar, var

from benchmarks.benchmark_core import synchronise

P = 0.995
PARETO_SHAPE = 2.5
PARETO_SCALE = 1000.0
DIM = 10
RHO = 0.35
SIGMA = np.linspace(100.0, 1000.0, DIM)
MU = 4 * SIGMA
CORR = (1 - RHO) * np.eye(DIM) + RHO * np.ones((DIM, DIM))
MATA = {
    "mata_lower_capped": 6.6128,
    "mata_upper_capped": 2.4103,
    "mata_combined_capped": 9.2173,
}


def references() -> dict[str, float]:
    """Analytical Pareto and multivariate-normal risk references."""
    q = PARETO_SCALE * (1 - P) ** (-1 / PARETO_SHAPE)
    covariance = CORR * np.outer(SIGMA, SIGMA)
    sigma_total = math.sqrt(float(covariance.sum()))
    z = stats.norm.ppf(P)
    es_factor = stats.norm.pdf(z) / (1 - P)
    total_mean = float(MU.sum())
    ref = {
        "pareto_mean": PARETO_SCALE * PARETO_SHAPE / (PARETO_SHAPE - 1),
        "pareto_var_995": q,
        "pareto_tvar_995": q * PARETO_SHAPE / (PARETO_SHAPE - 1),
        "capital_var_995": total_mean + sigma_total * z,
        "capital_tvar_995": total_mean + sigma_total * es_factor,
        "capital_diversification": (float(SIGMA.sum()) - sigma_total) * z,
    }
    for i, contribution in enumerate(MU + covariance.sum(axis=1) / sigma_total * es_factor):
        ref[f"capital_tvar_allocation_{i + 1}"] = float(contribution)
    # Published rounded references from Mata (2000), Table 2.
    ref.update(MATA)
    return ref


def simulate(case: str, n: int) -> dict[str, float]:
    """Run a heavy-tail, capital or published reinstatement workload."""
    if case == "pareto":
        sample = Pareto(shape=PARETO_SHAPE, scale=PARETO_SCALE).generate(n_sims=n)
        return {
            "pareto_mean": float(sample.mean()),
            "pareto_var_995": float(var(sample, percentile=99.5).value),
            "pareto_tvar_995": float(tvar(sample, percentile=99.5).value),
        }
    if case == "capital":
        uniforms = GaussianCopula(CORR).generate(n_sims=n)
        lines = [Normal(mu=float(m), sigma=float(s)).invcdf(u) for m, s, u in zip(MU, SIGMA, uniforms)]
        total = sum(lines[1:], lines[0])
        portfolio_var = var(total, percentile=99.5).value
        es = tvar(total, percentile=99.5)
        result = {
            "capital_var_995": float(portfolio_var),
            "capital_tvar_995": float(es.value),
            "capital_diversification": float(sum(var(x, percentile=99.5).value for x in lines) - portfolio_var),
        }
        result.update({f"capital_tvar_allocation_{i + 1}": float(es.allocate(x)) for i, x in enumerate(lines)})
        return result
    if case != "mata":
        raise ValueError(f"Unknown extended case {case}")
    claims = FrequencySeverityModel(Poisson(mean=10), Pareto(shape=3, scale=10)).generate(n_sims=n) - 10
    tower = XoLTower(
        name=["lower", "upper", "combined"],
        limit=[10, 10, 20], excess=[10, 20, 10], premium=[1, 1, 1],
        reinstatement_cost=[[0.0], [0.0], [0.0]], aggregate_limit=[20, 20, 40],
    )
    return {
        metric: float(layer.apply(claims).recoveries.aggregate().mean())
        for metric, layer in zip(MATA, tower.layers)
    }


def check(rows: list[dict], name: str, actual: float, expected: float, tolerance: float,
          *, scale: float | None = None, **context: object) -> None:
    """Record a normalised error with its declared denominator and tolerance."""
    denominator = scale if scale is not None else max(abs(expected), 1e-300)
    error = abs(actual - expected) / denominator
    rows.append({
        "case": name, "estimate": float(actual), "reference": float(expected),
        "relative_error": float(error), "error_scale": float(denominator),
        "tolerance": tolerance, "pass": bool(math.isfinite(error) and error <= tolerance), **context,
    })


def distribution_checks(rows: list[dict]) -> None:
    """Evaluate inverse CDF, CDF, LEV and conditional excess on fixed tail grids."""
    families = [
        ("gamma_0.2", Gamma(alpha=0.2, theta=1), stats.gamma(0.2)),
        ("gamma_20", Gamma(alpha=20, theta=1), stats.gamma(20)),
        ("lognormal_2", LogNormal(mu=0, sigma=2), stats.lognorm(2)),
        ("pareto_1.2", Pareto(shape=1.2, scale=1), stats.pareto(1.2)),
        ("gpd_0.4", GPD(shape=0.4, scale=1, loc=0), stats.genpareto(0.4)),
        ("gpd_minus_0.2", GPD(shape=-0.2, scale=1, loc=0), stats.genpareto(-0.2)),
    ]
    for name, law, rv in families:
        for p in (1e-10, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-6, 1 - 1e-10):
            x = float(rv.ppf(p))
            check(rows, "tail_invcdf", float(law.invcdf(p)), x, 1e-5, family=name, probability=p)
            # Upper-tail CDF subtraction has finite floating-point resolution.
            check(rows, "tail_cdf", float(law.cdf(x)), p, 1e-5,
                  scale=min(p, 1 - p), family=name, probability=p)
        if name.startswith(("lognormal", "pareto")):
            for threshold in (1.1, 10.0, 100.0):
                lev = integrate.quad(rv.sf, 0, threshold, epsabs=1e-10, epsrel=1e-10)[0]
                # Independent stop-loss identity using first truncated moment.
                excess = (threshold / (1.2 - 1) if name.startswith('pareto') else
                          rv.expect(lambda x: x, lb=threshold, conditional=True) - threshold)
                check(rows, "tail_lev", float(law.lev(threshold)), lev, 1e-7,
                      family=name, threshold=threshold)
                check(rows, "tail_mean_excess", float(law.mean_excess(threshold)), excess, 1e-6,
                      family=name, threshold=threshold)


def fitting_checks(rows: list[dict], n: int) -> None:
    """Compare fitted likelihoods and parameter covariance to independent calculations."""
    p = (np.arange(n) + 0.5) / n
    log_sample = stats.norm.ppf(p, loc=2, scale=0.8)
    x = np.exp(log_sample)
    fit = LogNormal.fit(x, uncertainty_method="asymptotic")
    m, s = float(log_sample.mean()), float(log_sample.std())
    check(rows, "fit_lognormal_mu", float(fit.parameters["mu"]), m, 1e-5)
    check(rows, "fit_lognormal_sigma", float(fit.parameters["sigma"]), s, 1e-5)
    check(rows, "fit_lognormal_loglikelihood", float(fit.log_likelihood),
          float(stats.lognorm.logpdf(x, s, scale=math.exp(m)).sum()), 1e-7)
    cov = fit.uncertainty.covariance
    names = fit.uncertainty.parameter_names
    expected_cov = {"mu": s**2 / n, "sigma": s**2 / (2 * n)}
    for i, name in enumerate(names):
        check(rows, "fit_covariance_diagonal", float(cov[i, i]), expected_cov[name], 5e-3, parameter=name)
    check(rows, "fit_covariance_cross", float(cov[0, 1]), 0, 5e-3,
          scale=math.sqrt(expected_cov["mu"] * expected_cov["sigma"]))

    threshold, cap = 5.0, 25.0
    rv = stats.lognorm(0.8, scale=math.exp(2))
    ground_up = rv.isf(rv.sf(threshold) * (1 - p))
    censored = ground_up >= cap
    observations = np.minimum(ground_up, cap)

    def objective(params: np.ndarray) -> float:
        mu, log_sigma = params
        dist = stats.lognorm(math.exp(log_sigma), scale=math.exp(mu))
        likelihood = np.where(censored, dist.logsf(observations), dist.logpdf(observations))
        return float(-likelihood.sum() + n * dist.logsf(threshold))

    ref = optimize.minimize(objective, [2.0, math.log(0.8)], method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-9, "maxiter": 3000})
    if not ref.success:
        raise RuntimeError("Independent censored likelihood optimisation failed")
    fit = LogNormal.fit(observations, threshold=threshold, censored=censored)
    check(rows, "fit_censored_mu", float(fit.parameters["mu"]), float(ref.x[0]), 1e-4)
    check(rows, "fit_censored_sigma", float(fit.parameters["sigma"]), math.exp(ref.x[1]), 1e-4)
    check(rows, "fit_censored_loglikelihood", float(fit.log_likelihood), -float(ref.fun), 1e-7)
    check(rows, "fit_convergence", float(fit.converged), 1.0, 0.0)


def correlation_checks(rows: list[dict], smoke: bool) -> None:
    """Use exchangeability and a Markov-chain max-determinant reference."""
    for d in ([4] if smoke else [4, 20, 100]):
        # Symmetry implies the nearest correlation is equicorrelated.
        a = -1.5 / (d - 1)
        original = (1 - a) * np.eye(d) + a * np.ones((d, d))
        rho = -1 / (d - 1)
        expected = (1 - rho) * np.eye(d) + rho * np.ones((d, d))
        synchronise()
        start = time.perf_counter()
        repaired = asnumpy(nearest_correlation(original))
        synchronise()
        elapsed = time.perf_counter() - start
        check(rows, "correlation_repair", float(np.max(np.abs(repaired - expected))), 0, 1e-8,
              scale=1.0, dimension=d, seconds=elapsed)
        check(rows, "correlation_min_eigenvalue", float(min(np.linalg.eigvalsh(repaired)[0], 0)),
              0, 1e-8, scale=1.0, dimension=d)
    for d in ([4] if smoke else [4, 10, 20]):
        # Maximum-entropy completion of a path graph: AR(1) correlation.
        rho = 0.6
        distance = np.abs(np.arange(d)[:, None] - np.arange(d))
        expected = rho**distance
        partial = np.where(distance <= 1, expected, np.nan)
        synchronise()
        start = time.perf_counter()
        completed = asnumpy(complete_corr(partial))
        synchronise()
        check(rows, "correlation_completion", float(np.max(np.abs(completed - expected))), 0, 1e-5,
              scale=1.0, dimension=d, seconds=time.perf_counter() - start)


def contract_checks(rows: list[dict]) -> None:
    """Compare pathwise occurrence, aggregate and reinstatement cash flows."""
    index = np.array([0, 0, 1, 3, 3, 3, 4, 4])
    values = np.array([3., 18., 55., 11., 28., 40., 15., 15.])
    n = 6  # Include empty years.
    claims = FreqSevSims(index, values, n)
    occurrence = np.clip(values - 10, 0, 20)
    annual = np.bincount(index, weights=occurrence, minlength=n)
    expected = np.clip(annual - 3, 0, 40)
    layer = XoL(name="paid", limit=20, excess=10, premium=5, aggregate_deductible=3,
                aggregate_limit=40, reinstatement_cost=[0.75])
    result = layer.apply(claims)
    actual = asnumpy(result.recoveries.aggregate().values)
    reinstatement = 5 * 0.75 * np.minimum(expected / 20, 1)
    check(rows, "contract_annual_recovery", float(np.max(np.abs(actual - expected))), 0, 1e-12, scale=1)
    check(rows, "contract_paid_reinstatement",
          float(np.max(np.abs(asnumpy(result.reinstatement_premium.values) - reinstatement))), 0, 1e-12, scale=1)
    tower = XoLTower(name=["lower", "upper"], limit=[10, 10], excess=[10, 20], premium=[1, 1])
    expected_tower = np.bincount(index, weights=occurrence, minlength=n)
    actual_tower = asnumpy(tower.apply(claims).recoveries.aggregate().values)
    check(rows, "contract_tower", float(np.max(np.abs(actual_tower - expected_tower))), 0, 1e-12, scale=1)


def deterministic_checks(smoke: bool) -> list[dict]:
    """Collect the extended numerical checks, with fitting restricted to CPU."""
    rows: list[dict] = []
    distribution_checks(rows)
    correlation_checks(rows, smoke)
    contract_checks(rows)
    if xp is np:
        fitting_checks(rows, 256 if smoke else 4096)
    return rows
