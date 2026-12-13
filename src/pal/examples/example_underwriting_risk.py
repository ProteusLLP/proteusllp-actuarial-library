"""An example underwriting risk model with multiple lines of business."""

import time

from pal import config
from pal.contracts import XoLTower
from pal.copulas import GumbelCopula
from pal.distributions import GPD, Gamma, Normal, Poisson
from pal.frequency_severity import FrequencySeverityModel
from pal.variables import ProteusVariable, StochasticScalar

config.n_sims = 100000

start = time.time()
lobs = [f"lob{i}" for i in range(100)]
individual_large_losses_by_lob = ProteusVariable(
    dim_name="class",
    values={
        name: FrequencySeverityModel(
            Poisson(mean=5),
            GPD(shape=0.33, scale=100000, loc=1000000),
        ).generate()
        for name in lobs
    },
)
# Generate the attritional losses by class
attritional_losses_by_lob = ProteusVariable(
    "class",
    values={lob: Gamma(alpha=i + 1, theta=1000000).generate() for i, lob in enumerate(lobs)},
)

lae_factor = 1.05
losses_with_lae = individual_large_losses_by_lob * lae_factor

# create the aggregate losses by class
aggregate_large_losses_by_class = ProteusVariable("class", {name: losses_with_lae[name].aggregate() for name in lobs})
# correlate the attritional and large losses. Use a pairwise copula to do this
for lob in lobs:
    GumbelCopula(theta=1.2).apply([aggregate_large_losses_by_class[lob], attritional_losses_by_lob[lob]])
# calculate the total losses
total_losses_by_lob = aggregate_large_losses_by_class + attritional_losses_by_lob
# apply a copula to the total losses by lob
GumbelCopula(1.5, len(lobs)).apply(total_losses_by_lob)
# apply stochastic inflation
stochastic_inflation = Normal(0.05, 0.02).generate()
inflation_factor = 1 + stochastic_inflation
inflated_large_losses = individual_large_losses_by_lob * inflation_factor

# reinsurance
net_aggregate_large_losses_dict: dict[str, StochasticScalar] = {}
for lob in lobs:
    prog = XoLTower(
        limit=[1000000, 1000000, 1000000, 1000000, 10000000],
        excess=[1000000, 2000000, 3000000, 4000000, 5000000],
        premium=[100000, 50000, 30000, 20000, 10000],
        aggregate_limit=[3000000, 2000000, 1000000, 1000000, 10000000],
    )
    inflated_claims = inflated_large_losses[lob]
    inflated_claims_with_lae = inflated_claims * lae_factor
    aggregate_inflated_large_losses = inflated_claims_with_lae.aggregate()
    # The tower covers claim payments only.
    result = prog.apply(inflated_claims)
    aggregate_recoveries = result.recoveries.aggregate()
    net_aggregate_large_losses_dict[lob] = aggregate_inflated_large_losses - aggregate_recoveries

net_aggregate_large_losses = ProteusVariable("class", net_aggregate_large_losses_dict)
total_net_losses_by_lob = net_aggregate_large_losses + attritional_losses_by_lob * inflation_factor

total_net_losses = total_net_losses_by_lob.sum()

print("TVAR: ", total_net_losses.tvar(99))
end = time.time()

print("Elapsed time: ", end - start, " seconds")
