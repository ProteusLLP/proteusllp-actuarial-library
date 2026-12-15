from importlib.resources import files

import pandas as pd  # type: ignore

import pal.maths as pnp
from pal import config
from pal.distributions import Normal
from pal.frequency_severity import FreqSevSims
from pal.variables import ProteusVariable

n_sims = 100_000
config.n_sims = n_sims
lobs = ["Motor", "Property", "Liability", "Marine", "Aviation"]
# load the cat ylts
df = pd.read_csv(files("pal").joinpath("data", "catastrophes", "cat_ylt.csv").open("r"), index_col=0)  # type: ignore[misc]
# upsample the cat ylts to the correct number of simulations
ylt_sims = 10000
sim_index = df["sim"].to_numpy()
cat_losses = ProteusVariable(
    "lob",
    {
        lob: FreqSevSims(
            sim_index,
            df[lob].to_numpy(),
            n_sims=ylt_sims,
        )
        for lob in lobs
    },
).upsample(n_sims)

inflation_rate = Normal(0.05, 0.02).generate()

scaled_cat_losses_by_lob = cat_losses * (1 + inflation_rate)

scaled_cat_losses = scaled_cat_losses_by_lob.sum()

recoveries = pnp.minimum(pnp.maximum(scaled_cat_losses - 10000000, 0), 10000000)

recoveries.aggregate().cdf_plot().show()
