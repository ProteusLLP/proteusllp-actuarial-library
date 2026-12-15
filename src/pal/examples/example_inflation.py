"""An example of loading an inflation series from the Proteus Scenario Generator."""

from importlib.resources import files

import pandas as pd

from pal import config
from pal.variables import ProteusVariable

n_sims = 100000
config.n_sims = n_sims

csv_path = files("pal").joinpath("data", "proteus_scenario_generator", "Economics_USD_Inflation_Inflation Index.csv")
with csv_path.open("r") as input_file:
    frame = pd.read_csv(input_file)
# The initial index is deterministic and stored once; restore it for every path.
future = frame.loc[frame["Time"] != 0]
initial = pd.DataFrame(
    {"Simulation": future["Simulation"].unique(), "Time": 0, "Index": frame.loc[frame["Time"] == 0, "Index"].iloc[0]}
)
inflation_index = ProteusVariable.from_dataframe(pd.concat([initial, future], ignore_index=True), "Time", "Index")
# upsample the inflation index to the correct number of simulations
upsampled_inflation_index = inflation_index.upsample(n_sims)

upsampled_inflation_index.cdf_plot().show()
