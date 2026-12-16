"""An example of loading an inflation series from the Proteus Scenario Generator."""

from importlib.resources import files

from pal import config
from pal.variables import ProteusVariable

n_sims = 100000
config.n_sims = n_sims

csv_path = files("pal").joinpath("data", "proteus_scenario_generator", "Economics_USD_Inflation_Inflation Index.csv")
with csv_path.open("rb") as input_file:
    inflation_index = ProteusVariable.from_csv(input_file, "Time", "Index", singleton_constants=True)
# upsample the inflation index to the correct number of simulations
upsampled_inflation_index = inflation_index.upsample(n_sims)

upsampled_inflation_index.cdf_plot().show()
