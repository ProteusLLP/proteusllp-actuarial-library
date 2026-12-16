"""The public inflation notebook locates its installed data from any directory."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from plotly.basedatatypes import BaseFigure

from pal import config
from pal._maths import asnumpy


@pytest.mark.parametrize("notebook", [False, True])
def test_inflation_notebook_uses_packaged_data_outside_checkout(notebook, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    if notebook:
        document = json.loads((root / "examples/example_inflation.ipynb").read_text())
        code = "\n".join("".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code")
    else:
        code = (root / "src/pal/examples/example_inflation.py").read_text()
    path = tmp_path / "inflation_example.py"
    path.write_text(code)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(BaseFigure, "show", lambda *args, **kwargs: None)
    monkeypatch.setenv("PAL_SUPPRESS_PLOTS", "true")
    old_count = config.n_sims
    try:
        namespace = runpy.run_path(str(path))
    finally:
        config.n_sims = old_count
    original = namespace["inflation_index"]
    result = namespace["upsampled_inflation_index"]
    assert original["0"].n_sims == 1
    assert original["1"].coupled_variable_group is original["2"].coupled_variable_group
    assert original["0"].coupled_variable_group is not original["1"].coupled_variable_group
    assert result.n_sims == 100_000
    np.testing.assert_array_equal(asnumpy(result["0"].values), np.ones(100_000))
    assert original.values.keys() == result.values.keys()
    for key, values in original.values.items():
        np.testing.assert_array_equal(
            asnumpy(result[key].values), asnumpy(values.values)[np.arange(100_000) % values.n_sims]
        )
