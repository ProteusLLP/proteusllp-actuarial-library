"""Catastrophe examples replicate whole YLT years, including empty years."""

import ast
import json
import runpy
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from plotly.basedatatypes import BaseFigure

from pal import config, set_random_seed
from pal._maths import asnumpy, xp


@pytest.mark.parametrize("notebook", [False, True])
@pytest.mark.parametrize("target", [100_000, 10_003])
def test_catastrophe_examples_replicate_annual_losses_and_layer_recoveries(notebook, target, monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    if notebook:
        document = json.loads((root / "examples/example_catastrophes.ipynb").read_text())
        source = "\n".join("".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code")
    else:
        source = (root / "src/pal/examples/example_catastrophes.py").read_text()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(name, ast.Name) and name.id == "n_sims" for name in node.targets
        ):
            node.value = ast.Constant(target)
    ast.fix_missing_locations(tree)
    monkeypatch.setattr(BaseFigure, "show", lambda *args, **kwargs: None)
    monkeypatch.setenv("PAL_SUPPRESS_PLOTS", "true")
    previous_count, previous_rng, previous_seed = config.n_sims, config.rng, config.seed
    try:
        set_random_seed(45)
        example_path = tmp_path / "catastrophe_example.py"
        example_path.write_text(ast.unparse(tree))
        namespace = runpy.run_path(str(example_path))
    finally:
        config.n_sims, config.rng, config.seed = previous_count, previous_rng, previous_seed

    data = pd.read_csv(files("pal").joinpath("data", "catastrophes", "cat_ylt.csv"), index_col=0)
    source_indices = data["sim"].to_numpy()
    selected_years = np.arange(target) % 10_000
    expected_counts = np.bincount(source_indices, minlength=10_000)[selected_years]
    expected_indices = np.repeat(np.arange(target), expected_counts)
    cat_losses = namespace["cat_losses"]
    assert cat_losses.n_sims == target
    lobs = ["Motor", "Property", "Liability", "Marine", "Aviation"]
    assert list(cat_losses.values) == lobs
    for lob in lobs:
        result = cat_losses[lob]
        original = data[lob].to_numpy()
        expected_annual = np.bincount(source_indices, weights=original, minlength=10_000)[selected_years]
        np.testing.assert_allclose(asnumpy(result.aggregate().values), expected_annual, rtol=1e-12)
        np.testing.assert_array_equal(asnumpy(result.sim_index), expected_indices)
        assert isinstance(result.values, xp.ndarray)
        for year in {0, 1, 9999, 10000, target - 1}:
            np.testing.assert_array_equal(
                asnumpy(result.values)[expected_indices == year], original[source_indices == year % 10_000]
            )

    original_total = data[lobs].sum(axis=1).to_numpy()
    groups = np.split(
        original_total[np.argsort(source_indices, kind="stable")],
        np.cumsum(np.bincount(source_indices, minlength=10_000))[:-1],
    )
    expected_events = np.concatenate([groups[year] for year in selected_years])
    inflation = asnumpy(namespace["inflation_rate"].values)
    expected_recoveries = np.minimum(
        np.maximum(expected_events * (1 + inflation[expected_indices]) - 10_000_000, 0), 10_000_000
    )
    np.testing.assert_allclose(asnumpy(namespace["recoveries"].values), expected_recoveries, rtol=1e-12, atol=1e-6)
