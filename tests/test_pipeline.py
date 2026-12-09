"""End-to-end test of a small run. Needs the OpSim database named in the config, so it is
skipped where that file is not available."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from spartan_lcl_sims.config import load_config
from spartan_lcl_sims.fit import TRUTH_DERIVED_COLS
from spartan_lcl_sims.run import (
    FITS_FILE,
    LIGHTCURVES_FILE,
    RUN_INFO_FILE,
    SELECTED_FILE,
    SIM_CONFIG_NPZ,
    run,
)

CONFIG_FILE = Path(__file__).parents[1] / "configs" / "dr1_w0wa.yaml"
N_SIM = 300


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    config = load_config(CONFIG_FILE)
    if not Path(config["opsim"]["file"]).exists():
        pytest.skip(f"OpSim database {config['opsim']['file']} is not available.")
    config["output"]["dir"] = str(tmp_path_factory.mktemp("run"))
    config["output"]["save_lightcurves"] = True
    config["simulation"]["n_sim"] = N_SIM
    run_info = run(config)
    return Path(config["output"]["dir"]), run_info


def test_outputs_written(small_run):
    output_dir, run_info = small_run
    for name in [RUN_INFO_FILE, LIGHTCURVES_FILE, FITS_FILE, SELECTED_FILE, SIM_CONFIG_NPZ]:
        assert (output_dir / name).exists(), name
    assert not list(output_dir.glob(".*.tmp"))

    on_disk = yaml.safe_load((output_dir / RUN_INFO_FILE).read_text())
    assert on_disk["derived"]["n_fit"] == run_info["derived"]["n_fit"]
    assert on_disk["versions"]["lightcurvelynx"] is not None


def test_catalogs_consistent(small_run):
    output_dir, run_info = small_run
    lightcurves = pd.read_parquet(output_dir / LIGHTCURVES_FILE)
    fits = pd.read_parquet(output_dir / FITS_FILE)
    selected = pd.read_parquet(output_dir / SELECTED_FILE)

    assert len(lightcurves) == N_SIM
    assert 0 < len(fits) <= run_info["derived"]["n_observed"]
    assert len(selected) == fits["passes_mitra_cuts"].sum()

    # The fits are matched to the light curves by id. (The parquet files do not keep the
    # fit index, as in the original notebook, so use the id column.)
    truth = lightcurves.set_index("id").loc[fits["id"]]
    np.testing.assert_allclose(fits["true_mu"].to_numpy(), truth["true_mu"].to_numpy())
    np.testing.assert_allclose(fits["redshift"].to_numpy(), truth["redshift"].to_numpy())

    # The blind catalog holds no truth values or truth-derived columns.
    assert not [c for c in selected if c.startswith(("true_", "passes_"))]
    assert not set(TRUTH_DERIVED_COLS) & set(selected)


def test_legacy_sim_config(small_run):
    output_dir, _ = small_run
    sim_config = {key: value.item() for key, value in np.load(output_dir / SIM_CONFIG_NPZ).items()}
    assert sim_config["cosmology"] == "Flatw0waCDM"
    assert sim_config["w0"] == -0.9 and sim_config["wa"] == 0.3
    assert sim_config["N_SIM"] == N_SIM
