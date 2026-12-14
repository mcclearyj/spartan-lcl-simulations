"""End-to-end tests of small runs. They need the OpSim database named in the config, so they
are skipped where that file is not available."""

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.combine import FITS_FILE, RUN_INFO_FILE, SELECTED_FILE, SIM_CONFIG_NPZ
from spartan_lcl_sims.config import load_config
from spartan_lcl_sims.fit import TRUTH_DERIVED_COLS
from spartan_lcl_sims.run import PLAN_FILE, run
from spartan_lcl_sims.utils import read_yaml

CONFIG_FILE = Path(__file__).parents[1] / "configs" / "dr1_w0wa.yaml"
N_SIM, CHUNK_SIZE = 600, 200
N_CHUNKS = 3


@pytest.fixture(scope="module")
def base_config():
    config = load_config(CONFIG_FILE)
    if not Path(config["opsim"]["file"]).exists():
        pytest.skip(f"OpSim database {config['opsim']['file']} is not available.")
    config["output"]["save_lightcurves"] = True
    config["simulation"]["n_sim"] = N_SIM
    config["simulation"]["chunk_size"] = CHUNK_SIZE
    return config


def config_in(base_config, output_dir):
    config = copy.deepcopy(base_config)
    config["output"]["dir"] = str(output_dir)
    return config


@pytest.fixture(scope="module")
def small_run(base_config, tmp_path_factory):
    """A run of three chunks on two worker processes."""
    output_dir = tmp_path_factory.mktemp("run")
    assert run(config_in(base_config, output_dir), n_workers=2) == {}
    return output_dir


def test_outputs_written(small_run):
    for name in [PLAN_FILE, RUN_INFO_FILE, FITS_FILE, SELECTED_FILE, SIM_CONFIG_NPZ]:
        assert (small_run / name).exists(), name
    for chunk in range(N_CHUNKS):
        assert chunk_files.is_complete(small_run, chunk)
        assert chunk_files.fits_path(small_run, chunk).exists()
        assert chunk_files.lightcurves_path(small_run, chunk).exists()
    assert not list(small_run.rglob(".*.tmp"))


def test_ids_and_totals(small_run):
    lightcurves = pd.concat(
        [pd.read_parquet(chunk_files.lightcurves_path(small_run, c)) for c in range(N_CHUNKS)]
    )
    np.testing.assert_array_equal(np.sort(lightcurves["id"]), np.arange(N_SIM))

    fits = pd.read_parquet(small_run / FITS_FILE)
    assert fits["id"].is_unique and fits["id"].is_monotonic_increasing
    truth = lightcurves.set_index("id").loc[fits["id"]]
    np.testing.assert_allclose(fits["true_mu"].to_numpy(), truth["true_mu"].to_numpy())
    np.testing.assert_allclose(fits["redshift"].to_numpy(), truth["redshift"].to_numpy())

    run_info = read_yaml(small_run / RUN_INFO_FILE)
    summaries = [read_yaml(chunk_files.summary_path(small_run, c)) for c in range(N_CHUNKS)]
    assert run_info["derived"]["n_fit"] == len(fits) == sum(s["n_fit"] for s in summaries)
    assert run_info["derived"]["n_observed"] == (lightcurves["nobs"] > 0).sum()
    assert run_info["derived"]["n_chunks"] == N_CHUNKS


def test_selected_catalog_is_blind(small_run):
    fits = pd.read_parquet(small_run / FITS_FILE)
    selected = pd.read_parquet(small_run / SELECTED_FILE)
    assert len(selected) == fits["passes_mitra_cuts"].sum()
    assert not [c for c in selected if c.startswith(("true_", "passes_"))]
    assert not set(TRUTH_DERIVED_COLS) & set(selected)


def same_chunk_files(dir_a, dir_b, chunk):
    for path in [chunk_files.fits_path, chunk_files.lightcurves_path]:
        a, b = pq.read_table(path(dir_a, chunk)), pq.read_table(path(dir_b, chunk))
        if not a.equals(b, check_metadata=False):
            return False
    return True


def test_chunk_independent_of_process(small_run, base_config, tmp_path):
    """A chunk run alone in the driver process matches the same chunk run by a worker
    after another chunk."""
    assert run(config_in(base_config, tmp_path), chunks="2", n_workers=1) == {}
    assert same_chunk_files(small_run, tmp_path, 2)


def test_fork_workers_match(small_run, base_config, tmp_path):
    """Workers started by fork (as on Linux) produce the same chunks."""
    assert run(config_in(base_config, tmp_path), chunks="0,1", n_workers=2, start_method="fork") == {}
    assert same_chunk_files(small_run, tmp_path, 0)
    assert same_chunk_files(small_run, tmp_path, 1)


def test_resume_runs_only_missing_chunks(small_run, base_config, tmp_path):
    output_dir = tmp_path / "run"
    shutil.copytree(small_run, output_dir)
    for name in [FITS_FILE, SELECTED_FILE, RUN_INFO_FILE]:
        (output_dir / name).unlink()
    chunk_files.summary_path(output_dir, 1).unlink()  # As if chunk 1 had not finished.
    untouched = chunk_files.summary_path(output_dir, 0).read_text()

    assert run(config_in(base_config, output_dir), n_workers=1) == {}
    assert chunk_files.summary_path(output_dir, 0).read_text() == untouched
    assert chunk_files.is_complete(output_dir, 1)
    pd.testing.assert_frame_equal(
        pd.read_parquet(output_dir / FITS_FILE), pd.read_parquet(small_run / FITS_FILE)
    )


def test_refuses_changed_config(small_run, base_config, tmp_path):
    output_dir = tmp_path / "run"
    shutil.copytree(small_run, output_dir)
    config = config_in(base_config, output_dir)
    config["cosmology"]["params"]["w0"] = -1.0
    with pytest.raises(ValueError, match="different config"):
        run(config, n_workers=1)


def test_legacy_sim_config(small_run):
    sim_config = {key: value.item() for key, value in np.load(small_run / SIM_CONFIG_NPZ).items()}
    assert sim_config["cosmology"] == "Flatw0waCDM"
    assert sim_config["w0"] == -0.9 and sim_config["wa"] == 0.3
    assert sim_config["N_SIM"] == N_SIM
