"""End-to-end tests of small runs. They need the OpSim database named in the config, so they
are skipped where that file is not available."""

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.cli import main
from spartan_lcl_sims.combine import (
    COMBINED_FILES,
    FITS_FILE,
    PLAN_FILE,
    RUN_INFO_FILE,
    SELECTED_FILE,
    SIMULATED_FILE,
)
from spartan_lcl_sims.config import load_config
from spartan_lcl_sims.fit import LIGHTCURVE_COLS, TRUTH_DERIVED_COLS
from spartan_lcl_sims.regenerate import load_run, read_lightcurves, regenerate_lightcurves
from spartan_lcl_sims.run import run, simulate_chunks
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
    for name in [PLAN_FILE, RUN_INFO_FILE, SIMULATED_FILE, FITS_FILE, SELECTED_FILE]:
        assert (small_run / name).exists(), name
    for chunk in range(N_CHUNKS):
        assert chunk_files.is_complete(small_run, chunk)
        assert chunk_files.fits_path(small_run, chunk).exists()
        assert chunk_files.lightcurves_path(small_run, chunk).exists()
        assert chunk_files.simulated_path(small_run, chunk).exists()
    assert not list(small_run.rglob(".*.tmp"))


def test_ids_and_totals(small_run):
    lightcurves = pd.concat(
        [pd.read_parquet(chunk_files.lightcurves_path(small_run, c)) for c in range(N_CHUNKS)]
    )
    np.testing.assert_array_equal(np.sort(lightcurves["id"]), np.arange(N_SIM))

    fits = pd.read_parquet(small_run / FITS_FILE)
    assert fits["id"].is_unique and fits["id"].is_monotonic_increasing
    truth = lightcurves.set_index("id").loc[fits["id"]]
    for lightcurve_col, fit_col in LIGHTCURVE_COLS.items():
        if lightcurve_col != "id":
            np.testing.assert_array_equal(fits[fit_col].to_numpy(), truth[lightcurve_col].to_numpy())

    run_info = read_yaml(small_run / RUN_INFO_FILE)
    summaries = [read_yaml(chunk_files.summary_path(small_run, c)) for c in range(N_CHUNKS)]
    assert run_info["derived"]["n_fit"] == len(fits) == sum(s["n_fit"] for s in summaries)
    assert run_info["derived"]["n_observed"] == (lightcurves["nobs"] > 0).sum()
    assert run_info["derived"]["n_chunks"] == N_CHUNKS


def test_simulated_catalog(small_run):
    """The per-object table has every simulated object, with the light curves' values."""
    lightcurves = pd.concat(
        [pd.read_parquet(chunk_files.lightcurves_path(small_run, c)) for c in range(N_CHUNKS)],
        ignore_index=True,
    )
    simulated = pd.read_parquet(small_run / SIMULATED_FILE)
    np.testing.assert_array_equal(simulated["id"], np.arange(N_SIM))
    assert list(simulated) == list(LIGHTCURVE_COLS.values()) + ["nobs"]
    for lightcurve_col, simulated_col in (LIGHTCURVE_COLS | {"nobs": "nobs"}).items():
        np.testing.assert_array_equal(
            simulated[simulated_col].to_numpy(), lightcurves[lightcurve_col].to_numpy()
        )
    run_info = read_yaml(small_run / RUN_INFO_FILE)
    assert run_info["derived"]["n_observed"] == (simulated["nobs"] > 0).sum()


def test_regenerate_lightcurves(small_run, tmp_path):
    """Regenerating a chunk from the run plan gives the light curves the run saved."""
    context = load_run(small_run)
    regenerated = tmp_path / "lightcurves.parquet"
    regenerate_lightcurves(context, 1).to_parquet(regenerated)
    saved = pq.read_table(chunk_files.lightcurves_path(small_run, 1))
    assert pq.read_table(regenerated).equals(saved, check_metadata=False)

    # Two chunks at once.
    assert len(regenerate_lightcurves(context, [0, 2])) == 2 * CHUNK_SIZE

    # read_lightcurves regenerates a chunk whose light curves were not saved.
    run_dir = copy_run(small_run, tmp_path)
    chunk_files.lightcurves_path(run_dir, 1).unlink()
    with pytest.raises(ValueError, match="did not save"):
        read_lightcurves(run_dir, 1)
    read_lightcurves(run_dir, 1, context=context).to_parquet(regenerated)
    assert pq.read_table(regenerated).equals(saved, check_metadata=False)


def test_selected_catalog_is_blind(small_run):
    fits = pd.read_parquet(small_run / FITS_FILE)
    selected = pd.read_parquet(small_run / SELECTED_FILE)
    assert len(selected) == fits["passes_quality_cuts"].sum()
    assert not [c for c in selected if c.startswith(("true_", "passes_"))]
    assert not set(TRUTH_DERIVED_COLS) & set(selected)


def same_chunk_files(dir_a, dir_b, chunk):
    for path in [chunk_files.fits_path, chunk_files.lightcurves_path, chunk_files.simulated_path]:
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


def copy_run(small_run, tmp_path):
    output_dir = tmp_path / "run"
    shutil.copytree(small_run, output_dir)
    return output_dir


def write_config(config, path):
    path.write_text(yaml.safe_dump(config))
    return str(path)


def test_simulate_does_not_combine(small_run, base_config, tmp_path):
    output_dir = copy_run(small_run, tmp_path)
    chunk_files.remove_chunk(output_dir, 1)
    result = simulate_chunks(config_in(base_config, output_dir), n_workers=1)
    assert result["failures"] == {} and result["complete"]
    # Rerunning a chunk deletes the out-of-date combined outputs, and simulate does not
    # write new ones.
    assert not any((output_dir / name).exists() for name in COMBINED_FILES)


def test_combine_from_config_or_run_dir(small_run, base_config, tmp_path):
    output_dir = copy_run(small_run, tmp_path)
    config_file = write_config(config_in(base_config, output_dir), tmp_path / "config.yaml")

    for name in COMBINED_FILES:
        (output_dir / name).unlink()
    main(["combine", "--config", config_file])
    pd.testing.assert_frame_equal(
        pd.read_parquet(output_dir / FITS_FILE), pd.read_parquet(small_run / FITS_FILE)
    )

    for name in COMBINED_FILES:
        (output_dir / name).unlink()
    main(["combine", "--run-dir", str(output_dir)])
    assert all((output_dir / name).exists() for name in COMBINED_FILES)

    with pytest.raises(FileNotFoundError, match="output directory"):
        main(["combine", "--run-dir", str(output_dir / chunk_files.CHUNK_DIR)])


def test_combine_without_simulated_tables(small_run, tmp_path):
    """A run whose chunks predate the per-object tables still combines, without that file."""
    output_dir = copy_run(small_run, tmp_path)
    chunk_files.simulated_path(output_dir, 1).unlink()
    for name in COMBINED_FILES:
        (output_dir / name).unlink()
    main(["combine", "--run-dir", str(output_dir)])
    assert not (output_dir / SIMULATED_FILE).exists()
    for name in [FITS_FILE, SELECTED_FILE, RUN_INFO_FILE]:
        assert (output_dir / name).exists()


def test_combine_refuses_incomplete_run(small_run, tmp_path):
    output_dir = copy_run(small_run, tmp_path)
    chunk_files.remove_chunk(output_dir, 2)
    with pytest.raises(RuntimeError, match="not complete"):
        main(["combine", "--run-dir", str(output_dir)])


def test_overwrite_reruns_complete_chunks(small_run, base_config, tmp_path):
    output_dir = copy_run(small_run, tmp_path)
    before = read_yaml(chunk_files.summary_path(output_dir, 0))
    untouched = chunk_files.summary_path(output_dir, 1).read_text()

    assert run(config_in(base_config, output_dir), chunks="0", n_workers=1, overwrite=True) == {}
    after = read_yaml(chunk_files.summary_path(output_dir, 0))
    assert after["finished_utc"] != before["finished_utc"] or after["pid"] != before["pid"]
    assert chunk_files.summary_path(output_dir, 1).read_text() == untouched
    assert same_chunk_files(small_run, output_dir, 0)  # Same config, so the same objects.
    pd.testing.assert_frame_equal(
        pd.read_parquet(output_dir / FITS_FILE), pd.read_parquet(small_run / FITS_FILE)
    )


def test_overwrite_with_changed_config(small_run, base_config, tmp_path):
    output_dir = copy_run(small_run, tmp_path)
    config = config_in(base_config, output_dir)
    config["cosmology"]["params"]["w0"] = -1.0

    # Overwriting only some chunks would mix the two configs, so it is refused.
    with pytest.raises(ValueError, match="different config"):
        run(config, chunks="0", n_workers=1, overwrite=True)

    config["simulation"]["n_sim"] = CHUNK_SIZE  # One chunk, to keep the test quick.
    assert run(config, n_workers=1, overwrite=True) == {}
    plan = read_yaml(output_dir / PLAN_FILE)
    assert plan["config"]["cosmology"]["params"]["w0"] == -1.0
    assert plan["derived"]["n_chunks"] == 1
    assert not chunk_files.summary_path(output_dir, 1).exists()  # The old run's chunks.
    assert read_yaml(output_dir / RUN_INFO_FILE)["derived"]["n_sim"] == CHUNK_SIZE
