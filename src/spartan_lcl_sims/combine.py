"""Combine a run's chunks into its catalogs and summary.

Writes, in the run's output directory:

- fits.parquet: every fitted object of every chunk, ordered by id.
- selected_fits.parquet: the blind catalog of the objects passing the quality cuts.
- sim_config.npz: the settings in the format the notebook used to write.
- run_info.yaml: the plan (config and derived numbers), the totals, and the timings and
  memory use of the chunks.

The light curves (if saved) stay in their per-chunk files, chunks/lightcurves_*.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.config import build_cosmology
from spartan_lcl_sims.fit import build_selected_catalog
from spartan_lcl_sims.utils import read_yaml, utc_now, write_atomically, write_parquet, write_yaml

logger = logging.getLogger(__name__)

# The run's plan, written before any chunk runs: the config and the numbers derived from it.
PLAN_FILE = "plan.yaml"
RUN_INFO_FILE = "run_info.yaml"
FITS_FILE = "fits.parquet"
SELECTED_FILE = "selected_fits.parquet"
SIM_CONFIG_NPZ = "sim_config.npz"


def legacy_sim_config(config, cosmology, n_sim):
    """The settings in the format the notebook saved as sim_config_*.npz."""
    population, simulation = config["population"], config["simulation"]
    return {
        "cosmology": type(cosmology).__name__,
        "H0": cosmology.H0.value,
        "Omega_m": cosmology.Om0,
        "w0": getattr(cosmology, "w0", -1.0),
        "wa": getattr(cosmology, "wa", 0.0),
        "z_min": population["z_min"],
        "z_max": population["z_max"],
        "N_SIM": n_sim,
        "alpha": population["alpha"],
        "beta": population["beta"],
        "M0": population["M0"],
        "M_abs_scatter": population["M_abs_scatter"],
        "x1_mean": population["x1"]["mean"],
        "x1_sigma": population["x1"]["sigma"],
        "c_mean": population["c"]["mean"],
        "c_sigma": population["c"]["sigma"],
        "seed": simulation["seed"],
        "salt_model": simulation["salt_model"],
    }


def combine(output_dir, driver=None):
    """Combine every chunk of the run in output_dir. Every chunk must be complete.

    Parameters
    ----------
    output_dir : str or Path
        The run's output directory.
    driver : dict, optional
        Information about the run command that ran the chunks, recorded in run_info.yaml.

    Returns
    -------
    run_info : dict
        What was written to run_info.yaml.
    """
    output_dir = Path(output_dir)
    plan = read_yaml(output_dir / PLAN_FILE)
    config, n_chunks = plan["config"], plan["derived"]["n_chunks"]

    missing = [c for c in range(n_chunks) if not chunk_files.is_complete(output_dir, c)]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {n_chunks} chunks are not complete (e.g. {missing[:10]}); "
            "run them before combining."
        )

    summaries = [read_yaml(chunk_files.summary_path(output_dir, c)) for c in range(n_chunks)]
    chunk_fits = [pd.read_parquet(chunk_files.fits_path(output_dir, c)) for c in range(n_chunks)]
    chunk_fits = [fits for fits in chunk_fits if not fits.empty]
    fits = pd.concat(chunk_fits, ignore_index=True) if chunk_fits else pd.DataFrame()
    selected = build_selected_catalog(fits)

    write_parquet(output_dir / FITS_FILE, fits)
    write_parquet(output_dir / SELECTED_FILE, selected)

    cosmology = build_cosmology(config["cosmology"])
    sim_config = legacy_sim_config(config, cosmology, plan["derived"]["n_sim"])

    def write_sim_config(path):
        # Pass an open file, since np.savez would add ".npz" to a temporary file name.
        with open(path, "wb") as f:
            np.savez(f, **sim_config)

    write_atomically(output_dir / SIM_CONFIG_NPZ, write_sim_config)

    def total(key):
        return int(sum(s[key] for s in summaries))

    stage_seconds = {}
    for summary in summaries:
        for stage, seconds in summary["seconds"].items():
            stage_seconds[stage] = stage_seconds.get(stage, 0.0) + seconds
    chunk_seconds = [sum(s["seconds"].values()) for s in summaries]
    n_fit = total("n_fit")

    run_info = {
        "config": config,
        "derived": plan["derived"]
        | {
            "n_observed": total("n_observed"),
            "n_fit": n_fit,
            "n_selected": len(selected),
        },
        "performance": {
            # Summed over the chunks: the core-seconds each stage took.
            "core_seconds": {stage: round(value, 1) for stage, value in stage_seconds.items()},
            "fit_core_seconds_per_fit": round(stage_seconds["fit"] / n_fit, 4) if n_fit else None,
            "chunk_seconds_median": round(float(np.median(chunk_seconds)), 1),
            "chunk_seconds_max": round(float(np.max(chunk_seconds)), 1),
            "chunk_peak_memory_mb_max": max(s["peak_memory_mb"] for s in summaries),
        },
        "driver": driver,
        "combined_utc": utc_now(),
    }
    write_yaml(output_dir / RUN_INFO_FILE, run_info)
    logger.info(
        "Combined %d chunks: %d objects, %d observed, %d fit, %d pass the Mitra et al. (2026) cuts.",
        n_chunks,
        plan["derived"]["n_sim"],
        run_info["derived"]["n_observed"],
        n_fit,
        len(selected),
    )
    return run_info
