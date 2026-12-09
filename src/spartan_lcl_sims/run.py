"""Run the whole pipeline: load the survey, simulate, fit, and write the catalogs."""

import datetime
import logging
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

from spartan_lcl_sims.config import build_cosmology
from spartan_lcl_sims.fit import (
    build_fit_catalog,
    build_selected_catalog,
    fit_lightcurves,
    resolve_n_workers,
)
from spartan_lcl_sims.model import build_source, compute_population
from spartan_lcl_sims.simulate import simulate
from spartan_lcl_sims.survey import load_survey

logger = logging.getLogger(__name__)

# The output files, relative to the run's output directory.
RUN_INFO_FILE = "run_info.yaml"
LIGHTCURVES_FILE = "lightcurves.parquet"
FITS_FILE = "fits.parquet"
SELECTED_FILE = "selected_fits.parquet"
SIM_CONFIG_NPZ = "sim_config.npz"  # The settings in the format the notebook used to write.

PROVENANCE_PACKAGES = [
    "spartan-lcl-sims",
    "lightcurvelynx",
    "sncosmo",
    "iminuit",
    "numpy",
    "scipy",
    "astropy",
    "pandas",
]


def peak_memory_mb(who=resource.RUSAGE_SELF):
    """The peak resident memory of this process (or of its largest finished child), in MB."""
    max_rss = resource.getrusage(who).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    return max_rss / 1e6 if sys.platform == "darwin" else max_rss / 1e3


class StageTimer:
    """Record the wall time of each stage of the run."""

    def __init__(self):
        self.seconds = {}

    @contextmanager
    def __call__(self, name):
        logger.info("Starting: %s", name)
        start = time.perf_counter()
        yield
        self.seconds[name] = round(time.perf_counter() - start, 2)
        logger.info(
            "Finished: %s in %.1f s (peak memory %.0f MB)", name, self.seconds[name], peak_memory_mb()
        )


def provenance():
    """The versions of the packages and of the code used for this run."""
    versions = {"python": platform.python_version()}
    for name in PROVENANCE_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        versions["spartan-lcl-sims git commit"] = commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        versions["spartan-lcl-sims git commit"] = None
    return versions


def write_atomically(path, write):
    """Call write(tmp_path), then rename tmp_path to path, so a file at path is always
    complete (a job killed part way through leaves only the temporary file)."""
    path = Path(path)
    tmp_path = path.with_name(f".{path.name}.tmp")
    write(tmp_path)
    os.replace(tmp_path, path)


def legacy_sim_config(config, cosmology):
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
        "N_SIM": simulation["n_sim"],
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


def run(config):
    """Run the pipeline for one config and write its outputs.

    Parameters
    ----------
    config : dict
        The run configuration, from config.load_config().

    Returns
    -------
    run_info : dict
        What was written to the run_info.yaml file: the config, derived numbers, timings,
        memory use, and package versions.
    """
    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    population_config = config["population"]
    simulation_config = config["simulation"]
    n_sim = simulation_config["n_sim"]
    n_workers = resolve_n_workers(config["fitting"]["n_workers"])
    timer = StageTimer()
    started = datetime.datetime.now(datetime.timezone.utc)

    cosmology = build_cosmology(config["cosmology"])
    logger.info("Cosmology: %r", cosmology)

    with timer("load survey"):
        survey = load_survey(config["opsim"])
    logger.info(
        "Loaded %d WFD visits between MJD %.1f and %.1f",
        len(survey.obs_table),
        survey.t_start,
        survey.t_end,
    )

    with timer("build model"):
        population = compute_population(survey, cosmology, population_config, simulation_config)
        source = build_source(survey, cosmology, population, population_config, simulation_config)
    scale_factor = population.n_total / n_sim
    logger.info(
        "Footprint %.0f deg^2; expected %.0f SNe Ia; simulating %d (each represents %.1f).",
        population.area_deg2,
        population.n_total,
        n_sim,
        scale_factor,
    )

    with timer("simulate"):
        rng = np.random.default_rng(simulation_config["seed"])
        lightcurves = simulate(source, n_sim, survey, simulation_config, rng=rng)
    if config["output"]["save_lightcurves"]:
        with timer("write light curves"):
            write_atomically(output_dir / LIGHTCURVES_FILE, lightcurves.to_parquet)

    params_col = lightcurves["params"].copy()
    lightcurves = lightcurves.drop(columns=["params"])
    n_observed = int((lightcurves["nobs"] > 0).sum())

    with timer("fit"):
        fit_rows = fit_lightcurves(
            lightcurves,
            params_col,
            survey.passband_group,
            simulation_config["salt_model"],
            population_config["alpha"],
            population_config["beta"],
            n_workers=n_workers,
        )
        fit_results = build_fit_catalog(
            fit_rows,
            lightcurves,
            population_config["alpha"],
            population_config["beta"],
            population_config["M0"],
        )
        selected = build_selected_catalog(fit_results)

    write_atomically(output_dir / FITS_FILE, fit_results.to_parquet)
    write_atomically(output_dir / SELECTED_FILE, selected.to_parquet)

    def write_sim_config(path):
        # Pass an open file, since np.savez would add ".npz" to a temporary file name.
        with open(path, "wb") as f:
            np.savez(f, **legacy_sim_config(config, cosmology))

    write_atomically(output_dir / SIM_CONFIG_NPZ, write_sim_config)

    logger.info(
        "%d of %d objects observed; %d fit; %d pass the Mitra et al. (2026) cuts.",
        n_observed,
        n_sim,
        len(fit_results),
        len(selected),
    )

    run_info = {
        "config": config,
        "derived": {
            "n_visits": len(survey.obs_table),
            "t_start": float(survey.t_start),
            "t_end": float(survey.t_end),
            "area_deg2": float(population.area_deg2),
            "t0_low": float(population.t0_low),
            "t0_high": float(population.t0_high),
            "n_total_expected": float(population.n_total),
            "scale_factor": float(scale_factor),
            "n_observed": n_observed,
            "n_fit": len(fit_results),
            "n_selected": len(selected),
        },
        "performance": {
            "n_workers": n_workers,
            "seconds": timer.seconds,
            "fit_core_seconds_per_fit": round(
                timer.seconds["fit"] * n_workers / max(len(fit_results), 1), 4
            ),
            "peak_memory_mb": round(peak_memory_mb(), 1),
            "peak_memory_mb_largest_worker": (
                round(peak_memory_mb(resource.RUSAGE_CHILDREN), 1) if n_workers > 1 else None
            ),
        },
        "versions": provenance(),
        "host": platform.node(),
        "started_utc": started.isoformat(timespec="seconds"),
    }

    def write_run_info(path):
        with open(path, "w") as f:
            yaml.safe_dump(run_info, f, sort_keys=False)

    write_atomically(output_dir / RUN_INFO_FILE, write_run_info)
    logger.info("Wrote outputs to %s", output_dir)
    return run_info
