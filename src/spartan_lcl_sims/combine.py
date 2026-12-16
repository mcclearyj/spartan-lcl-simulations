"""Combine a run's chunks into its catalogs and summary.

Writes, in the run's output directory:

- simulated_lightcurves.parquet: every simulated object, observed or not, without its light
  curve: id, position, redshift, true parameters, and number of observations (nobs).
- lc_fits.parquet: every fitted object of every chunk, ordered by id.
- selected_lc_fits.parquet: the blind catalog of the objects passing the quality cuts.
- run_summary.yaml: the plan (config and derived numbers), the totals, and the timings and
  memory use of the chunks.

The light curves (if saved) stay in their per-chunk files, chunks/lightcurves_*.parquet.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.fit import build_selected_catalog
from spartan_lcl_sims.utils import read_yaml, utc_now, write_parquet, write_yaml

logger = logging.getLogger(__name__)

# The run's plan, written before any chunk runs: the config and the numbers derived from it.
PLAN_FILE = "run_plan.yaml"
RUN_INFO_FILE = "run_summary.yaml"
SIMULATED_FILE = "simulated_lightcurves.parquet"
FITS_FILE = "lc_fits.parquet"
SELECTED_FILE = "selected_lc_fits.parquet"

# The combined outputs, which are out of date as soon as any chunk is (re)run.
COMBINED_FILES = [SIMULATED_FILE, FITS_FILE, SELECTED_FILE, RUN_INFO_FILE]

# The config sections that determine the simulated objects.
SCIENCE_SECTIONS = ["opsim", "cosmology", "population", "simulation"]


def read_plan(output_dir):
    """Read the run plan in output_dir, with a clear error if there is none."""
    path = Path(output_dir) / PLAN_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"There is no {PLAN_FILE} in {output_dir}. Give the run's output directory "
            f"(output.dir in its config: the directory that holds {chunk_files.CHUNK_DIR}/)."
        )
    return read_yaml(path)


def changed_sections(config_a, config_b):
    """The SCIENCE_SECTIONS whose values differ between two configs."""
    return [name for name in SCIENCE_SECTIONS if config_a.get(name) != config_b.get(name)]


def remove_combined(output_dir):
    """Delete the combined outputs (which a rerun of any chunk makes out of date)."""
    for name in COMBINED_FILES:
        (Path(output_dir) / name).unlink(missing_ok=True)


def combine_simulated(output_dir, n_chunks):
    """Concatenate the chunks' per-object tables into SIMULATED_FILE.

    Chunks run before these tables were written do not have one; the file is then skipped
    with a warning, rather than refusing to combine the rest of the run.
    """
    paths = [chunk_files.simulated_path(output_dir, c) for c in range(n_chunks)]
    missing = [c for c, path in enumerate(paths) if not path.exists()]
    if missing:
        logger.warning(
            "%d of %d chunks have no per-object table (e.g. %s; they were run by an older "
            "version), so %s is not written. Rerun them with --overwrite to make it.",
            len(missing),
            n_chunks,
            missing[:10],
            SIMULATED_FILE,
        )
        return
    simulated = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    write_parquet(Path(output_dir) / SIMULATED_FILE, simulated)


def combine(output_dir, driver=None, config=None):
    """Combine every chunk of the run in output_dir. Every chunk must be complete.

    The run is combined as recorded in its run plan.

    Parameters
    ----------
    output_dir : str or Path
        The run's output directory.
    driver : dict, optional
        Information about the command that ran the chunks, recorded in run_summary.yaml.
    config : dict, optional
        The config the caller expects the run to have. A warning is logged if the run's
        plan differs from it.

    Returns
    -------
    run_info : dict
        What was written to run_summary.yaml.
    """
    output_dir = Path(output_dir)
    plan = read_plan(output_dir)
    config_used, n_chunks = plan["config"], plan["derived"]["n_chunks"]
    if config is not None and changed_sections(config_used, config):
        logger.warning(
            "The run in %s was made with different settings (%s) than the given config; "
            "combining it as recorded in its %s.",
            output_dir,
            ", ".join(changed_sections(config_used, config)),
            PLAN_FILE,
        )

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
    combine_simulated(output_dir, n_chunks)

    def total(key):
        return int(sum(s[key] for s in summaries))

    stage_seconds = {}
    for summary in summaries:
        for stage, seconds in summary["seconds"].items():
            stage_seconds[stage] = stage_seconds.get(stage, 0.0) + seconds
    chunk_seconds = [sum(s["seconds"].values()) for s in summaries]
    n_fit = total("n_fit")

    run_info = {
        "config": config_used,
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
        "Combined %d chunks: %d objects, %d observed, %d fit, %d pass the quality cuts.",
        n_chunks,
        plan["derived"]["n_sim"],
        run_info["derived"]["n_observed"],
        n_fit,
        len(selected),
    )
    return run_info
