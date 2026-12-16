"""Regenerate the light curves of a finished run, for runs that did not save them.

A chunk's random numbers come from its own stream, so simulating a chunk again from the
run's plan gives the same objects and light curves the run simulated (with the same package
versions and OpSim). There is nothing to refit: the fits are in the run's catalogs.

    context = load_run("sims/dr1_w0wa")          # Loads the survey: about a minute.
    lightcurves = regenerate_lightcurves(context, chunk=0)
"""

import copy

import pandas as pd

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.combine import read_plan
from spartan_lcl_sims.config import resolve_path
from spartan_lcl_sims.run import prepare, simulate_chunk


def load_run(output_dir, opsim_file=None):
    """Rebuild a run's context (survey, model, and chunk plan) from its run plan.

    Parameters
    ----------
    output_dir : str or Path
        The run's output directory.
    opsim_file : str or Path, optional
        The OpSim database, if it is not at the path recorded in the plan (e.g. for a run
        made on another machine). It must be the same OpSim.

    Returns
    -------
    context : run.RunContext
    """
    plan = read_plan(output_dir)
    config = copy.deepcopy(plan["config"])
    if opsim_file is not None:
        config["opsim"]["file"] = str(resolve_path(opsim_file))
    context = prepare(config)
    if context.plan.n_sim != plan["derived"]["n_sim"]:
        raise ValueError(
            f"Rebuilding the run in {output_dir} gives {context.plan.n_sim} objects, but the "
            f"run has {plan['derived']['n_sim']}: the OpSim or a package version differs."
        )
    return context


def regenerate_lightcurves(context, chunk, progress_bar=False):
    """Simulate one or more chunks of a run again.

    Parameters
    ----------
    context : run.RunContext
        The run, from load_run().
    chunk : int or list of int
        The chunk(s) to simulate. Object id i is in chunk i // chunk_size.
    progress_bar : bool
        Show LightCurveLynx's per-object progress bar.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame
        One row per object, as in the run's chunks/lightcurves_*.parquet files.
    """
    chunks = [chunk] if isinstance(chunk, int) else list(chunk)
    frames = [simulate_chunk(context, c, progress_bar=progress_bar) for c in chunks]
    return frames[0] if len(frames) == 1 else pd.concat(frames)


def read_lightcurves(output_dir, chunk, context=None):
    """A chunk's light curves: read from the run's files if it saved them, otherwise
    regenerated (which needs the run's context, from load_run()).
    """
    path = chunk_files.lightcurves_path(output_dir, chunk)
    if path.exists():
        return pd.read_parquet(path)
    if context is None:
        raise ValueError(
            f"The run in {output_dir} did not save chunk {chunk}'s light curves; pass "
            "context=load_run(output_dir) to regenerate them."
        )
    return regenerate_lightcurves(context, chunk)
