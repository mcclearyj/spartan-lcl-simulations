"""Fit the simulated light curves with SALT, and build the fit and selected catalogs."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from spartan_lcl_sims import salt_fitting
from spartan_lcl_sims.simulate import true_peak_mb

# Columns copied from the light curve (truth) file into the fit file. id, ra, and dec are
# kept in the blind selected catalog; true_mu and true_mB are not.
CATALOG_COLS = ["id", "ra", "dec"]
TRUTH_COPY_COLS = ["true_mu", "true_mB"]

# Columns computed with the true alpha, beta, M0, which an observer would have to infer.
# They are dropped from the blind selected catalog.
TRUTH_DERIVED_COLS = ["fit_mu", "var_mu_fit", "err_mu_fit"]


def available_cpus():
    """The number of CPUs this process may use: the Slurm allocation when running in a Slurm
    job, otherwise the CPUs the process is allowed to run on. (os.cpu_count() counts every
    CPU on the node, which on a shared cluster node is more than the job was given.)"""
    if "SLURM_CPUS_PER_TASK" in os.environ:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    if hasattr(os, "sched_getaffinity"):  # Linux
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def resolve_n_workers(n_workers):
    """Turn the config's n_workers (an integer or "auto") into a number of processes."""
    if n_workers == "auto":
        return available_cpus()
    n_workers = int(n_workers)
    if n_workers < 1:
        raise ValueError(f"n_workers must be at least 1 or 'auto'; got {n_workers}.")
    return n_workers


def fit_lightcurves(lightcurves, params_col, passband_group, salt_model, alpha, beta, n_workers=1):
    """Fit every observed object (nobs > 0) that passes the pre-selection.

    Parameters
    ----------
    lightcurves : pandas.DataFrame
        The simulated objects, with a nested ``lightcurve`` column and ``nobs``.
    params_col : pandas.Series
        The sampled parameters of each object (the ``params`` column of the simulation).
    passband_group : PassbandGroup
        The passbands used in the simulation, registered with sncosmo for the fit.
    salt_model : str
        The sncosmo model to fit.
    alpha, beta : float
        The Tripp parameters used to propagate the fit covariance to mu.
    n_workers : int
        The number of processes. 1 fits in this process.

    Returns
    -------
    fit_rows : list of dict
        One row per fitted object, in the order of the light curve file.
    """
    salt_fitting.register_passbands(passband_group)

    observed = lightcurves["nobs"].to_numpy() > 0
    fit_tasks = [
        (idx, lightcurves.iloc[idx]["lightcurve"], params_col.iloc[idx], salt_model, alpha, beta)
        for idx in np.flatnonzero(observed)
    ]

    if n_workers == 1:
        results = map(salt_fitting.fit_one, fit_tasks)
        return [row for row in results if row is not None]

    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=salt_fitting.register_passbands
    ) as executor:
        results = executor.map(salt_fitting.fit_one, fit_tasks, chunksize=100)
        return [row for row in results if row is not None]


def build_fit_catalog(fit_rows, lightcurves, alpha, beta, M0):
    """Combine the fit rows with catalog columns from the light curves, apply the quality
    cuts, and compute the fitted mB and Tripp mu.

    The index (idx) is the object's row in the light curve file.

    Returns
    -------
    fit_results : pandas.DataFrame
    """
    if not fit_rows:
        raise ValueError("No objects passed the pre-selection, so there is nothing to fit.")
    fit_results = salt_fitting.apply_quality_cuts(pd.DataFrame(fit_rows).set_index("idx"))

    fit_results = pd.concat(
        [lightcurves.loc[fit_results.index, CATALOG_COLS + TRUTH_COPY_COLS], fit_results],
        axis=1,
    )

    # Convert the fitted SALT amplitude to apparent B-band magnitude, then the Tripp mu.
    # The fit covariance was already propagated to var_mu_fit in salt_fitting.fit_one(),
    # holding redshift, alpha, beta, and M0 fixed.
    fit_results["fit_mB"] = true_peak_mb(fit_results["fit_x0"].where(fit_results["fit_x0"] > 0))
    fit_results["fit_mu"] = (
        fit_results["fit_mB"] + alpha * fit_results["fit_x1"] - beta * fit_results["fit_c"] - M0
    )
    return fit_results


def build_selected_catalog(fit_results):
    """The objects passing the Mitra et al. (2026) cuts, holding only what an observer
    would know: suitable for sharing in a BLIND run.

    Drops the injected true values (true_*), the columns computed with the true alpha, beta,
    and M0 (TRUTH_DERIVED_COLS), and the passes_* cut flags (all True here; they are kept in
    the full fit catalog). The redshift column is kept: it is the true redshift, standing in
    for a spectroscopic redshift.
    """
    good_fits = fit_results[fit_results["passes_mitra_cuts"]]
    drop = [c for c in good_fits if c.startswith(("true_", "passes_"))] + TRUTH_DERIVED_COLS
    return good_fits.drop(columns=drop)
