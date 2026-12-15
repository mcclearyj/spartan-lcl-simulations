"""Fit the simulated light curves with SALT, and build the fit and selected catalogs."""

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


def fit_lightcurves(lightcurves, params_col, passband_group, salt_model, alpha, beta):
    """Fit every observed object (nobs > 0) that passes the pre-selection, in this process.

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

    Returns
    -------
    fit_rows : list of dict
        One row per fitted object, in the order of the light curves. Each row's idx is the
        object's row in ``lightcurves``.
    """
    salt_fitting.register_passbands(passband_group)

    observed = lightcurves["nobs"].to_numpy() > 0
    fit_rows = []
    for idx in np.flatnonzero(observed):
        task = (idx, lightcurves.iloc[idx]["lightcurve"], params_col.iloc[idx], salt_model, alpha, beta)
        row = salt_fitting.fit_one(task)
        if row is not None:
            fit_rows.append(row)
    return fit_rows


def build_fit_catalog(fit_rows, lightcurves, alpha, beta, M0):
    """Combine the fit rows with catalog columns from the light curves, apply the quality
    cuts, and compute the fitted mB and Tripp mu.

    Objects are identified by their id column.

    Returns
    -------
    fit_results : pandas.DataFrame
        One row per fitted object. Empty (with no columns) if there are no fit rows.
    """
    if not fit_rows:
        return pd.DataFrame()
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
    # A plain DataFrame indexed 0, 1, ...: the id column identifies the objects.
    return pd.DataFrame(fit_results).reset_index(drop=True)


def build_selected_catalog(fit_results):
    """The objects passing the quality cuts (passes_quality_cuts: the Mitra et al. (2026)
    cuts plus the light curve coverage cut), holding only what an observer
    would know: suitable for sharing in a BLIND run.

    Drops the injected true values (true_*), the columns computed with the true alpha, beta,
    and M0 (TRUTH_DERIVED_COLS), and the passes_* cut flags (all True here; they are kept in
    the full fit catalog). The redshift column is kept: it is the true redshift, standing in
    for a spectroscopic redshift.
    """
    if fit_results.empty:
        return fit_results
    good_fits = fit_results[fit_results["passes_quality_cuts"]]
    drop = [c for c in good_fits if c.startswith(("true_", "passes_"))] + TRUTH_DERIVED_COLS
    return good_fits.drop(columns=drop)
