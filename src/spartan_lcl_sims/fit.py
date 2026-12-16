"""Fit the simulated light curves with SALT, and build the fit and selected catalogs."""

import numpy as np
import pandas as pd

from spartan_lcl_sims import salt_fitting
from spartan_lcl_sims.simulate import true_peak_mb

# Columns copied from the light curve file into the fit catalog, as {light curve column: fit
# catalog column}: the object's id, position, and (true) redshift, and its other true
# parameters. The blind selected catalog keeps id, ra, dec, and redshift, and drops true_*.
LIGHTCURVE_COLS = {
    "id": "id",
    "ra": "ra",
    "dec": "dec",
    "redshift": "redshift",
    "t0": "true_t0",
    "true_x0": "true_x0",
    "true_x1": "true_x1",
    "true_c": "true_c",
    "true_M_abs": "true_M_abs",
    "true_mu": "true_mu",
    "true_mB": "true_mB",
}

# Columns computed with the true alpha, beta, M0, which an observer would have to infer.
# They are dropped from the blind selected catalog.
TRUTH_DERIVED_COLS = ["fit_mu", "var_mu_fit", "err_mu_fit"]


def build_simulated_catalog(lightcurves):
    """One row per simulated object, observed or not, without its light curve: the
    LIGHTCURVE_COLS (id, position, redshift, and true parameters) and its number of
    observations, nobs.

    Returns
    -------
    simulated : pandas.DataFrame
    """
    columns = list(LIGHTCURVE_COLS) + ["nobs"]
    simulated = pd.DataFrame(lightcurves[columns]).rename(columns=LIGHTCURVE_COLS)
    return simulated.reset_index(drop=True)


def fit_lightcurves(lightcurves, passband_group, salt_model, alpha, beta):
    """Fit every observed object (nobs > 0) that passes the pre-selection, in this process.

    Parameters
    ----------
    lightcurves : pandas.DataFrame
        The simulated objects, with id, redshift, nobs, and a nested ``lightcurve`` column.
    passband_group : PassbandGroup
        The passbands used in the simulation, registered with sncosmo for the fit.
    salt_model : str
        The sncosmo model to fit.
    alpha, beta : float
        The Tripp parameters used to propagate the fit covariance to mu.

    Returns
    -------
    fit_rows : list of dict
        One row per fitted object, in the order of the light curves, identified by its id.
    """
    salt_fitting.register_passbands(passband_group)

    fit_rows = []
    for i in np.flatnonzero(lightcurves["nobs"].to_numpy() > 0):
        obj = lightcurves.iloc[i]
        row = salt_fitting.fit_one(obj["lightcurve"], obj["redshift"], salt_model, alpha, beta)
        if row is not None:
            fit_rows.append({"id": obj["id"], **row})
    return fit_rows


def build_fit_catalog(fit_rows, lightcurves, alpha, beta, M0):
    """Combine the fit rows with the catalog and truth columns of the light curves
    (LIGHTCURVE_COLS), apply the quality cuts, and compute the fitted mB and Tripp mu.

    Objects are identified by their id column.

    Returns
    -------
    fit_results : pandas.DataFrame
        One row per fitted object. Empty (with no columns) if there are no fit rows.
    """
    if not fit_rows:
        return pd.DataFrame()
    truth = build_simulated_catalog(lightcurves).drop(columns="nobs")
    fit_results = truth.merge(pd.DataFrame(fit_rows), on="id", validate="one_to_one")
    fit_results = salt_fitting.apply_quality_cuts(fit_results)

    # Convert the fitted SALT amplitude to apparent B-band magnitude, then the Tripp mu.
    # The fit covariance was already propagated to var_mu_fit in salt_fitting.fit_one(),
    # holding redshift, alpha, beta, and M0 fixed.
    fit_results["fit_mB"] = true_peak_mb(fit_results["fit_x0"].where(fit_results["fit_x0"] > 0))
    fit_results["fit_mu"] = (
        fit_results["fit_mB"] + alpha * fit_results["fit_x1"] - beta * fit_results["fit_c"] - M0
    )
    return fit_results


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
