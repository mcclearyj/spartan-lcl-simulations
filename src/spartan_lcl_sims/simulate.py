"""Simulate the light curves."""

import numpy as np
from lightcurvelynx.simulate import simulate_lightcurves

# The truth values saved as their own columns of the light curve file, read from the
# parameters LightCurveLynx actually sampled for each object ("node_label.parameter").
# ra, dec, t0, and z (all true values) are always saved as columns by LightCurveLynx;
# z is renamed to redshift, to match the fit files.
TRUTH_COLS = {
    # Per-object SALT parameters.
    "source.x0": "true_x0",
    "source.x1": "true_x1",
    "source.c": "true_c",
    # Per-object standardized absolute magnitude (M0 plus this object's intrinsic scatter)
    # and distance modulus.
    "x0.m_abs": "true_M_abs",
    "x0.distmod": "true_mu",
}


def true_peak_mb(x0):
    """The peak apparent B-band magnitude of a SALT model with amplitude x0, so that
    mu = mB + alpha * x1 - beta * c - M_abs."""
    return -2.5 * np.log10(x0) + 10.635


def simulate(source, n_sim, survey, simulation_config, rng, id_start=0, progress_bar=True):
    """Simulate n_sim objects from the model.

    Parameters
    ----------
    source : SncosmoWrapperModel
        The model, from model.build_source().
    n_sim : int
        The number of objects to simulate.
    survey : Survey
        The survey, from survey.load_survey().
    simulation_config : dict
        The ``simulation`` section of the run config.
    rng : numpy.random.Generator
        The random number generator.
    id_start : int
        The id of the first object. Objects get the ids id_start, id_start + 1, ...
    progress_bar : bool
        Show LightCurveLynx's per-object progress bar.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame
        One row per simulated object, with its nested light curve, the true_* columns, and
        a ``params`` column holding every sampled parameter.
    """
    lightcurves = simulate_lightcurves(
        source,
        n_sim,
        survey.survey_info,
        rest_time_window_offset=tuple(simulation_config["rest_window"]),
        param_cols=list(TRUTH_COLS),
        rng=rng,
        progress_bar=progress_bar,
    )
    # LightCurveLynx numbers the objects of each call from 0.
    lightcurves["id"] += id_start

    # LightCurveLynx names each saved parameter column "node_parameter"; rename them to
    # true_*. Also rename the true redshift z to redshift, the name used in the fit files.
    lightcurves = lightcurves.rename(
        columns={name.replace(".", "_"): new_name for name, new_name in TRUTH_COLS.items()}
        | {"z": "redshift"}
    ).astype({new_name: float for new_name in TRUTH_COLS.values()})

    lightcurves["true_mB"] = true_peak_mb(lightcurves["true_x0"])
    return lightcurves
