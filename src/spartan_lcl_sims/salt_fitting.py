"""SALT light curve fitting helpers for LightCurveLynx simulations.

These live in a module (rather than in a notebook) so they can be run in parallel
with a process pool, both in a notebook and in batch jobs on a cluster.

Formerly jem-notebooks/salt_fitting_with_covmat.py.
"""

import numpy as np
import sncosmo
from astropy.table import Table
from scipy.stats import chi2

from lightcurvelynx.astro_utils.passbands import PassbandGroup

# LightCurveLynx fluxes are in nJy, which corresponds to an AB zero point of 2.5 * log10(3631 Jy / 1 nJy) = 31.4.
ZP_NJY = 2.5 * np.log10(3631.0e9)

FIT_PARAMS = ["t0", "x0", "x1", "c"]

# Only data within this rest-frame phase range (days from t0), SALT's well-trained range, is fit.
FIT_PHASE_RANGE = (-15.0, 45.0)

# Each fit starts from the best point of a grid (see grid_start()): t0 in steps of
# T0_GRID_STEP observer-frame days, and these values of x1 and c.
T0_GRID_STEP = 1.0
X1_GRID = (-2.0, -1.0, 0.0, 1.0, 2.0)
C_GRID = (-0.1, 0.0, 0.1, 0.25)

# Light curve coverage cut (Pantheon+, Scolnic et al. 2022, Sec. 2.2): the first point used in
# the fit must be before this rest-frame phase (days from the fitted t0).
MAX_FIRST_PHASE = 5.0

# Only fit bands whose rest-frame effective wavelength falls in SALT3's well-trained range (Mitra et al. 2025).
REST_WAVE_RANGE = (2800.0, 17000.0)

# Pre-fit selection (Mitra et al. 2026 cut 1): at least MIN_BANDS bands with a point at S/N > MIN_SNR.
MIN_BANDS = 3
MIN_SNR = 4.0

# Fit probability cut (Mitra et al. 2026 cut 6): the chi2 probability of the fit, from its chi2
# and number of degrees of freedom, must exceed this.
MIN_FIT_PROB = 0.05

# Mapping from LightCurveLynx filter name to the registered sncosmo band name.
BAND_NAMES = {}

# Mapping from the registered sncosmo band name to its effective wavelength (in Angstroms).
BAND_WAVE_EFF = {}


def register_passbands(passband_group=None, **kwargs):
    """Register LightCurveLynx's passbands with sncosmo so the fit uses exactly the same
    throughput curves as the simulation.

    The normalized system response is phi(lambda) ∝ T(lambda) / lambda, so multiplying by
    lambda recovers the (trimmed and resampled) throughput up to a constant.

    Parameters
    ----------
    passband_group : PassbandGroup, optional
        The passbands to register. If None, loads the LSST preset (passing along any kwargs).
    """
    if passband_group is None:
        passband_group = PassbandGroup.from_preset(preset="LSST", **kwargs)
    for pb in passband_group:
        waves = pb.normalized_system_response[:, 0]
        trans = pb.normalized_system_response[:, 1] * waves
        band = sncosmo.Bandpass(waves, trans / trans.max(), name=f"lcl_{pb.full_name}")
        sncosmo.register(band, force=True)
        BAND_NAMES[pb.filter_name] = band.name
        BAND_WAVE_EFF[band.name] = band.wave_eff
    return BAND_NAMES


def prepare_data(lightcurve, redshift, model, min_bands=MIN_BANDS, min_snr=MIN_SNR):
    """Build an sncosmo data table from one simulated light curve.

    Uses the *noisy* fluxes, drops saturated or invalid points, and drops bands that are
    not fully covered by the model at this redshift or whose rest-frame effective wavelength
    is outside REST_WAVE_RANGE (Mitra et al. 2026 cut 9).

    Objects are then pre-selected with Mitra et al. (2026) cut 1: at least min_bands bands
    must have a point with S/N > min_snr.

    Parameters
    ----------
    lightcurve : pandas.DataFrame or None
        The nested light curve for a single object.
    redshift : float
        The redshift of the object.
    model : sncosmo.Model
        The SALT model (used to check band overlap).
    min_bands : int
        The minimum number of bands with a point above min_snr.
    min_snr : float
        The S/N threshold for counting a band.

    Returns
    -------
    data : astropy.table.Table or None
        The data table, or None if the object does not pass the pre-selection.
    """
    if lightcurve is None or len(lightcurve) == 0:
        return None

    filters = np.asarray(lightcurve["filter"], dtype=str)
    mjd = np.asarray(lightcurve["mjd"], dtype=float)
    flux = np.asarray(lightcurve["flux"], dtype=float)
    fluxerr = np.asarray(lightcurve["fluxerr"], dtype=float)
    good = np.isfinite(flux) & np.isfinite(fluxerr) & (fluxerr > 0)
    good &= ~np.asarray(lightcurve["is_saturated"], dtype=bool)

    bands = np.array([BAND_NAMES[f] for f in filters])
    model.set(z=redshift)
    for band in np.unique(bands):
        rest_wave = BAND_WAVE_EFF[band] / (1.0 + redshift)
        if not model.bandoverlap(band) or not (REST_WAVE_RANGE[0] < rest_wave < REST_WAVE_RANGE[1]):
            good &= bands != band

    snr = np.zeros_like(flux)
    snr[good] = flux[good] / fluxerr[good]
    if len(np.unique(bands[good & (snr > min_snr)])) < min_bands:
        return None

    return Table(
        {
            "time": mjd[good],
            "band": bands[good],
            "flux": flux[good],
            "fluxerr": fluxerr[good],
            "zp": np.full(np.sum(good), ZP_NJY),
            "zpsys": np.full(np.sum(good), "ab"),
        }
    )


def grid_start(data, model, t0_bounds):
    """The starting point for a fit: the point of a (t0, x1, c) grid with the lowest chi2,
    with x0 solved for at each point.

    sncosmo's own starting guess puts the peak at the brightest point. For a light curve that
    begins after peak that is the first point, and the fit then gets stuck with a t0 days to
    weeks too late, while still reporting a small error. Searching a grid over t0 avoids this.

    SALT flux is proportional to x0 and, at fixed c, linear in x1, so for each c the model is
    computed at only x1 = 0 and x1 = 1, on a grid of rest-frame phases, and interpolated to
    every (t0, data point). At each grid point the best x0 follows from linear least squares.

    Parameters
    ----------
    data : astropy.table.Table
        The data to fit, from prepare_data().
    model : sncosmo.Model
        The SALT model, with its redshift set. Its other parameters are changed.
    t0_bounds : tuple of float
        The range of t0 to search (MJD).

    Returns
    -------
    start : dict or None
        The starting t0, x0, x1, and c, or None if no grid point has a positive x0.
    """
    z = model.get("z")
    time = np.asarray(data["time"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)
    weight = 1.0 / np.asarray(data["fluxerr"], dtype=float) ** 2
    bands = np.asarray(data["band"])

    rest_phases = np.arange(model.source.minphase(), model.source.maxphase() + 0.25, 0.5)
    t0_grid = np.arange(t0_bounds[0], t0_bounds[1] + T0_GRID_STEP / 2, T0_GRID_STEP)
    # The rest-frame phase of every data point for every t0 on the grid: (n_t0, n_points).
    phase = (time[None, :] - t0_grid[:, None]) / (1.0 + z)

    def model_flux(x1, c):
        """The model flux (with x0 = 1) of every data point, for every t0 on the grid."""
        model.set(t0=0.0, x0=1.0, x1=x1, c=c)
        out = np.zeros_like(phase)
        for band in np.unique(bands):
            in_band = bands == band
            curve = model.bandflux(band, rest_phases * (1.0 + z), zp=ZP_NJY, zpsys="ab")
            out[:, in_band] = np.interp(phase[:, in_band], rest_phases, curve, left=0.0, right=0.0)
        return out

    best_chisq, start = np.inf, None
    for c in C_GRID:
        flux_at_x1_0 = model_flux(0.0, c)
        flux_per_x1 = model_flux(1.0, c) - flux_at_x1_0
        for x1 in X1_GRID:
            m = flux_at_x1_0 + x1 * flux_per_x1
            mm = (weight * m * m).sum(axis=1)
            x0 = np.where(mm > 0, (weight * m * flux).sum(axis=1) / np.where(mm > 0, mm, 1.0), 0.0)
            chisq = (weight * (flux - x0[:, None] * m) ** 2).sum(axis=1)
            chisq[x0 <= 0] = np.inf
            i = np.argmin(chisq)
            if chisq[i] < best_chisq:
                best_chisq = chisq[i]
                start = {"t0": t0_grid[i], "x0": x0[i], "x1": x1, "c": c}
    return start


def fit_one(lightcurve, redshift, model_name, alpha, beta):
    """Fit a single object with a SALT model, holding the redshift fixed.

    The simulation's passbands must already be registered with sncosmo (register_passbands()).

    Parameters
    ----------
    lightcurve : pandas.DataFrame or None
        The object's light curve (filter, mjd, flux, fluxerr, is_saturated).
    redshift : float
        The object's redshift, held fixed in the fit.
    model_name : str
        The sncosmo SALT model to fit.
    alpha, beta : float
        The Tripp parameters used to propagate the fit covariance to mu.

    Returns
    -------
    row : dict or None
        The fit results and coverage statistics, or None if the object did not pass
        the pre-selection in prepare_data() or the fit failed.
    """
    if not BAND_NAMES:
        raise RuntimeError("Register the simulation's passbands (register_passbands()) before fitting.")

    model = sncosmo.Model(source=model_name)
    data = prepare_data(lightcurve, redshift, model)
    if data is None:
        return None

    # Stick with uniform priors but shrink range of x1.
    bounds = {
        "t0": (data["time"].min() - 30, data["time"].max() + 30),
        "x1": (-8, 8),
        "c": (-0.5, 0.5),
    }
    # Start from the best point of a grid search, not from sncosmo's guess (see grid_start()).
    start = grid_start(data, model, bounds["t0"])
    if start is None:
        return None
    model.set(**start)
    # modelcov=True adds the SALT model uncertainty to the data covariance, so the chi2, the
    # parameter errors (and the sigma_x1 and sigma_t0 cuts), and the covariance include it.
    # sncosmo fits once without it, then refits with it until the parameters converge.
    try:
        result, fitted_model = sncosmo.fit_lc(
            data,
            model,
            FIT_PARAMS,
            bounds=bounds,
            phase_range=FIT_PHASE_RANGE,
            guess_t0=False,
            guess_amplitude=False,
            warn=False,
            modelcov=False,
        )
    except (RuntimeError, ValueError, sncosmo.fitting.DataQualityError):
        return None

    # Record the light curve coverage relative to the *fitted* t0, for the quality cuts.
    fit_phase = (data["time"] - fitted_model["t0"]) / (1.0 + redshift)
    snr = data["flux"] / data["fluxerr"]
    in_fit = (fit_phase > FIT_PHASE_RANGE[0]) & (fit_phase < FIT_PHASE_RANGE[1])

    # The number of bands with maximum S/N > 4 among the points used in the fit (Mitra et al. 2025 cut 1).
    n_bands_snr4 = len(np.unique(data["band"][in_fit & (snr > 4.0)]))

    row = {
        "success": result.success,
        "ndof": result.ndof,
        "chisq": result.chisq,
        "n_bands_snr4": n_bands_snr4,
        # The rest-frame phase (days from the fitted t0) of the first point used in the fit.
        "first_fit_phase": float(fit_phase[in_fit].min()) if np.any(in_fit) else np.nan,
    }
    for name in FIT_PARAMS:
        row[f"fit_{name}"] = result.parameters[result.param_names.index(name)]
        row[f"err_{name}"] = result.errors.get(name, np.nan)

    # sncosmo.fit_lc already computes the covariance of the FITTED parameters.
    # Its axes follow result.vparam_names (NOT result.param_names, which also
    # includes the fixed redshift). Save the ten independent entries of the
    # symmetric 4x4 matrix as scalar columns that are easy to write to Parquet.
    names = list(result.vparam_names)
    cov = result.covariance
    cov = None if cov is None else np.asarray(cov, dtype=float)
    valid_cov = (
        cov is not None and cov.shape == (len(names), len(names)) and np.all(np.isfinite(cov))
    )
    cov_index = {name: i for i, name in enumerate(names)}
    row["covariance_available"] = bool(valid_cov and all(p in cov_index for p in FIT_PARAMS))

    for i, p in enumerate(FIT_PARAMS):
        for q in FIT_PARAMS[i:]:
            row[f"cov_{p}_{q}"] = (
                float(cov[cov_index[p], cov_index[q]]) if row["covariance_available"] else np.nan
            )
    # Propagate the fitted (x0, x1, c) covariance into the Tripp mu variance.
    # These errors include the photometric noise and the SALT model uncertainty;
    # intrinsic magnitude scatter is added separately at the cosmological likelihood stage.
    mu_var = np.nan
    x0 = float(fitted_model["x0"])
    if row["covariance_available"] and np.isfinite(x0) and x0 > 0:
        jacobian = np.array(
            [
                -2.5 / (np.log(10.0) * x0),
                alpha,
                -beta,
            ]
        )
        indices = [cov_index[p] for p in ["x0", "x1", "c"]]
        cov_mu = cov[np.ix_(indices, indices)]
        mu_var = float(jacobian @ cov_mu @ jacobian)

    if not np.isfinite(mu_var) or mu_var < 0.0:
        mu_var = np.nan
    row["var_mu_fit"] = mu_var
    row["err_mu_fit"] = np.sqrt(mu_var)
    return row


# The individual cuts making up each selection, as {column name: description}. Each column is
# True where the object passes that one cut.
QUALITY_CUTS = {
    "passes_converged": "converged fit with ndof > 0",
    "passes_x1": "|x1| < 3 (Mitra26 cut 2)",
    "passes_c": "|c| < 0.3 (Mitra26 cut 3)",
    "passes_err_x1": "sigma_x1 < 1 (Mitra26 cut 4)",
    "passes_err_t0": "sigma_t0 < 2 days (Mitra26 cut 5)",
    "passes_fit_prob": f"fit probability > {MIN_FIT_PROB:g} (Mitra26 cut 6)",
    "passes_redshift": "0.01 < z < 1.4 (Mitra26 cut 8, true redshift)",
    "passes_phase_cut": f"first point used in the fit before +{MAX_FIRST_PHASE:g} rest-frame "
        "days from the fitted t0 (Pantheon+)"
}


def apply_quality_cuts(fit_results):
    """Add columns flagging the objects that pass each light curve quality cut.

    One boolean column is added per individual cut (the keys of QUALITY_CUTS), plus
    passes_quality_cuts, the AND of them all, which is the selection of the selected catalog.
    Also adds reduced_chisq (for diagnostics) and fit_prob, the chi2 probability of the fit.

    The Mitra et al. (2026) cuts: a converged fit with |x1| < 3 (cut 2), |c| < 0.3 (cut 3),
    sigma_x1 < 1 (cut 4), sigma_t0 < 2 days (cut 5), fit probability > 0.05 (cut 6), and
    0.01 < z < 1.4 (cut 8, applied to the true redshift). Cut 9 is applied when choosing the
    bands to fit in prepare_data(), which also applies a looser, all-phase version of cut 1
    before fitting. Cut 7 (the redshift range of their spectroscopic low-z sample) does not
    apply here.

    The light curve coverage cut (passes_phase_cut) is added to them: without a point before
    about +5 rest-frame days, the fit can place t0 days to weeks too late while reporting a
    small sigma_t0, which the Mitra cuts do not catch.
    """
    fit_results["reduced_chisq"] = fit_results["chisq"] / fit_results["ndof"]
    # The probability of a chi2 at least this large; NaN (failing the cut) when ndof < 1.
    ndof = fit_results["ndof"].to_numpy(dtype=float)
    fit_results["fit_prob"] = np.where(
        ndof >= 1, chi2.sf(fit_results["chisq"].to_numpy(dtype=float), np.maximum(ndof, 1)), np.nan
    )

    # Selected Mitra et al. (2026) selections
    fit_results["passes_converged"] = fit_results["success"] & (fit_results["ndof"] > 0)
    fit_results["passes_x1"] = fit_results["fit_x1"].abs() < 3.0
    fit_results["passes_c"] = fit_results["fit_c"].abs() < 0.3
    fit_results["passes_err_x1"] = fit_results["err_x1"] < 1.0
    fit_results["passes_err_t0"] = fit_results["err_t0"] < 2.0
    fit_results["passes_fit_prob"] = fit_results["fit_prob"] > MIN_FIT_PROB
    fit_results["passes_redshift"] = (fit_results["redshift"] > 0.01) & (
        fit_results["redshift"] < 1.4
    )
    # Light curve coverage (Pantheon+, Scolnic et al. 2022). NaN (no points in the fit) fails.
    fit_results["passes_phase_cut"] = fit_results["first_fit_phase"] < MAX_FIRST_PHASE

    fit_results["passes_quality_cuts"] = fit_results[list(QUALITY_CUTS)].all(
        axis=1
    )
    return fit_results
