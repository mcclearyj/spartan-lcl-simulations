"""Tests of the SALT fit's starting point and the light curve coverage cut, on two simulated
light curves (from a DR1-like run) for which sncosmo's own starting guess of t0 failed."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spartan_lcl_sims import salt_fitting

LIGHTCURVES = Path(__file__).parent / "data" / "t0_failure_lightcurves.csv"

# The true parameters of the two light curves.
TRUTH = {
    # Observed from 17 rest-frame days before peak. Starting from sncosmo's guess, the fit put
    # t0 16 days late (chi2 405 for 13 points).
    "prepeak_data": {"redshift": 0.26019293102862145, "t0": 61440.91974260691, "x0": 6.901511502689261e-05, "x1": 0.1712544530307098, "c": -0.05564965195184251},
    # Observed only from 10 rest-frame days after peak. Starting from sncosmo's guess, the fit
    # put t0 13 days late (chi2 1591 for 17 points), and passed the Mitra et al. cuts.
    "starts_after_peak": {"redshift": 0.06227620705019059, "t0": 61209.514996701655, "x0": 0.0010708028565763166, "x1": -0.11098576537711664, "c": 0.06247477671100185},
}  # fmt: skip


@pytest.fixture(autouse=True, scope="module")
def lsst_passbands():
    salt_fitting.register_passbands()


def fit(name):
    lightcurves = pd.read_csv(LIGHTCURVES)
    lightcurve = lightcurves[lightcurves["object"] == name].drop(columns="object")
    redshift = TRUTH[name]["redshift"]
    row = salt_fitting.fit_one(lightcurve, redshift, "salt3-nir", 0.17, 3.12)
    assert row is not None
    return salt_fitting.apply_quality_cuts(pd.DataFrame([{"redshift": redshift, **row}])).iloc[0]


@pytest.mark.parametrize("name", list(TRUTH))
def test_fit_recovers_t0(name):
    result = fit(name)
    assert abs(result["fit_t0"] - TRUTH[name]["t0"]) < 1.5
    assert abs(result["fit_t0"] - TRUTH[name]["t0"]) < 4 * result["err_t0"]


def test_coverage_cut():
    with_prepeak = fit("prepeak_data")
    assert with_prepeak["first_fit_phase"] < 0
    after_peak = fit("starts_after_peak")
    assert after_peak["first_fit_phase"] > salt_fitting.MAX_FIRST_PHASE
    # With the SALT model covariance in the fit, this object's sigma_t0 (about 2.5 days) is
    # close to the sigma_t0 < 2 cut, so that cut is left out; it passes every other cut.
    others = [c for c in salt_fitting.QUALITY_CUTS if c not in ("passes_phase_cut", "passes_err_t0")]
    assert all(after_peak[c] for c in others)
    assert not after_peak["passes_phase_cut"] and not after_peak["passes_quality_cuts"]


def test_no_points_in_fit_fails_coverage_cut():
    row = fit("prepeak_data").to_dict()
    row["first_fit_phase"] = np.nan
    assert not salt_fitting.apply_quality_cuts(pd.DataFrame([row]))["passes_quality_cuts"].iloc[0]
