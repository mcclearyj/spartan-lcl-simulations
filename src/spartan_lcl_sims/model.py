"""The rate-normalized SN Ia population and the LightCurveLynx model that samples it."""

from dataclasses import dataclass

import numpy as np
from lightcurvelynx.astro_utils.snia_utils import (
    DistModFromRedshift,
    X0FromDistMod,
    num_snia_per_redshift_bin,
    snia_volumetric_rates,
)
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.ra_dec_sampler import ApproximateMOCSampler
from lightcurvelynx.math_nodes.scipy_random import SamplePDF
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import LinearDecay, ZeroPadding

FULL_SKY_DEG2 = 41253.0


@dataclass
class Population:
    """The rate normalization of the simulated population."""

    area_deg2: float  # Area of the WFD footprint.
    t0_low: float  # The (padded) window t0 is sampled from, in MJD.
    t0_high: float
    n_total: float  # Expected number of SNe Ia with z_min < z < z_max and t0 in the window.

    @property
    def t0_years(self):
        return (self.t0_high - self.t0_low) / 365.25


def t0_window(survey, population_config, simulation_config):
    """The window t0 is sampled from: the survey window, padded so that objects peaking
    just before the survey starts (or just after it ends) still contribute partial light
    curves. At z = z_max the rest-frame window covers observer-frame
    [rest_min * (1 + z_max), rest_max * (1 + z_max)].
    """
    rest_min, rest_max = simulation_config["rest_window"]
    z_max = population_config["z_max"]
    pad_before = rest_max * (1.0 + z_max)
    pad_after = -rest_min * (1.0 + z_max)
    return survey.t_start - pad_before, survey.t_end + pad_after


def compute_population(survey, cosmology, population_config, simulation_config):
    """Compute the footprint area and the expected number of SNe Ia in the t0 window.

    Returns
    -------
    population : Population
    """
    moc = survey.footprint_table.build_moc(max_depth=simulation_config["moc_depth"])
    area_deg2 = moc.sky_fraction * FULL_SKY_DEG2
    solid_angle = area_deg2 * (np.pi / 180.0) ** 2

    t0_low, t0_high = t0_window(survey, population_config, simulation_config)
    n_per_bin, _ = num_snia_per_redshift_bin(
        zmin=population_config["z_min"],
        zmax=population_config["z_max"],
        znbins=simulation_config["rate_z_bins"],
        solid_angle=solid_angle,
        cosmology=cosmology,
    )
    t0_years = (t0_high - t0_low) / 365.25
    return Population(area_deg2, t0_low, t0_high, n_per_bin.sum() * t0_years)


def make_snia_dndz(cosmology):
    """The (unnormalized) number of SNe Ia per unit redshift per year of observer time,
    dN/dz ∝ r_v(z) dV_c/dz / (1 + z)."""

    def snia_dndz(z):
        return snia_volumetric_rates(z) * cosmology.differential_comoving_volume(z).value / (1.0 + z)

    return snia_dndz


def build_source(survey, cosmology, population, population_config, simulation_config):
    """Build the SALT model, with every parameter wired to its sampler.

    The node labels give the sampled values stable names (for example "x0.m_abs") in the
    saved parameters, which the truth columns of the light curve file are built from.

    Returns
    -------
    source : SncosmoWrapperModel
    """
    # Redshifts follow the rate-normalized distribution. SamplePDF only needs a function
    # proportional to the PDF.
    redshift_sampler = SamplePDF(
        make_snia_dndz(cosmology),
        domain=(population_config["z_min"], population_config["z_max"]),
    )

    # Positions are sampled uniformly from the survey footprint.
    coverage_sampler = ApproximateMOCSampler.from_obstable(
        survey.footprint_table, depth=simulation_config["moc_depth"]
    )

    # The distance modulus, from the same cosmology as the rates.
    distmod_func = DistModFromRedshift(redshift_sampler, cosmology=cosmology, node_label="distmod")

    x1_func = NumpyRandomFunc(
        "normal",
        loc=population_config["x1"]["mean"],
        scale=population_config["x1"]["sigma"],
        node_label="x1",
    )
    c_func = NumpyRandomFunc(
        "normal",
        loc=population_config["c"]["mean"],
        scale=population_config["c"]["sigma"],
        node_label="c",
    )
    # The standardized absolute magnitude, M0 plus this object's intrinsic scatter.
    m_abs_func = NumpyRandomFunc(
        "normal",
        loc=population_config["M0"],
        scale=population_config["M_abs_scatter"],
        node_label="M_abs",
    )

    # x0 from the other parameters, with the Tripp formula.
    x0_func = X0FromDistMod(
        distmod=distmod_func,
        x1=x1_func,
        c=c_func,
        alpha=population_config["alpha"],
        beta=population_config["beta"],
        m_abs=m_abs_func,
        node_label="x0",
    )

    # t0 is sampled uniformly over the (padded) survey window.
    t0_func = NumpyRandomFunc("uniform", low=population.t0_low, high=population.t0_high)

    return SncosmoWrapperModel(
        simulation_config["salt_model"],
        t0=t0_func,
        x0=x0_func,
        x1=x1_func,
        c=c_func,
        ra=coverage_sampler.ra,
        dec=coverage_sampler.dec,
        redshift=redshift_sampler,
        node_label="source",
        # Linear decay to zero past the model's phase range.
        time_extrapolation=LinearDecay(simulation_config["time_extrapolation_days"]),
        # SALT is only defined above 2000 Å in the rest frame; use zero flux outside the
        # model's wavelength range.
        wave_extrapolation=ZeroPadding(),
    )
