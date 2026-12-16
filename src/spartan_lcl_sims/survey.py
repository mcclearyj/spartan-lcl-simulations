"""The survey: the visits of an OpSim within the survey window, the footprint the SNe are
placed in, and the LSST passbands."""

import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.survey_info import SurveyInfo

logger = logging.getLogger(__name__)


@dataclass
class Survey:
    """The visits and passbands that define the simulated survey."""

    obs_table: OpSim  # The visits that observe the SNe (opsim.visits_where).
    footprint_table: OpSim  # The visits whose fields make up the footprint (opsim.footprint_where).
    passband_group: PassbandGroup
    survey_info: SurveyInfo
    t_start: float  # MJD of the first visit in the OpSim.
    t_end: float  # MJD of the end of the survey window.


def load_survey(opsim_config):
    """Load the visits within the survey window and build the SurveyInfo.

    The visits are selected twice, for two different jobs:

    - The footprint visits (``footprint_where``): the union of their fields is the footprint,
      where the SNe are placed and whose area sets the expected number of SNe.
    - The observing visits (``visits_where``): an SN is observed by every one of these whose
      field contains it. This selection should not be restricted to a sky region
      (``target_name``), because the region tag belongs to the whole pointing: a visit tagged
      with a neighboring region (e.g. dusty_plane) can still cover SNe inside the footprint.

    Parameters
    ----------
    opsim_config : dict
        The ``opsim`` section of the run config (file, survey_days, footprint_where,
        visits_where).

    Returns
    -------
    survey : Survey
    """
    opsim_file = opsim_config["file"]
    with closing(sqlite3.connect(opsim_file)) as con:
        t_start = con.execute("SELECT MIN(observationStartMJD) FROM observations").fetchone()[0]
        t_end = t_start + opsim_config["survey_days"]
        in_window = f"observationStartMJD < {t_end}"

        # A footprint visit that is not an observing visit would place SNe in its field
        # without observing them in it.
        n_unobserved = con.execute(
            f"SELECT COUNT(*) FROM observations WHERE {in_window}"
            f" AND ({opsim_config['footprint_where']}) AND NOT ({opsim_config['visits_where']})"
        ).fetchone()[0]
    if n_unobserved:
        logger.warning(
            "%d footprint visits are not observing visits (opsim.footprint_where selects "
            "visits that opsim.visits_where excludes), so SNe in their fields miss them.",
            n_unobserved,
        )

    def load_visits(where):
        query = f"SELECT * FROM observations WHERE {in_window} AND ({where})"
        return OpSim.from_db(opsim_file, sql_query=query)

    obs_table = load_visits(opsim_config["visits_where"])
    footprint_table = load_visits(opsim_config["footprint_where"])

    # The noise model takes everything it needs (zero points, sky, seeing) from the OpSim.
    passband_group = PassbandGroup.from_preset(preset="LSST")
    survey_info = SurveyInfo(obstable=obs_table, passbands=passband_group, survey_name="LSST")
    return Survey(obs_table, footprint_table, passband_group, survey_info, t_start, t_end)
