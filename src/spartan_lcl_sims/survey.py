"""The survey: the first year of WFD visits from an OpSim, and the LSST passbands."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass

from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.survey_info import SurveyInfo


@dataclass
class Survey:
    """The visits and passbands that define the simulated survey."""

    obs_table: OpSim
    passband_group: PassbandGroup
    survey_info: SurveyInfo
    t_start: float  # MJD of the first visit in the OpSim.
    t_end: float  # MJD of the end of the survey window.


def load_survey(opsim_config):
    """Load the WFD visits within the survey window and build the SurveyInfo.

    Parameters
    ----------
    opsim_config : dict
        The ``opsim`` section of the run config (file, survey_days, wfd_where).

    Returns
    -------
    survey : Survey
    """
    opsim_file = opsim_config["file"]
    with closing(sqlite3.connect(opsim_file)) as con:
        t_start = con.execute("SELECT MIN(observationStartMJD) FROM observations").fetchone()[0]
    t_end = t_start + opsim_config["survey_days"]

    query = (
        f"SELECT * FROM observations WHERE observationStartMJD < {t_end}"
        f" AND ({opsim_config['wfd_where']})"
    )
    obs_table = OpSim.from_db(opsim_file, sql_query=query)

    # The noise model takes everything it needs (zero points, sky, seeing) from the OpSim.
    passband_group = PassbandGroup.from_preset(preset="LSST")
    survey_info = SurveyInfo(obstable=obs_table, passbands=passband_group, survey_name="LSST")
    return Survey(obs_table, passband_group, survey_info, t_start, t_end)
