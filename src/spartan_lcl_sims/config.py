"""Load a run configuration from YAML and build the objects it describes."""

import copy
import os
from pathlib import Path

import astropy.cosmology
import yaml

# The top-level sections every config must have.
REQUIRED_SECTIONS = ["output", "opsim", "cosmology", "population", "simulation", "fitting"]

# The config values that are file system paths, as (section, key). Environment variables
# (e.g. $SCRATCH) and ~ are expanded; relative paths are taken relative to the current
# working directory.
PATH_KEYS = [("output", "dir"), ("opsim", "file")]


def load_config(path):
    """Read a YAML run configuration and resolve its paths.

    Parameters
    ----------
    path : str or Path
        The YAML config file.

    Returns
    -------
    config : dict
        The configuration, with every value in PATH_KEYS replaced by an absolute path string.
    """
    with open(path) as f:
        config = yaml.safe_load(f)

    missing = [name for name in REQUIRED_SECTIONS if name not in config]
    if missing:
        raise ValueError(f"Config {path} is missing the section(s): {', '.join(missing)}")

    config = copy.deepcopy(config)
    for section, key in PATH_KEYS:
        config[section][key] = str(resolve_path(config[section][key]))
    return config


def resolve_path(path):
    """Expand environment variables and ~ in a path, and make it absolute."""
    expanded = os.path.expandvars(os.path.expanduser(str(path)))
    if "$" in expanded:
        raise ValueError(f"Path {path!r} uses an environment variable that is not set.")
    return Path(expanded).resolve()


def build_cosmology(cosmology_config):
    """Build an astropy cosmology from its config section.

    Parameters
    ----------
    cosmology_config : dict
        ``{"class": <name of an astropy.cosmology class>, "params": {<constructor arguments>}}``,
        for example ``{"class": "Flatw0waCDM", "params": {"H0": 73.0, "Om0": 0.3, "w0": -0.9,
        "wa": 0.3}}``.

    Returns
    -------
    cosmology : astropy.cosmology.Cosmology
    """
    name = cosmology_config["class"]
    cls = getattr(astropy.cosmology, name, None)
    if not (isinstance(cls, type) and issubclass(cls, astropy.cosmology.Cosmology)):
        raise ValueError(f"{name!r} is not an astropy.cosmology class.")
    return cls(**cosmology_config.get("params", {}))
