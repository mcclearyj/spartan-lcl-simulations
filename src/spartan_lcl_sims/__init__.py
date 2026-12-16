"""LightCurveLynx simulations and SALT fits of a Rubin DR1-like SN Ia sample."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("spartan-lcl-sims")
except PackageNotFoundError:  # Running from a source tree that is not installed.
    __version__ = "unknown"
