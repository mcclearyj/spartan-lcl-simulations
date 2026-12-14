"""Helpers shared by the run and combine steps: file writing, memory use, and provenance."""

import datetime
import os
import platform
import resource
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

PROVENANCE_PACKAGES = [
    "spartan-lcl-sims",
    "lightcurvelynx",
    "sncosmo",
    "iminuit",
    "numpy",
    "scipy",
    "astropy",
    "pandas",
]


def write_atomically(path, write):
    """Call write(tmp_path), then rename tmp_path to path, so a file at path is always
    complete (a process killed part way through leaves only the temporary file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write(tmp_path)
    os.replace(tmp_path, path)


def write_yaml(path, data):
    """Write data to a YAML file, atomically."""

    def write(tmp_path):
        with open(tmp_path, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    write_atomically(path, write)


def read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def write_parquet(path, frame):
    """Write a DataFrame to parquet, atomically, without its index."""
    write_atomically(path, lambda tmp_path: frame.to_parquet(tmp_path, index=False))


def peak_memory_mb():
    """The peak resident memory of this process so far, in MB.

    For a worker process started by fork, this includes the memory it shares with the
    process that started it."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    return max_rss / 1e6 if sys.platform == "darwin" else max_rss / 1e3


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def provenance():
    """The versions of the packages and of the code used, and where it ran."""
    versions = {"python": platform.python_version()}
    for name in PROVENANCE_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        versions["spartan-lcl-sims git commit"] = commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        versions["spartan-lcl-sims git commit"] = None
    versions["host"] = platform.node()
    return versions
