"""Split a run into chunks: the unit of work, random numbers, object ids, and output files.

Chunk i holds the objects with ids [i * chunk_size, min((i + 1) * chunk_size, n_sim)). Its
random numbers come from its own stream, SeedSequence(seed, spawn_key=(i,)), so a chunk's
results depend only on the config and i: not on the number of chunks, on which process runs
it, or on what that process ran before.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHUNK_DIR = "chunks"


@dataclass(frozen=True)
class ChunkPlan:
    """How a run of n_sim objects is split into chunks."""

    n_sim: int
    chunk_size: int
    seed: int

    def __post_init__(self):
        if self.n_sim < 1:
            raise ValueError(f"n_sim must be at least 1; got {self.n_sim}.")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1; got {self.chunk_size}.")

    @property
    def n_chunks(self):
        return -(-self.n_sim // self.chunk_size)  # Ceiling division.

    def id_range(self, chunk):
        """The ids [start, stop) of the objects in a chunk."""
        self.check(chunk)
        start = chunk * self.chunk_size
        return start, min(start + self.chunk_size, self.n_sim)

    def rng(self, chunk):
        """The chunk's random number generator, independent of every other chunk's."""
        self.check(chunk)
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(chunk,)))

    def check(self, chunk):
        if not 0 <= chunk < self.n_chunks:
            raise ValueError(f"Chunk {chunk} is not in this run's chunks 0-{self.n_chunks - 1}.")


def parse_chunk_spec(spec, n_chunks):
    """Turn a chunk selection like "0-9,15,20-24" into a sorted list of chunk numbers.

    None or "all" selects every chunk.
    """
    if spec is None or spec == "all":
        return list(range(n_chunks))
    chunks = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(x) for x in part.split("-", 1))
            if last < first:
                raise ValueError(f"Chunk range {part!r} is backwards.")
            chunks.update(range(first, last + 1))
        elif part:
            chunks.add(int(part))
    bad = sorted(c for c in chunks if not 0 <= c < n_chunks)
    if bad:
        raise ValueError(f"Chunks {bad} are not in this run's chunks 0-{n_chunks - 1}.")
    return sorted(chunks)


def chunk_path(output_dir, kind, chunk, suffix):
    """The path of one of a chunk's files, e.g. chunks/fits_00012.parquet."""
    return Path(output_dir) / CHUNK_DIR / f"{kind}_{chunk:05d}{suffix}"


def summary_path(output_dir, chunk):
    """The chunk's summary file. It is written last, so it marks the chunk as complete."""
    return chunk_path(output_dir, "chunk", chunk, ".yaml")


def fits_path(output_dir, chunk):
    return chunk_path(output_dir, "fits", chunk, ".parquet")


def lightcurves_path(output_dir, chunk):
    return chunk_path(output_dir, "lightcurves", chunk, ".parquet")


def simulated_path(output_dir, chunk):
    """The chunk's per-object table: every simulated object, without its light curve."""
    return chunk_path(output_dir, "simulated_lightcurves", chunk, ".parquet")


def is_complete(output_dir, chunk):
    return summary_path(output_dir, chunk).exists()


def remove_chunk(output_dir, chunk):
    """Delete a chunk's files, summary first, so the chunk is marked incomplete while the
    rest are deleted."""
    for path in [summary_path, fits_path, lightcurves_path, simulated_path]:
        path(output_dir, chunk).unlink(missing_ok=True)


def remove_all_chunks(output_dir):
    """Delete every chunk file of the run in output_dir (and leftover temporary files), but
    nothing else in its chunks directory."""
    chunk_dir = Path(output_dir) / CHUNK_DIR
    if not chunk_dir.is_dir():
        return
    patterns = [
        "chunk_*.yaml",
        "fits_*.parquet",
        "lightcurves_*.parquet",
        "simulated_lightcurves_*.parquet",
        ".*.tmp",
    ]
    for pattern in patterns:
        for path in chunk_dir.glob(pattern):
            path.unlink()
