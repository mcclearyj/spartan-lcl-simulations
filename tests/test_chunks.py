import numpy as np
import pytest

from spartan_lcl_sims.chunks import ChunkPlan, parse_chunk_spec


def test_id_ranges_cover_every_object_once():
    plan = ChunkPlan(n_sim=1003, chunk_size=250, seed=1)
    assert plan.n_chunks == 5
    ranges = [plan.id_range(chunk) for chunk in range(plan.n_chunks)]
    assert ranges[0] == (0, 250)
    assert ranges[-1] == (1000, 1003)
    ids = np.concatenate([np.arange(*r) for r in ranges])
    np.testing.assert_array_equal(ids, np.arange(1003))


def test_chunk_rngs_independent_of_run_size():
    small, large = ChunkPlan(1000, 100, seed=42), ChunkPlan(50_000, 100, seed=42)
    np.testing.assert_array_equal(small.rng(3).random(5), large.rng(3).random(5))
    assert not np.array_equal(small.rng(3).random(5), small.rng(4).random(5))
    assert not np.array_equal(small.rng(3).random(5), ChunkPlan(1000, 100, seed=43).rng(3).random(5))


def test_chunk_out_of_range():
    plan = ChunkPlan(100, 50, seed=0)
    with pytest.raises(ValueError):
        plan.id_range(2)


@pytest.mark.parametrize(
    "spec, expected",
    [(None, [0, 1, 2, 3, 4, 5]), ("all", [0, 1, 2, 3, 4, 5]), ("0-2,5", [0, 1, 2, 5]), ("4,1,1", [1, 4])],
)
def test_parse_chunk_spec(spec, expected):
    assert parse_chunk_spec(spec, 6) == expected


@pytest.mark.parametrize("spec", ["6", "3-1", "0-6"])
def test_parse_chunk_spec_rejects(spec):
    with pytest.raises(ValueError):
        parse_chunk_spec(spec, 6)
