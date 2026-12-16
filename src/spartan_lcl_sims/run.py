"""Run a simulation: load the survey and build the model once, then simulate and fit the
run's chunks in a pool of worker processes, and combine them when they are all done.

The process that calls run() is the *driver*. It loads the survey and builds the model, then
starts the workers. On Linux the workers are started by fork, so each starts as a copy of
the driver, with the survey and model already in memory. Elsewhere (macOS) they are started
fresh, and each loads the survey and builds the model once when it starts. Each worker then
runs whole chunks, one after another: simulate the chunk's objects, fit them, and write the
chunk's files.
"""

import logging
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from spartan_lcl_sims import chunks as chunk_files
from spartan_lcl_sims.chunks import ChunkPlan, parse_chunk_spec
from spartan_lcl_sims.combine import (
    PLAN_FILE,
    changed_sections,
    combine,
    remove_combined,
)
from spartan_lcl_sims.config import build_cosmology
from spartan_lcl_sims.fit import (
    build_fit_catalog,
    build_selected_catalog,
    build_simulated_catalog,
    fit_lightcurves,
)
from spartan_lcl_sims.model import Population, build_source, compute_population
from spartan_lcl_sims.simulate import simulate
from spartan_lcl_sims.survey import Survey, load_survey
from spartan_lcl_sims.utils import (
    peak_memory_mb,
    provenance,
    read_yaml,
    utc_now,
    write_atomically,
    write_parquet,
    write_yaml,
)

logger = logging.getLogger(__name__)

@dataclass
class RunContext:
    """Everything a chunk needs, built once per process."""

    config: dict
    survey: Survey
    population: Population
    source: object  # The SncosmoWrapperModel.
    plan: ChunkPlan


def resolve_n_sim(n_sim, population):
    """The config's n_sim: an integer, or "full" for the expected number of SNe Ia."""
    if n_sim == "full":
        return int(round(population.n_total))
    return int(n_sim)


def prepare(config):
    """Load the survey and build the model and the chunk plan."""
    cosmology = build_cosmology(config["cosmology"])
    survey = load_survey(config["opsim"])
    population = compute_population(survey, cosmology, config["population"], config["simulation"])
    source = build_source(survey, cosmology, population, config["population"], config["simulation"])
    simulation = config["simulation"]
    plan = ChunkPlan(
        n_sim=resolve_n_sim(simulation["n_sim"], population),
        chunk_size=int(simulation["chunk_size"]),
        seed=int(simulation["seed"]),
    )
    return RunContext(config, survey, population, source, plan)


def plan_record(context):
    """What the run plan holds: the config and the numbers derived from it."""
    population, plan = context.population, context.plan
    return {
        "config": context.config,
        "derived": {
            "n_visits": len(context.survey.obs_table),
            "n_footprint_visits": len(context.survey.footprint_table),
            "t_start": float(context.survey.t_start),
            "t_end": float(context.survey.t_end),
            "area_deg2": float(population.area_deg2),
            "t0_low": float(population.t0_low),
            "t0_high": float(population.t0_high),
            "n_total_expected": float(population.n_total),
            "n_sim": plan.n_sim,
            "scale_factor": float(population.n_total / plan.n_sim),
            "chunk_size": plan.chunk_size,
            "n_chunks": plan.n_chunks,
        },
        "created_utc": utc_now(),
    }


def write_or_check_plan(output_dir, context, overwrite_all=False):
    """Write the plan of a new run, or check that a rerun matches the existing plan.

    If the existing plan differs and overwrite_all is true, the old run's chunks and combined
    outputs are deleted and the new plan replaces it. Otherwise a differing plan is refused,
    so that chunks of different configs are never mixed.
    """
    path = Path(output_dir) / PLAN_FILE
    if path.exists():
        existing = read_yaml(path)
        changed = changed_sections(existing["config"], context.config)
        if existing["derived"]["n_sim"] != context.plan.n_sim:
            changed.append("n_sim")
        if not changed:
            return
        if not overwrite_all:
            raise ValueError(
                f"{output_dir} holds a run with a different config ({', '.join(changed)} "
                "differ). Use a new output directory, or start over in this one with "
                "--overwrite (running every chunk)."
            )
        logger.warning(
            "Overwriting the run in %s, whose config differs (%s): deleting its chunks.",
            output_dir,
            ", ".join(changed),
        )
        chunk_files.remove_all_chunks(output_dir)
        remove_combined(output_dir)
    write_yaml(path, plan_record(context))


def available_cores():
    """The number of physical CPU cores this process may run on.

    Slurm and Linux count each hardware thread as a CPU, and Perlmutter's CPU nodes have two
    per core. Running more than one fitting process per core gains little, so count cores.
    """
    if not hasattr(os, "sched_getaffinity"):  # macOS: no hyperthreading on Apple silicon.
        return os.cpu_count() or 1
    cpus = os.sched_getaffinity(0)
    cores = set()
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (topology / "physical_package_id").read_text().strip()
            core = (topology / "core_id").read_text().strip()
        except OSError:
            return len(cpus)
        cores.add((package, core))
    return len(cores)


def resolve_n_workers(n_workers):
    """Turn the config's n_workers (an integer or "auto") into a number of processes."""
    if n_workers == "auto":
        return available_cores()
    n_workers = int(n_workers)
    if n_workers < 1:
        raise ValueError(f"n_workers must be at least 1 or 'auto'; got {n_workers}.")
    return n_workers


def simulate_chunk(context, chunk, progress_bar=False):
    """Simulate one chunk's objects.

    The random numbers come from the chunk's own stream, so the result depends only on the
    run's config and the chunk number: simulating a chunk again (see regenerate.py) gives the
    same light curves, with the same package versions and OpSim.

    Returns
    -------
    lightcurves : nested_pandas.NestedFrame
        One row per object of the chunk, from simulate.simulate().
    """
    id_start, id_stop = context.plan.id_range(chunk)
    return simulate(
        context.source,
        id_stop - id_start,
        context.survey,
        context.config["simulation"],
        rng=context.plan.rng(chunk),
        id_start=id_start,
        progress_bar=progress_bar,
    )


def run_chunk(context, chunk, output_dir, progress_bar=False):
    """Simulate and fit one chunk, and write its files. The summary file is written last.

    Returns
    -------
    summary : dict
        The chunk's summary, as written to its summary file.
    """
    config, plan = context.config, context.plan
    population_config, simulation_config = config["population"], config["simulation"]
    id_start, id_stop = plan.id_range(chunk)
    seconds = {}

    start = time.perf_counter()
    lightcurves = simulate_chunk(context, chunk, progress_bar=progress_bar)
    seconds["simulate"] = time.perf_counter() - start

    start = time.perf_counter()
    write_parquet(
        chunk_files.simulated_path(output_dir, chunk), build_simulated_catalog(lightcurves)
    )
    if config["output"]["save_lightcurves"]:
        write_atomically(chunk_files.lightcurves_path(output_dir, chunk), lightcurves.to_parquet)
    seconds["write light curves"] = time.perf_counter() - start

    start = time.perf_counter()
    fit_rows = fit_lightcurves(
        lightcurves,
        context.survey.passband_group,
        simulation_config["salt_model"],
        population_config["alpha"],
        population_config["beta"],
    )
    fit_results = build_fit_catalog(
        fit_rows,
        lightcurves,
        population_config["alpha"],
        population_config["beta"],
        population_config["M0"],
    )
    seconds["fit"] = time.perf_counter() - start

    write_parquet(chunk_files.fits_path(output_dir, chunk), fit_results)
    n_fit = len(fit_results)
    summary = {
        "chunk": chunk,
        "id_start": id_start,
        "id_stop": id_stop,
        "n_sim": id_stop - id_start,
        "n_observed": int((lightcurves["nobs"] > 0).sum()),
        "n_fit": n_fit,
        "n_selected": len(build_selected_catalog(fit_results)),
        "seconds": {name: round(value, 2) for name, value in seconds.items()},
        "fit_seconds_per_fit": round(seconds["fit"] / n_fit, 4) if n_fit else None,
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "pid": os.getpid(),
        "finished_utc": utc_now(),
    }
    write_yaml(chunk_files.summary_path(output_dir, chunk), summary)
    return summary


# The state of a worker process, set before the pool starts (fork) or by _init_worker (spawn).
_WORKER_CONTEXT = None
_WORKER_OUTPUT_DIR = None


def _init_worker(config, output_dir):
    """Set up a freshly started (spawned) worker: build its own copy of the run context."""
    global _WORKER_CONTEXT, _WORKER_OUTPUT_DIR
    configure_logging()
    logging.getLogger("lightcurvelynx").setLevel(logging.WARNING)
    _WORKER_CONTEXT = prepare(config)
    _WORKER_OUTPUT_DIR = output_dir


def _run_chunk_in_worker(chunk):
    return run_chunk(_WORKER_CONTEXT, chunk, _WORKER_OUTPUT_DIR)


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s",
    )


def default_start_method():
    """fork on Linux, so the workers share the driver's survey and model; spawn elsewhere
    (fork is unsafe on macOS)."""
    return "fork" if sys.platform.startswith("linux") else "spawn"


def _run_chunks_in_pool(context, todo, output_dir, n_workers, start_method):
    """Run chunks in a pool of worker processes. Returns {chunk: error message} of failures."""
    global _WORKER_CONTEXT, _WORKER_OUTPUT_DIR
    if start_method == "fork":
        # The workers start as copies of this process, with the survey and model in memory.
        _WORKER_CONTEXT, _WORKER_OUTPUT_DIR = context, output_dir
        pool_args = {"mp_context": multiprocessing.get_context("fork")}
    else:
        # The workers start fresh, so each builds the context once.
        pool_args = {
            "mp_context": multiprocessing.get_context("spawn"),
            "initializer": _init_worker,
            "initargs": (context.config, output_dir),
        }

    failures = {}
    with ProcessPoolExecutor(max_workers=n_workers, **pool_args) as executor:
        futures = {executor.submit(_run_chunk_in_worker, chunk): chunk for chunk in todo}
        for n_done, future in enumerate(as_completed(futures), start=1):
            chunk = futures[future]
            try:
                summary = future.result()
            except Exception as error:  # Record the failure and keep running the others.
                failures[chunk] = "".join(traceback.format_exception(error))
                logger.error("Chunk %d failed:\n%s", chunk, failures[chunk])
                continue
            log_chunk(summary, n_done, len(todo))
    return failures


def log_chunk(summary, n_done, n_todo):
    logger.info(
        "Chunk %d done (%d/%d): %d objects, %d fit, %d selected; simulate %.0f s, fit %.0f s.",
        summary["chunk"],
        n_done,
        n_todo,
        summary["n_sim"],
        summary["n_fit"],
        summary["n_selected"],
        summary["seconds"]["simulate"],
        summary["seconds"]["fit"],
    )


def simulate_chunks(config, chunks=None, n_workers=None, overwrite=False, start_method=None):
    """Simulate and fit a run's chunks, writing each chunk's files. Does not combine them.

    Chunks that are already complete in the output directory are skipped, so rerunning the
    same command after a failure only runs the missing chunks.

    Parameters
    ----------
    config : dict
        The run configuration, from config.load_config().
    chunks : str, optional
        The chunks to run, e.g. "0-99" or "3,7,12". All chunks by default.
    n_workers : int or "auto", optional
        The number of worker processes. The config's run.n_workers by default.
    overwrite : bool
        Rerun the selected chunks even if they are complete. If the output directory holds a
        run with a different config, overwrite deletes it and starts the new run there, but
        only when every chunk is selected (so chunks of the two configs are never mixed).
    start_method : {"auto", "fork", "spawn"}, optional
        How to start the worker processes (overrides run.start_method). "auto" uses
        default_start_method().

    Returns
    -------
    result : dict
        "failures": {chunk: error message} of the chunks that failed; "complete": whether
        every chunk of the run is now complete; "driver": information about this command,
        for the run summary.
    """
    started = time.perf_counter()
    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    n_workers = resolve_n_workers(n_workers if n_workers is not None else config["run"]["n_workers"])
    start_method = start_method or config["run"].get("start_method", "auto")
    if start_method == "auto":
        start_method = default_start_method()
    if start_method not in ("fork", "spawn"):
        raise ValueError(f"start_method must be auto, fork, or spawn; got {start_method!r}.")

    logger.info("Loading the survey and building the model.")
    context = prepare(config)
    plan = context.plan
    selected = parse_chunk_spec(chunks, plan.n_chunks)
    write_or_check_plan(
        output_dir, context, overwrite_all=overwrite and len(selected) == plan.n_chunks
    )
    logger.info(
        "%s: %d objects (expected number of SNe Ia %.0f) in %d chunks of up to %d.",
        output_dir,
        plan.n_sim,
        context.population.n_total,
        plan.n_chunks,
        plan.chunk_size,
    )

    if overwrite:
        todo = selected
    else:
        todo = [chunk for chunk in selected if not chunk_files.is_complete(output_dir, chunk)]
        if len(todo) < len(selected):
            logger.info(
                "Skipping %d chunks that are already complete (--overwrite reruns them).",
                len(selected) - len(todo),
            )
    if todo:
        # Rerunning any chunk makes the combined outputs out of date.
        remove_combined(output_dir)
        for chunk in todo:
            chunk_files.remove_chunk(output_dir, chunk)

    # Quiet LightCurveLynx's per-chunk log messages.
    logging.getLogger("lightcurvelynx").setLevel(logging.WARNING)
    n_workers = min(n_workers, len(todo)) if todo else 0
    failures = {}
    if n_workers == 1:
        for n_done, chunk in enumerate(todo, start=1):
            try:
                summary = run_chunk(context, chunk, output_dir)
            except Exception as error:  # Record the failure and keep running the others.
                failures[chunk] = "".join(traceback.format_exception(error))
                logger.error("Chunk %d failed:\n%s", chunk, failures[chunk])
                continue
            log_chunk(summary, n_done, len(todo))
    elif n_workers > 1:
        logger.info(
            "Running %d chunks with %d worker processes (started by %s).",
            len(todo),
            n_workers,
            start_method,
        )
        failures = _run_chunks_in_pool(context, todo, output_dir, n_workers, start_method)

    if failures:
        logger.error("%d chunks failed: %s", len(failures), sorted(failures))
    missing = [c for c in range(plan.n_chunks) if not chunk_files.is_complete(output_dir, c)]
    if missing:
        logger.info("%d of %d chunks are not complete yet.", len(missing), plan.n_chunks)
    return {
        "failures": failures,
        "complete": not missing,
        "driver": {
            "n_workers": n_workers,
            "chunks_run": len(todo) - len(failures),
            "wall_seconds": round(time.perf_counter() - started, 1),
            "driver_peak_memory_mb": round(peak_memory_mb(), 1),
            "versions": provenance(),
        },
    }


def run(config, chunks=None, n_workers=None, overwrite=False, start_method=None):
    """Simulate and fit a run's chunks (simulate_chunks()), then combine them if every chunk
    is complete. Takes the same arguments as simulate_chunks().

    Returns
    -------
    failures : dict
        {chunk: error message} of the chunks that failed.
    """
    result = simulate_chunks(config, chunks, n_workers, overwrite, start_method)
    if result["complete"]:
        combine(config["output"]["dir"], driver=result["driver"])
    else:
        logger.info("Not combining until every chunk is complete.")
    return result["failures"]
