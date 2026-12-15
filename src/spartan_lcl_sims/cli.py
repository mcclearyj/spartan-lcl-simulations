"""The spartan-lcl-sims command line interface."""

import os

# The runs are parallelized over processes, one chunk per process at a time, so limit each
# process to one numerical-library thread. Otherwise every process would start a thread per
# CPU and they would compete for the cores. This must happen before numpy is imported.
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402

from spartan_lcl_sims.config import load_config, resolve_path  # noqa: E402


def int_or(word):
    """An argparse type accepting an integer or the given word (e.g. "auto")."""

    def parse(value):
        if value == word:
            return value
        try:
            return int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer or {word!r}, got {value!r}")

    return parse


def add_run_arguments(parser):
    """The arguments shared by the run and simulate commands."""
    parser.add_argument("--config", required=True, help="The YAML run configuration.")
    parser.add_argument(
        "--output-dir", help="Write the outputs here instead of the config's output.dir."
    )
    parser.add_argument(
        "--chunks",
        help='The chunks to run, e.g. "0-99" or "3,7,12" (default: all).',
    )
    parser.add_argument(
        "--workers",
        type=int_or("auto"),
        help="The number of worker processes (an integer or 'auto'; overrides run.n_workers).",
    )
    parser.add_argument(
        "--n-sim",
        type=int_or("full"),
        help="The number of objects (an integer or 'full'; overrides simulation.n_sim).",
    )
    parser.add_argument(
        "--chunk-size", type=int, help="Objects per chunk (overrides simulation.chunk_size)."
    )
    parser.add_argument(
        "--save-lightcurves",
        action="store_true",
        help="Also save the simulated light curves (overrides output.save_lightcurves).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Rerun the selected chunks even if they are complete. If the output directory "
            "holds a run with a different config, delete it and start this one (only when "
            "running every chunk)."
        ),
    )


def load_run_config(args):
    """Load the config and apply the command line overrides."""
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output"]["dir"] = str(resolve_path(args.output_dir))
    for name, section, key in [
        ("n_sim", "simulation", "n_sim"),
        ("chunk_size", "simulation", "chunk_size"),
    ]:
        if getattr(args, name, None) is not None:
            config[section][key] = getattr(args, name)
    if getattr(args, "save_lightcurves", False):
        config["output"]["save_lightcurves"] = True
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="spartan-lcl-sims",
        description="LightCurveLynx simulations and SALT fits of a Rubin DR1-like SN Ia sample.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Simulate and fit a run's chunks, then combine them (simulate + combine).",
        description=(
            "Simulate and fit a run's chunks, then combine them into the run's catalogs once "
            "every chunk is complete. Chunks already complete in the output directory are "
            "skipped, so rerunning the same command resumes an interrupted run."
        ),
    )
    add_run_arguments(run_parser)

    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Simulate and fit a run's chunks, without combining them.",
        description=(
            "Simulate and fit a run's chunks, writing each chunk's files, without combining "
            "them (see the combine command). Chunks already complete in the output directory "
            "are skipped, so rerunning the same command resumes an interrupted run."
        ),
    )
    add_run_arguments(simulate_parser)

    combine_parser = subparsers.add_parser(
        "combine",
        help="Combine a run's completed chunks into its catalogs and run summary.",
        description=(
            "Combine a run's completed chunks into its catalogs and run summary. Give the "
            "run's config (its output.dir is the run, unless --output-dir is given) or the "
            "run's output directory with --run-dir."
        ),
    )
    where = combine_parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--config", help="The run's YAML configuration.")
    where.add_argument("--run-dir", help="The run's output directory.")
    combine_parser.add_argument(
        "--output-dir", help="With --config: the run is here instead of the config's output.dir."
    )

    args = parser.parse_args(argv)

    # Imported here so that --help does not wait for LightCurveLynx to import.
    from spartan_lcl_sims.run import configure_logging

    configure_logging()

    if args.command in ("run", "simulate"):
        from spartan_lcl_sims.run import run, simulate_chunks

        config = load_run_config(args)
        options = dict(chunks=args.chunks, n_workers=args.workers, overwrite=args.overwrite)
        if args.command == "run":
            failures = run(config, **options)
        else:
            failures = simulate_chunks(config, **options)["failures"]
        # Exit with an error if any chunk failed, so that a job depending on this one
        # (e.g. with sbatch --dependency=afterok) does not start.
        sys.exit(1 if failures else 0)

    if args.command == "combine":
        from spartan_lcl_sims.combine import combine

        if args.run_dir is not None:
            if args.output_dir is not None:
                parser.error("--output-dir is only used with --config.")
            combine(resolve_path(args.run_dir))
        else:
            config = load_run_config(args)
            combine(config["output"]["dir"], config=config)


if __name__ == "__main__":
    main()
