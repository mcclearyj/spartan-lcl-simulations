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


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="spartan-lcl-sims",
        description="LightCurveLynx simulations and SALT fits of a Rubin DR1-like SN Ia sample.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Simulate and fit a run's chunks, then combine them into its catalogs.",
        description=(
            "Simulate and fit a run's chunks, then combine them into its catalogs once every "
            "chunk is complete. Chunks already complete in the output directory are skipped, "
            "so rerunning the same command resumes an interrupted run."
        ),
    )
    run_parser.add_argument("--config", required=True, help="The YAML run configuration.")
    run_parser.add_argument(
        "--output-dir", help="Write the outputs here instead of the config's output.dir."
    )
    run_parser.add_argument(
        "--chunks",
        help='The chunks to run, e.g. "0-99" or "3,7,12" (default: all).',
    )
    run_parser.add_argument(
        "--workers",
        type=int_or("auto"),
        help="The number of worker processes (an integer or 'auto'; overrides run.n_workers).",
    )
    run_parser.add_argument(
        "--n-sim",
        type=int_or("full"),
        help="The number of objects (an integer or 'full'; overrides simulation.n_sim).",
    )
    run_parser.add_argument(
        "--chunk-size", type=int, help="Objects per chunk (overrides simulation.chunk_size)."
    )
    run_parser.add_argument(
        "--save-lightcurves",
        action="store_true",
        help="Also save the simulated light curves (overrides output.save_lightcurves).",
    )
    run_parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Do not combine the chunks, even if they are all complete.",
    )

    combine_parser = subparsers.add_parser(
        "combine", help="Combine a run's completed chunks into its catalogs."
    )
    combine_parser.add_argument("--run-dir", required=True, help="The run's output directory.")

    args = parser.parse_args(argv)

    # Imported here so that --help does not wait for LightCurveLynx to import.
    from spartan_lcl_sims.run import configure_logging

    configure_logging()

    if args.command == "run":
        from spartan_lcl_sims.run import run

        config = load_config(args.config)
        if args.output_dir is not None:
            config["output"]["dir"] = str(resolve_path(args.output_dir))
        if args.n_sim is not None:
            config["simulation"]["n_sim"] = args.n_sim
        if args.chunk_size is not None:
            config["simulation"]["chunk_size"] = args.chunk_size
        if args.save_lightcurves:
            config["output"]["save_lightcurves"] = True
        failures = run(
            config, chunks=args.chunks, n_workers=args.workers, do_combine=not args.no_combine
        )
        # Exit with an error if any chunk failed, so that a job depending on this one
        # (e.g. with sbatch --dependency=afterok) does not start.
        sys.exit(1 if failures else 0)

    if args.command == "combine":
        from spartan_lcl_sims.combine import combine

        combine(resolve_path(args.run_dir))


if __name__ == "__main__":
    main()
