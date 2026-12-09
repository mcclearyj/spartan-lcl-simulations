"""The spartan-lcl-sims command line interface."""

import argparse
import logging

from spartan_lcl_sims.config import load_config, resolve_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="spartan-lcl-sims",
        description="LightCurveLynx simulations and SALT fits of a Rubin DR1-like SN Ia sample.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Simulate and fit, and write the catalogs.")
    run_parser.add_argument("--config", required=True, help="The YAML run configuration.")
    run_parser.add_argument(
        "--output-dir", help="Write the outputs here instead of the config's output.dir."
    )
    run_parser.add_argument(
        "--workers", help="Override the config's fitting.n_workers (an integer or 'auto')."
    )
    run_parser.add_argument(
        "--n-sim", type=int, help="Override the config's simulation.n_sim (e.g. for a quick test)."
    )
    run_parser.add_argument(
        "--save-lightcurves",
        action="store_true",
        default=None,
        help="Also save the simulated light curves (overrides output.save_lightcurves).",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.command == "run":
        # Imported here so that --help does not wait for LightCurveLynx to import.
        from spartan_lcl_sims.run import run

        config = load_config(args.config)
        if args.output_dir is not None:
            config["output"]["dir"] = str(resolve_path(args.output_dir))
        if args.workers is not None:
            config["fitting"]["n_workers"] = args.workers
        if args.n_sim is not None:
            config["simulation"]["n_sim"] = args.n_sim
        if args.save_lightcurves:
            config["output"]["save_lightcurves"] = True
        run(config)


if __name__ == "__main__":
    main()
