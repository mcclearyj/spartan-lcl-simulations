# spartan-lcl-simulations

Code to generate [LightCurveLynx](https://github.com/lincc-frameworks/lightcurvelynx) simulations for the Spartan SN Ia cosmology project. 
All notebooks here are based on the (excellent) publicly available LightCurveLynx notebooks. Note that this is not production code and that all notebooks are provided as-is for the time being.

## Repository layout

```bash
spartan-lcl-simulations/  
|── pyproject.toml            # makes the code an installable package (pip install -e .)
├── env.yaml,requirements.txt # Define dependencies for conda/pip, respectively 
├── configs/                  # Run configurations (dr1_w0wa.yaml, dr1_lcdm.yaml)
├── src/spartan_lcl_sims/     # The spartan_lcl_sims package: DR1-like simulation & SALT fitting pipeline
│   ├── config.py             # Loads a run config and builds the astropy cosmology
│   ├── survey.py             # OpSim query → SurveyInfo, footprint area, t0 window
│   ├── model.py              # the rate-normalized SN Ia population and SncosmoWrapperModel
│   ├── simulate.py           # simulate one chunk → lightcurves parquet
│   ├── salt_fitting.py       # SALT light-curve fitting & quality cuts definitions
│   ├── fit.py                # fit one chunk's light curves; the fit and blind selected catalogs
│   ├── chunks.py             # split a run into chunks: object ids, random streams, file names
│   ├── run.py                # the driver: load the survey once, run chunks in a worker pool
│   ├── combine.py            # merge chunks into the run's catalogs and run_info.yaml
│   ├── utils.py              # atomic file writes, memory use, package versions
│   └── cli.py                # Command-line interface for pipeline. 
├── hpc/                      # HPC run scripts [empty for now!]
│   └── job_run.sh            # Slurm job: one node runs every chunk of a run
├── sims/                     # Simulation outputs: Parquet light curves and SALT fit results
├── tests/                    # End-to-end test with a tiny N (`pytest tests`)
├── jem-notebooks/            # Notebooks for testing out production code before adding to package
│   ├── jem-rubin_dr1_snia_with_covmat.ipynb # Rubin DR1 SN Ia simulation and SALT fitting; the main one of interest.
│   └── jem-rubin_dp2.ipynb   # Scratch simulation using the DP2 visit/detector table.
```

## Setup

Requires Python >= 3.11. Create the conda environment, which also installs this package in editable mode:

```bash
conda env create -f env.yaml
conda activate spartan-lcl
```

Or, with pip, in an environment of your choice:

```bash
pip install -e .            # the package and its dependencies, including lightcurvelynx
pip install -r requirements.txt   # the extra packages the notebooks use
```

LightCurveLynx is installed from conda-forge or PyPI. To develop against a local clone of LightCurveLynx instead, install the clone afterwards with `pip install -e /path/to/lightcurvelynx`.

### Survey data

The DR1 configs expect the Rubin OpSim baseline at `opsim_files/baseline_v5.3.7_10yrs.db` (set `opsim.file` in the config to use another location). Due to its size, it isn't tracked in this repo. Rubin OpSim baselines are available here: [https://s3df.slac.stanford.edu/data/rubin/sim-data/](https://s3df.slac.stanford.edu/data/rubin/sim-data/)

The DP2 notebook (`jem-rubin_dp2.ipynb`) uses the DP2 visit/detector table, `visit_detector.parquet`; set `LCL_BASE_DIR` at its top to the directory that contains the ObsTable.

## Running a simulation

```bash
spartan-lcl-sims run --config configs/dr1_w0wa.yaml
```

A run simulates `simulation.n_sim` objects (an integer, or `full` for the expected number of SNe Ia), split into chunks of `simulation.chunk_size` objects:

- **Driver**: the `run` command's own process. It loads the survey and builds the model once, then starts `run.n_workers` worker processes (`auto`: one per physical CPU core).
- **Workers**: each takes chunks one at a time, simulates and fits the chunk's objects, and writes the chunk's files. On Linux the workers start as copies of the driver, with the survey and model already in memory.
- **Chunks**: chunk *i* holds the objects with ids `[i * chunk_size, (i + 1) * chunk_size)`, and its random numbers come from `(seed, i)`, so its results do not depend on the number of chunks or on which worker ran it.

When every chunk is complete, the driver combines them. The output directory (`output.dir`) then holds:

- `plan.yaml` — The config and the numbers derived from it (footprint area, expected number of SNe Ia, scale factor, chunks). Written before any chunk runs.
- `chunks/` — Each chunk's `fits_NNNNN.parquet`, `lightcurves_NNNNN.parquet` (only if `output.save_lightcurves` is true), and `chunk_NNNNN.yaml` summary, which is written last and marks the chunk as complete.
- `fits.parquet` — Every fitted object, with its truth values, fit results and covariance, and quality cut flags. Objects are identified by `id`, which matches the light curve files.
- `selected_fits.parquet` — The objects passing the Mitra et al. (2026) cuts, without truth or truth-derived columns (for blind analyses).
- `run_info.yaml` — The plan, the totals, the core-seconds of each stage and the time per fit, peak memory, and package versions.
- `sim_config.npz` — The settings in the format the notebook used to write.

**Resuming:** rerunning the same command skips the chunks that are already complete, so an interrupted run only redoes the missing chunks. A rerun whose config differs from the run's `plan.yaml` is refused; use a new output directory instead.

Options override the config for a single run, for example a quick test:

```bash
spartan-lcl-sims run --config configs/dr1_w0wa.yaml --n-sim 600 --chunk-size 200 --output-dir /tmp/test --workers 2 --save-lightcurves
```

`--chunks 0-99` runs only some of the chunks (e.g. to split a run between nodes, one driver per node). The chunks are combined by whichever run completes the last one, or explicitly with:

```bash
spartan-lcl-sims combine --run-dir /path/to/output_dir
```
