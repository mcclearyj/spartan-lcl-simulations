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
│   ├── survey.py             # OpSim queries → observing visits, footprint visits, SurveyInfo
│   ├── model.py              # the rate-normalized SN Ia population and SncosmoWrapperModel
│   ├── simulate.py           # simulate one chunk → lightcurves parquet
│   ├── salt_fitting.py       # SALT light-curve fitting & quality cuts definitions
│   ├── fit.py                # fit one chunk's light curves; the fit and blind selected catalogs
│   ├── chunks.py             # split a run into chunks: object ids, random streams, file names
│   ├── run.py                # the driver: load the survey once, run chunks in a worker pool
│   ├── combine.py            # merge chunks into the run's catalogs and run_summary.yaml
│   ├── regenerate.py         # rebuild a finished run's light curves from its plan
│   ├── utils.py              # atomic file writes, memory use, package versions
│   └── cli.py                # Command-line interface for pipeline. 
├── hpc/                      # HPC run scripts
│   └── job_run.sh            # Slurm job: one node runs every chunk of a run, then combines them
├── sims/                     # Simulation outputs: Parquet light curves and SALT fit results
├── tests/                    # End-to-end test with a tiny N (`pytest tests`)
├── notebooks/
│   └── dr1_diagnostics.ipynb # Plots and checks of a finished run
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

`run` is `simulate` followed by `combine`, which can also be run separately:

```bash
spartan-lcl-sims simulate --config configs/dr1_w0wa.yaml   # simulate and fit the chunks
spartan-lcl-sims combine --config configs/dr1_w0wa.yaml    # merge them into the catalogs
```

A run simulates `simulation.n_sim` objects (an integer, or `full` for the expected number of SNe Ia), split into chunks of `simulation.chunk_size` objects:

- **Driver**: the `run` or `simulate` command's own process. It loads the survey and builds the model once, then starts `run.n_workers` worker processes (`auto`: one per physical CPU core).
- **Workers**: each takes chunks one at a time, simulates and fits the chunk's objects, and writes the chunk's files. On Linux the workers start as copies of the driver, with the survey and model already in memory.
- **Chunks**: chunk *i* holds the objects with ids `[i * chunk_size, (i + 1) * chunk_size)`, and its random numbers come from `(seed, i)`, so its results do not depend on the number of chunks or on which worker ran it.

When every chunk is complete, `run` combines them (`simulate` does not). The output directory (`output.dir`) then holds:

- `run_plan.yaml` — The config and the numbers derived from it (footprint area, expected number of SNe Ia, scale factor, chunks). Written before any chunk runs.
- `chunks/` — Each chunk's `simulated_lightcurves_NNNNN.parquet`, `fits_NNNNN.parquet`, `lightcurves_NNNNN.parquet` (only if `output.save_lightcurves` is true), and `chunk_NNNNN.yaml` summary, which is written last and marks the chunk as complete.
- `simulated_lightcurves.parquet` — Every simulated object, observed or not, without its light curve: `id`, position, redshift, true parameters, and number of observations (`nobs`). For redshift distributions and selection efficiencies.
- `lc_fits.parquet` — Every fitted object, with its truth values, fit results and covariance, and quality cut flags. Objects are identified by `id`, which matches the light curve files.
- `selected_lc_fits.parquet` — The objects passing the quality cuts (the Mitra et al. (2026) cuts plus a light curve coverage cut: a point before +5 rest-frame days from the fitted peak), without truth or truth-derived columns (for blind analyses).
- `run_summary.yaml` — The plan, the totals, the core-seconds of each stage and the time per fit, peak memory, and package versions.

**Resuming:** rerunning the same command skips the chunks that are already complete, so an interrupted run only redoes the missing chunks. Rerunning any chunk deletes the combined outputs, which are then out of date until the next `combine`.

**Overwriting:** `--overwrite` reruns the selected chunks even if they are complete. A run whose config differs from the output directory's `run_plan.yaml` is refused, so that chunks of different configs are never mixed; with `--overwrite` (and every chunk selected), the old run is deleted and the new one starts in its place.

Options override the config for a single run, for example a quick test:

```bash
spartan-lcl-sims run --config configs/dr1_w0wa.yaml --n-sim 600 --chunk-size 200 --output-dir /tmp/test --workers 2 --save-lightcurves
```

`--chunks 0-99` runs only some of the chunks (e.g. to split a run between nodes, one `simulate` per node, then one `combine`).

**Light curves:** saving them takes about 0.7 kB per object (roughly 2.3 GB for a full year-one run). A run that did not save them can regenerate any chunk's light curves exactly from its `run_plan.yaml`, since each chunk's random numbers depend only on the config and the chunk number:

```python
from spartan_lcl_sims.regenerate import load_run, regenerate_lightcurves

context = load_run("sims/dr1_w0wa")              # loads the survey: about a minute
lightcurves = regenerate_lightcurves(context, chunk=0)
```

This needs the same OpSim (pass `opsim_file=` if it has moved) and package versions as the run.

**Diagnostics:** `notebooks/dr1_diagnostics.ipynb` reads a finished run (set `RUN_DIR` at its top) and plots the redshift distribution at each selection stage, the effect of each quality cut, example light curves with their fits, and the fit residuals and pulls.

`combine` finds the run from its config (`output.dir`, or `--output-dir` if the run was written elsewhere), or from `--run-dir /path/to/output_dir`. It combines the run as recorded in its `run_plan.yaml`, and refuses if any chunk is not complete.

## Running on NERSC (Perlmutter)

`hpc/job_run.sh` runs `spartan-lcl-sims run` on the shared QOS: the driver loads the survey once and runs the chunks with one worker per Slurm CPU (two per physical core, which finished a full run about 12% sooner on Perlmutter than one per core), then combines them. Shared jobs are charged for the fraction of the node they are given, up to half a node; each chunk keeps at most one Slurm CPU busy. The script passes `--workers $SLURM_CPUS_PER_TASK` ahead of your options, so a `--workers` of your own (e.g. `--workers auto`, one per physical core) overrides it. Submit it from the repository root, since the config's relative paths (such as `opsim.file`) are relative to the directory the job runs in. Any options after the config are passed to `spartan-lcl-sims run`:

```bash
# A quick test (options given to sbatch override the script's #SBATCH lines).
# 50000 objects are 10 chunks, so 10 workers (-c 10, 5 physical cores).
sbatch -c 10 -t 00:15:00 hpc/job_run.sh configs/dr1_lcdm.yaml \
    --n-sim 50000 --output-dir $SCRATCH/spartan/lcdm_50k

# The full population, with the log next to the outputs.
sbatch --output=$SCRATCH/spartan/%x_%j.log hpc/job_run.sh configs/dr1_lcdm.yaml \
    --n-sim full --output-dir $SCRATCH/spartan/dr1_lcdm_full

# A whole node (256 workers) instead of half of one.
sbatch -q regular -c 256 hpc/job_run.sh ...
```

- **Defaults:** account `m1727`, QOS `shared`, `-c 128` (half a node: 64 physical cores running 128 workers), one hour, and a log `spartan-lcl_<jobid>.log` in the directory the job was submitted from.
- **Environment:** the job activates the conda environment `$SPARTAN_ENV` (a name or a path; default `spartan-lcl`), e.g. `SPARTAN_ENV=/global/common/software/m1727/$USER/envs/spartan-lcl sbatch hpc/job_run.sh ...`. Python imports many small files, so an environment under `/global/common/software` starts faster than one in `$HOME`.
- **Timing:** the log has a timestamp when the job starts, when the environment is active, and when the run finishes, around the run's own log lines.
- **Failures:** if the job fails or runs out of time, submit the same command again: the complete chunks are skipped.
- **Outputs:** `$SCRATCH` is fast but purged; copy finished runs to long-term storage (e.g. CFS).
