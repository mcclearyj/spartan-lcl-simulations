# spartan-lcl-simulations

Code to generate [LightCurveLynx](https://github.com/lincc-frameworks/lightcurvelynx) simulations for the Spartan SN Ia cosmology project. 
All notebooks here are based on the (excellent) publicly available LightCurveLynx notebooks. Note that this is not production code and that all notebooks are provided as-is for the time being.

## Repository layout

- `src/spartan_lcl_sims/` — The `spartan_lcl_sims` package: the DR1 simulation and SALT fitting pipeline, and its `spartan-lcl-sims` command.
  - `config.py` — Loads a run config and builds the astropy cosmology.
  - `survey.py`, `model.py`, `simulate.py` — The OpSim visits, the rate-normalized SN Ia population and model, and the simulation.
  - `salt_fitting.py`, `fit.py` — SALT light-curve fitting, the quality cuts, and the fit catalogs.
  - `run.py`, `cli.py` — The whole pipeline, and the command line interface.
- `configs/` — Run configurations (`dr1_w0wa.yaml`, `dr1_lcdm.yaml`).
- `tests/` — Tests (`pytest tests`).
- `jem-notebooks/` — Notebooks for testing out production code before it is promoted to the package.
  - `jem-rubin_dr1_snia_with_covmat.ipynb` — Rubin DR1 SN Ia simulation and SALT fitting -- the main one of interest.
  - `jem-rubin_dp2.ipynb` — Scratch simulation using the DP2 visit/detector table.
- `sims/` — Fiducial and trial simulation outputs (Parquet light curves and SALT fit results).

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

The DR1 configs expect the Rubin OpSim baseline at `opsim_files/baseline_v5.3.7_10yrs.db` (set `opsim.file` in the config to use another location). It isn't tracked in this repo. Rubin OpSim baselines are available here: [https://s3df.slac.stanford.edu/data/rubin/sim-data/](https://s3df.slac.stanford.edu/data/rubin/sim-data/)

The DP2 notebook (`jem-rubin_dp2.ipynb`) uses the DP2 visit/detector table, `obstable/visit_detector.parquet`; set `LCL_BASE_DIR` at its top to the directory that contains `obstable/`.

## Running a simulation

```bash
spartan-lcl-sims run --config configs/dr1_w0wa.yaml
```

This simulates `simulation.n_sim` objects, fits them, and writes to `output.dir`:

- `fits.parquet` — Every fitted object, with its truth values, fit results and covariance, and quality cut flags.
- `selected_fits.parquet` — The objects passing the Mitra et al. (2026) cuts, without truth or truth-derived columns (for blind analyses).
- `lightcurves.parquet` — The simulated light curves (the truth catalog), only if `output.save_lightcurves` is true.
- `run_info.yaml` — The config used, derived numbers (footprint area, expected number of SNe Ia, scale factor), timings, peak memory, and package versions.
- `sim_config.npz` — The settings in the format the notebook used to write.

Options override the config for a single run, for example a quick test:

```bash
spartan-lcl-sims run --config configs/dr1_w0wa.yaml --n-sim 500 --output-dir /tmp/test --workers auto --save-lightcurves
```
