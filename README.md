# soil_diskin

**Continuum models of soil carbon dynamics**

This repository contains code and data for analyzing soil carbon turnover using continuum models (power law, gamma, lognormal distributions) and compartmental models (CLM5, JSBACH). The analysis integrates radiocarbon (¹⁴C) measurements with soil carbon turnover data to calibrate and compare different modeling approaches.

## Features

- **Continuum Models**: PowerLaw, Gamma, Lognormal, and Generalized PowerLaw distributions for soil carbon age
- **Compartmental Models**: CLM5, JSBACH, and Reduced Complexity models from He. et al 2018. 
- **Data Processing**: Automated pipeline for ¹⁴C atmospheric data and soil incubation datasets
- **Model Calibration**: Optimization routines for fitting models to observed data
- **Visualization**: Publication and presentation figures

## Prerequisites

Before starting, ensure you have:

- **Python 3.11 or higher**
- **Fortran compiler** (for JSBACH model compilation)
  - Linux: `gfortran` via `sudo apt install gfortran`
  - macOS: `gcc` via [Homebrew](https://brew.sh/) with `brew install gcc`
- **Google Earth Engine account** - [Sign up here](https://earthengine.google.com/signup/)
- **Julia 1.11+** (optional, only for the earlier Julia implementations in `notebooks/archive`) - [Download here](https://julialang.org/downloads/)
- **WolframScript** (optional, for Mathematica notebooks) - [Download here](https://www.wolfram.com/wolframscript/)
- **~5 GB disk space** for data and results

## Installation

### 1. Install UV (Python package manager)

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Verify installation
uv --version
```

### 2. Clone the repository

```bash
git clone https://github.com/flamholz/soil_diskin.git
cd soil_diskin
```

### 3. Set up Python environment

```bash
# Create environment and install dependencies
uv sync

# Install the soil_diskin package in development mode
uv pip install -e .

# Verify installation
uv run python -c "import soil_diskin; print('soil_diskin version:', soil_diskin.__version__)"
```

### 4. Set up Julia dependencies (optional)

The Snakemake pipeline is fully Python; Julia is only needed to run the earlier
implementations kept in `notebooks/archive`.

```bash
# Install Julia packages from Project.toml
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Verify installation
julia --project=. -e 'using DataFrames, Distributions; println("Julia setup complete")'
```

### 5. Configure Google Earth Engine

```bash
# Authenticate with Google Earth Engine
uv run python -c "import ee; ee.Authenticate()"

# Follow the prompts to authorize access
# Initialize (you only need to do this once)
uv run python -c "import ee; ee.Initialize()"
```

Only step 02a (`notebooks/02a_fetch_npp.py`) uses Earth Engine, with the project
set under `earth_engine.project` in `config.yaml`. It writes the site NPP table
`results/02_npp/site_npp.csv`, which the rest of the pipeline reads.

### 6. Install Fortran compiler

**Linux:**
```bash
sudo apt install gfortran
gfortran --version  # Verify installation
```

**macOS:**
```bash
# First install Homebrew if needed: https://brew.sh/
brew install gcc
gfortran --version  # Verify installation
```

## Quick Start

### Run tests to verify installation

```bash
# Run Python tests
uv run pytest tests/

# Run specific test file
uv run pytest tests/test_continuum_models.py -v
```

### Run the analysis pipeline

```bash
# Run entire workflow with 3 cores
uv run snakemake --cores 3

# Run specific output (e.g., Figure 3)
uv run snakemake figures/fig3.png --cores 3

# Force regeneration of specific results
uv run snakemake figures/fig3.png --cores 3 --force
```

Make sure you have an internet connection when you run the pipeline, as it will:
- Download relevant datasets
- Preprocess and merge data sources
- Calibrate all model types
- Generate predictions
- Create publication figures

Note: running the whole pipeline on a M2 MacBook Air takes about 2 days. 

## Depth-resolved power law (α = 1)

Fit the two timescales of `PowerLawDisKin` to turnover and Shi radiocarbon in
each sampled interval from Figure 4B. The fit uses the panel's atmospheric
history referenced to 2000, including its constant ancient tail. When multiple
timescale pairs reproduce both targets, the fit selects the largest
`t_max / t_min`. The model's resident-age CDF at the labeling duration predicts
the layer's new-carbon fraction. Observed new-carbon fractions enter only the
evaluation. SoilGrids q05 and q95 stocks each receive their own fit.

With the Figure 4B layer inputs prepared, run from the repository root:

```sh
uv run python -m notebooks.depth_resolved_powerlaw
uv run python -m notebooks.fig4b_powerlaw
```

The layer table at
`results/04_model_predictions/depth_resolved/power_law_model_predictions.csv`
retains the original depths, observations, fitted timescales (years), fit
diagnostics, and predictions. `figures/fig4b_powerlaw_alpha1.png` shows the
observed and predicted fractions, with each scored interval counted once.
The adjacent CSV files give the pooled metrics and a breakdown by interval
midpoint. The Snakemake target is `figures/fig4b_powerlaw_alpha1.png`.

To apply the vegetation-age sensitivity from Figure S6 to those same fits, run
`uv run python -m notebooks.fig4b_powerlaw_vegetation_age`. Incoming carbon
spends an independent, exponentially distributed time in vegetation with a mean
of nine years. At each labeling duration, the predicted new-carbon fraction is
the probability that vegetation age plus soil age falls within that duration.
This sensitivity holds the turnover and radiocarbon fits fixed and applies
the delay separately to each stock scenario.

`figures/fig4b_powerlaw_alpha1_vegetation_age.png` compares the two predictions
on the same sampled intervals. Its adjacent CSVs give overall and depth-specific
scores. The file `results/06_sensitivity_analysis/depth_resolved/power_law_vegetation_age.csv`
includes the original and vegetation-adjusted layer predictions.

## Layered log-normal model

Fit ten independent 10 cm soil layers with **no transport**, sharing only the
NPP input e-folding depth. Each layer fits mu and sigma from its stock and
radiocarbon, then predicts its new-carbon fraction. The
[pipeline guide](docs/notes/modeling/layered_lognormal_usage.md) walks through the
three source files and the equations.

Its code was removed in 32ebca6 and 0b37d11 (2026-09-28): `soil_diskin.layered_workflow`,
`soil_diskin.layered_evaluation`, `notebooks/tune_layered_input_depth.py` and
`notebooks/compare_jackson_inputs.py`, and step 02 has changed since. Revision 4996c4e
is the last that holds all of it, so the commands below are that revision's and run in a
worktree of it, with its own environment:

```sh
git worktree add ../soil_diskin_layered 4996c4e
cd ../soil_diskin_layered
uv sync
```

```sh
uv run python notebooks/01_preprocess_balesdent_data.py --depth-resolved
uv run python notebooks/02_get_turnover_14C.py --depth-resolved
uv run python -m soil_diskin.layered_workflow \
  --output-dir results/layered_no_transport
```

This runs all complete profiles and writes `layers.csv`, the f_new scatter plot,
and RMSE/KGE values. Add `--limit 2` for a small run. The supplied 30 cm input
depth is not a fitted estimate; observed new-carbon fractions do not enter
local mu/sigma fitting. They informed the choice to remove transport.

To tune h with separate train/validation/test locations:

```sh
uv run python notebooks/tune_layered_input_depth.py --output-dir results/my_h_search
```

This selects h by validation RMSE and then evaluates it against the fixed 30 cm
baseline on the test split. See the [experiment report](docs/notes/modeling/layered_h_tuning.md)
for the protocol, results, and calibration trade-off.

To include usable layers from profiles with missing depth observations at h = 10 cm:

```sh
uv run python notebooks/02_get_turnover_14C.py --depth-resolved --input-depth 10 \
  --output results/all_sites_14C_turnover_depth_h10.csv
uv run python -m soil_diskin.layered_workflow \
  --input-table results/all_sites_14C_turnover_depth_h10.csv --allow-partial \
  --max-nfev 1000 --output-dir results/my_partial_profiles
```

Each retained layer still needs stock, radiocarbon, and site NPP. Missing stocks
and NPP are not filled, and the allocation of NPP to depth stays unchanged.
Shi radiocarbon now uses the original analysis's nearest-neighbor spatial filling,
supporting 101 profiles and 914 layers. See the
[radiocarbon parity check](docs/notes/modeling/layered_radiocarbon_parity.md),
[NPP recovery results](docs/notes/modeling/layered_npp_recovery.md), and earlier
[partial-profile results](docs/notes/modeling/layered_partial_profiles.md).

To compare h = 10 cm with published Jackson et al. (1996) global and
vegetation-dependent root-depth allocations on the same available layers:

```sh
uv run python -m notebooks.compare_jackson_inputs --output-dir results/my_jackson_comparison
```

The [comparison report](docs/notes/modeling/layered_jackson_inputs.md) includes
the input assumptions, observed-versus-predicted scores, and calibration diagnostics.
Add `--surface-fraction 0.5` with a new output directory to also compare
50% direct top-layer input plus 50% Jackson input across the full column; see the
[surface-input results](docs/notes/modeling/layered_jackson_surface50.md).

To rerun with only half of site NPP entering soil, use `--soil-npp-fraction 0.5`.
This scales total soil input while retaining each depth allocation, including
the optional surface mixture:

```sh
uv run python -m notebooks.compare_jackson_inputs --soil-npp-fraction 0.5 \
  --surface-fraction 0.5 --output-dir results/my_jackson_npp50
```

See the [half-NPP results](docs/notes/modeling/layered_jackson_npp50.md).

## Randomized turnover–Fm experiment

Independently permute turnover and Fm without replacement, fit the existing
lognormal model, and plot μ versus σ for both bulk and depth-resolved data.
The original fits for the same observations are overlaid in orange on the blue
randomized fits; crosses mark approximate fits in either group. Each group has
an ordinary least-squares line with its equation and R², including all shown
points. Coefficients are saved in `mu_vs_sigma_linear_fits.csv`:

```sh
uv run python notebooks/experimental/lognormal_randomization_experiment.py --n-jobs 4
```

The default seed is 42. Results, donor row indices, exclusions and fit
diagnostics are saved in `results/experimental/lognormal_randomization/`, and the
two-panel `mu_vs_sigma.png` (also PDF/SVG) in
`figures/experimental/lognormal_randomization/`. Original fit columns use an
`original_` prefix in each fits CSV. Layers are pooled across sites
and depths; only positive, finite turnover–Fm observations enter either pool.
This is one randomization, not a significance test. To repeat with another
seed, supply `--seed` and a new `--output-dir`; existing runs are preserved.

This holds for every run-style experiment in `notebooks/experimental/`: a
run's figures go to `figures/experimental/<run>`, named after its output folder
`results/experimental/<run>`, and a run stops before writing anything if either
folder already holds files. `--figure-dir` names another figure folder; add
`--overwrite-figures` to write into one that already holds files. An output
folder outside the repository keeps its figures beside its tables.

## Synthetic lognormal parameter recovery

Repeat the historical 100 independent draws (μ in [−4, 6], σ in [1, 4], seed 42)
with the current direct fitter:

```sh
uv run python notebooks/experimental/lognormal_recovery_experiment_direct.py --n-jobs 4
```

Synthetic turnover and Fm contain no measurement noise. The fitter sees only
those observations and retains its normal higher-σ solution preference.
`results/experimental/lognormal_recovery_direct/` contains all true/fitted values,
errors and a run summary; `figures/experimental/lognormal_recovery_direct/`
contains `true_vs_fitted.png` (also PDF/SVG). The historical
LOWESS and multiple-root experiments remain in their original scripts.

## Power law with a smooth slow-rate cutoff

`GIGPowerLawDisKin(beta, epsilon, alpha)` in `soil_diskin/experimental/soft_cutoff.py`
uses the normalized input-rate density `p(k) ∝ k^(alpha-1) exp(-beta*k - epsilon/k)`.
Here `beta` is a time in years, `epsilon` is a rate in year⁻¹ (not a hard
minimum), and `alpha` is the exponent of `GeneralPowerLawDisKin`. It is the same
model as the pipeline's `SoftCutoffPowerLawDisKin(t_min, t_max, alpha)` in
`soil_diskin/continuum_models.py`, at `t_min = beta` and `t_max = 1/epsilon`. Survival,
hazard, turnover, mean age, and steady-state new-carbon fraction use analytic
scaled-Bessel expressions. Resident-carbon rates have density `p(k)/(k*T)`.

Fit both existing exponents, `exp(-EulerGamma)` and half that value, to every
bulk turnover/radiocarbon record and compare with Balesdent new-carbon data. The
saved runs used the October 2026 step 01 output, 99 records; main's step 01 keeps
101 (two land uses apart at two locations), so a rerun fits 101:

```sh
.venv/bin/python notebooks/experimental/soft_cutoff_powerlaw.py
```

Outputs in `results/experimental/soft_cutoff_powerlaw/` include fitted parameters
and diagnostics, predictions and RMSE/KGE scores; the PNG/PDF/SVG figures are in
`figures/experimental/soft_cutoff_powerlaw/`. The
Figure 4-style scatter plots compare saved shifted-cutoff predictions with the
new fits, including the available SoilGrids stock q05/q95 scenarios. Observed
new-carbon fractions do not enter calibration. The rate plots show input
`p(k)` against a logarithmic rate axis and density per decade `ln(10)*k*p(k)`;
`--site-row` selects an example (default 0), and another figure shows all records.
Use `--output PATH` for a new run; existing runs (tables and figures) are preserved.

The fitter uses three starts in log parameters and checks every selected fit
against adaptive rate quadrature. The atmospheric history and its oldest-age
constant tail are the pipeline's (main holds the last record value, 1.5285,
beyond the record; fits saved before the merge used 1.359). Parameter bounds,
source hashes, convergence, residuals, and boundary flags are saved with each
run. Run `pytest tests/test_soft_cutoff_powerlaw.py` for independent Laplace,
normalization, moment, hazard, age-CDF, and synthetic recovery checks.

To compare 19 equally spaced fixed exponents from 0.05 to 0.95 (step 0.05):

```sh
.venv/bin/python notebooks/experimental/soft_cutoff_alpha_sweep.py
```

This fits every central-stock record (99 in the saved October runs, 101 from
main's step 01) for each alpha and saves
`fits_and_predictions.csv` and `metrics.csv` in
`results/experimental/soft_cutoff_alpha_sweep_interior/`, and
`metrics_vs_alpha.png` (also PDF and SVG) in
`figures/experimental/soft_cutoff_alpha_sweep_interior/`. Use
`--n-alphas`, `--alpha-min`, and `--alpha-max` to change the grid, or `--output`
for another run. Near zero, the fitter expands the
lower beta bound when necessary, recording the bound used and any remaining
boundary fits. RMSE and KGE use the same record weighting as Figure 4; choosing
alpha from these scores is model selection on the Balesdent observations.

## Generalized lognormal shape scan

`GeneralizedLognormalDisKin(mu, scale, beta)` in
`soil_diskin/experimental/generalized_lognormal.py` uses a symmetric generalized normal
distribution for natural log rates:

```text
p(k) = beta / [2 * scale * Gamma(1/beta) * k]
       * exp(-abs((ln(k) - mu) / scale)**beta),  k > 0.
```

Here beta controls shape: beta=2 is the ordinary lognormal with
sigma=scale/sqrt(2); lower beta gives heavier log-rate tails and higher beta
gives lighter tails. This steady-state implementation requires beta>1, which
ensures finite turnover for every scale. Without a cutoff, beta<1 gives infinite
turnover; the beta=1 endpoint has finite turnover only for scale<1.

Scan 20 fixed shapes from 1.2 to 5.0 in steps of 0.2:

```sh
.venv/bin/python notebooks/experimental/generalized_lognormal_scan.py
```

For each shape and bulk record, turnover determines mu at each candidate scale;
the fitter finds radiocarbon roots over scale=0.01–32 and prefers the largest
scale when it detects multiple roots, matching the existing lognormal policy.
The atmosphere is the pipeline's, with main's ancient tail (the last record
value, 1.5285). Lognormal fits saved before the merge used a tail of 1.359, so
the beta=2 case matches them only after a refit with the current tail. Observed new-carbon fractions enter only the subsequent RMSE/KGE
comparison, with the same record weighting and KGE definition as Figure 4.

Results in `results/experimental/generalized_lognormal_scan/` include all fits
and predictions, the score table and provenance; the `metrics_vs_beta` and
`best_shape_scatter` figures (PNG/PDF/SVG) are in
`figures/experimental/generalized_lognormal_scan/`. Use `--beta-min`, `--beta-max`,
`--n-betas`, or a fresh `--output` directory for another scan. Quadrature is
centered on the resident-rate distribution rather than truncating the input
tail; every final fit is checked with adaptive integration and exact atmospheric
rate responses. Diagnostics include calibration errors, numerical errors, root
counts and boundary flags. `pytest tests/test_generalized_lognormal.py` checks
normalization, lognormal equivalence and parameter recovery.

## Citation

If you use this code in your research, please cite:

```
[Citation details to be added]
```

## License

See `LICENSE` file for details.

The [layered review fixes and regression checks](docs/notes/modeling/layered_review_fixes.md)
document the shared-model refactor, explicit missing-evaluation outputs, and
numerical agreement with the saved fits.
