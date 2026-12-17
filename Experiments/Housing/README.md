# California Housing

```text
Housing/
├── code/       Generative models, regressions and their settings.
├── data/       Download and preprocessing scripts and saved sample splits.
├── outputs/    The paper figure and three CSV files with the results.
├── README.md   This guide.
└── run.py      Runs the experiment or any individual step.
```

We estimate the association between median income and median house value, adjusting for latitude, longitude and median house age.

## Run the experiment

### Requirements

You’ll need Python 3.12 and, for the full experiment, an NVIDIA GPU with a CUDA 12.8-compatible driver. The original study used Python 3.12.3 for CPU work and 3.12.15 for GPU work.

Open PowerShell in `Experiments/Housing/`. Run the following commands in order in the same window.

### 1. Set up Python for data preparation, regression and plotting

```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\Activate.ps1
python -m pip install `
    numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0 `
    numba==0.65.0 threadpoolctl==3.5.0 POT==0.9.7.post1 torch==2.4.1 `
    scikit-learn==1.6.1 pandas==2.2.3 llvmlite==0.47.0 fonttools==4.55.3 `
    pillow==11.1.0 contourpy==1.3.1 kiwisolver==1.4.8 psutil==5.9.0
```

<details>
<summary>Optional shortcut for redrawing the figure without a GPU</summary>

Run the following command to rebuild the PDF and `figure_data.csv` from the included [coefficient estimates](outputs/coefficients.csv). You can skip the remaining steps.

```powershell
python run.py figure
```

</details>

### 2. Set up the GPU for model fitting

Create a second Python environment for the GPU packages. [`run.py`](run.py) will switch to it automatically when needed.

```powershell
py -3.12 -m venv .venv-gpu
$env:DOWNSTREAM_GPU_PYTHON = "$PWD\.venv-gpu\Scripts\python.exe"
& $env:DOWNSTREAM_GPU_PYTHON -m pip install `
    --extra-index-url https://download.pytorch.org/whl/cu128 `
    torch==2.11.0+cu128 numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 `
    pandas==3.1.0 joblib==1.6.0 threadpoolctl==3.7.0
```

### 3. Run all 90 replications

This command replaces the four files in [`outputs/`](#outputs). It downloads and prepares the data as needed, fits both generators, runs all five regression methods and checks the diagnostics against the paper. It uses the saved settings, so you can skip parameter selection.

```powershell
python run.py all
```

### 4. View the results

When the run finishes, open [`outputs/housing_remedy_mse.pdf`](outputs/housing_remedy_mse.pdf) to see the figure or [`outputs/coefficients.csv`](outputs/coefficients.csv) to inspect individual replications.

### Optional commands

<details>
<summary>Run the experiment again in a new PowerShell window</summary>

Open PowerShell in `Experiments/Housing/` and reuse the environments you created in steps 1 and 2.

```powershell
.\.venv-cpu\Scripts\Activate.ps1
$env:DOWNSTREAM_GPU_PYTHON = "$PWD\.venv-gpu\Scripts\python.exe"
python run.py all
```

</details>

<details>
<summary>Optional commands for individual steps</summary>

| Task | Command |
| --- | --- |
| Download and prepare the data | `python run.py data` |
| Run one replication | `python run.py case --n 500 --rep 0` |
| Run only calibration for that replication | `python run.py case --n 500 --rep 0 --method calibrated` |
| Fit only the joint generator | `python run.py case --n 500 --rep 0 --only joint` |
| Repeat a parameter search | `python run.py tune boosting --n 500` |
| See all options | `python run.py --help` |

Choose `--n` from `500`, `2000` or `8000` and `--rep` from `0` through `29`. The [regressions table](#regressions) lists the five `--method` names.

Individual cases save their results in the corresponding `logs/` folders. If you ran all 90 cases separately, use `python run.py figure --from-runs` to collect the CSVs and draw the figure, then `python run.py tables` to check the diagnostic table.

</details>

## Data

```text
data/
├── download/
│   ├── download.py
│   └── logs/
├── preprocess/
│   ├── preprocess.py
│   └── logs/
└── splits/
    ├── diagnostic_indices.zip
    ├── housing_regression_pilot_rows.npy
    ├── housing_spline_reserves.json
    ├── splits.json.gz
    └── z_transform.json
```

- [`download.py`](data/download/download.py) fetches the 20,640 California Housing records through scikit-learn and caches them in `download/logs/`. The repository excludes the raw data.
- [`preprocess.py`](data/preprocess/preprocess.py) scales the three adjustment variables and rebuilds the development and reporting samples in `preprocess/logs/`. It reuses the cached data when available.

The files in [`splits/`](data/splits/) let each run use the same rows and scaling as the paper.

| File | Purpose |
| --- | --- |
| `diagnostic_indices.zip` | Row indices and partition seeds for the Wasserstein distance and copying checks. |
| `housing_regression_pilot_rows.npy` | Rows used to compare regression models in the pilot study. |
| `housing_spline_reserves.json` | Rows set aside for tuning the spline and GroupSort regressions. |
| `splits.json.gz` | Row indices for the development samples and all 90 reporting replications. |
| `z_transform.json` | Minimum and maximum values used to scale latitude, longitude and median house age. |

## Code

```text
code/
├── generative_models/
│   ├── parameter_selection/   joint/, conditional_means/, conditional_diffusion/
│   └── run/                   joint/, conditional/, diagnostics/
├── regressions/
│   ├── parameter_selection/   baseline/, splines/, groupsort/
│   └── run/                   baseline/, calibration/, splines/, groupsort/, summary/
└── settings.json
```

Each script saves intermediate files in its own `logs/` folder. These files stay on your computer.

- [`settings.json`](code/settings.json) stores fitting parameters, random seeds, search grids and expected diagnostic values.
- `parameter_selection/` contains the optional searches. Use `python run.py tune <search>` with a search name from the tables below. Searches leave the saved settings unchanged.
- `run/` contains the scripts that fit the models and produce the estimates, diagnostics and figure.

### Generative models

| Model | Parameter selection | Run |
| --- | --- | --- |
| Joint | [`joint_search`](code/generative_models/parameter_selection/joint/select_joint.py) compares network widths and training lengths. | [`joint.py`](code/generative_models/run/joint/joint.py) fits the joint diffusion model and draws the synthetic sample, an independent calibration pilot and a diagnostic sample. |
| Conditional (Remedy 1) | [`boosting`](code/generative_models/parameter_selection/conditional_means/select_means.py) tunes the conditional means. [`diffusion`](code/generative_models/parameter_selection/conditional_diffusion/select_diffusion.py) tunes the covariate and residual models. | [`conditional.py`](code/generative_models/run/conditional/conditional.py) combines the fitted means with diffusion draws to generate the conditional sample. |

The joint pilot selected 20,000 updates. The reported fits used 5,000.

[`diagnostics.py`](code/generative_models/run/diagnostics/diagnostics.py) evaluates both generators using training and test losses, Wasserstein distances and copying checks. It includes the copying test from [Meehan et al.](https://github.com/casey-meehan/data-copying) and its license.

### Regressions

The baseline, calibration and both constrained regressions use the same joint synthetic sample. Remedy 1 uses the conditional sample. Each `--method` name is also a column in [`coefficients.csv`](outputs/coefficients.csv).

| Method | Parameter selection | Run |
| --- | --- | --- |
| `ordinary` (no remedy) | [`baseline_search`](code/regressions/parameter_selection/baseline/select_baseline.py) compares boosted trees and neural networks. | [`baseline.py`](code/regressions/run/baseline/baseline.py) applies the cross-fitted estimator to the real and joint synthetic samples. |
| `conditional` (Remedy 1) | Uses the baseline regression settings. | [`baseline.py`](code/regressions/run/baseline/baseline.py) applies the same estimator to the conditional sample. |
| `calibrated` (Remedy 2) | Uses the baseline regression settings. | [`calibration.py`](code/regressions/run/calibration/calibration.py) adjusts the joint sample using an independent pilot of the same size and the real-data estimate. |
| `constrained_spline` (Remedy 3) | [`spline_search`](code/regressions/parameter_selection/splines/select_splines.py) selects spline resolution and slope bounds. | [`splines.py`](code/regressions/run/splines/splines.py) fits the constrained spline regression. |
| `constrained_nn` (Remedy 3) | [`groupsort_search`](code/regressions/parameter_selection/groupsort/select_groupsort.py) selects the architecture, regularization and stopping point. | [`groupsort.py`](code/regressions/run/groupsort/groupsort.py) fits the constrained GroupSort neural network. |

[`summary.py`](code/regressions/run/summary/summary.py) collects the replication estimates and diagnostics, draws the figure and checks the appendix table.

## Outputs

```text
outputs/
├── appendix_diagnostics.csv
├── coefficients.csv
├── figure_data.csv
└── housing_remedy_mse.pdf
```

| File | Contents |
| --- | --- |
| [`appendix_diagnostics.csv`](outputs/appendix_diagnostics.csv) | Six rows, one per generator and training size, with losses, Wasserstein distances and copying diagnostics. |
| [`coefficients.csv`](outputs/coefficients.csv) | One row per replication with the training size (`n`), replication number, synthetic size (`m`), real-data estimate (`beta_real`), five synthetic estimates and the joint generator’s held-out Wasserstein distance (`joint_heldout_w1`). |
| [`figure_data.csv`](outputs/figure_data.csv) | Means, standard errors and 95% confidence intervals for the 18 plotted points. |
| [`housing_remedy_mse.pdf`](outputs/housing_remedy_mse.pdf) | The paper figure. The left panel compares coefficient error across methods. The right panel shows the joint generator’s held-out Wasserstein distance. |

Each training size (500, 2,000 and 8,000) has 30 replications. Each synthetic sample is 20 times the training size.

The true coefficient is unknown, so we use the real training estimate (`beta_real`) as the reference. For each method, we square the difference between the synthetic and real estimates within each replication, then average the squared differences across the 30 replications at each training size.
