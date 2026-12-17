# NHANES

```text
NHANES/
├── code/          Code for running the parameter selection, model fitting, synthetic data generation, regression, and diagnostics.
│   ├── generative_models/
│   ├── regressions/
│   └── settings.json  Model settings, search grids, random seeds and device choices.
├── data/          Download and preprocessing scripts, plus saved sample splits.
├── outputs/       Paper figure, estimates for each replication and diagnostic tables.
├── README.md      Setup instructions and links to each method.
└── run.py         Helper script to run components of the study from this folder.
```

We estimate the associations of BMI and waist circumference with two outcomes, HDL cholesterol (group 1) and systolic blood pressure (group 2). Each outcome has 30 replications at each of three training sizes (500, 2,000 and 8,000), for 180 replications in total. The synthetic sample size is 20 times the training size.

## Results

| File | Contents |
| --- | --- |
| [Figure](outputs/nhanes_remedy_mse.pdf) | Coefficient error and held-out Wasserstein distance. |
| [Coefficients](outputs/coefficients.csv) | One row per replication. The `beta_real_bmi` and `beta_real_waist` columns give the real training estimates. The next five pairs give the synthetic estimates under no remedy, Remedy 1, Remedy 2 and the two versions of Remedy 3 (spline and neural network). The last column gives the joint generator’s held-out distance. |
| [Figure data](outputs/figure_data.csv) | Means, standard errors and 95% intervals for the 36 plotted points. |
| [Appendix diagnostics](outputs/appendix_diagnostics.csv) | Training and test losses, Wasserstein distances and copying diagnostics by generator, outcome and sample size. |

The coefficient error is the squared difference from the real training estimate, averaged over the two coefficients and then over replications. To redraw the figure from the included coefficients, install the [CPU dependencies](#cpu-environment) and run `python run.py figure`.

## Requirements

Run these commands in PowerShell from `Experiments/NHANES/`. The study can use separate Python environments for CPU and GPU work.

### CPU environment

Use Python 3.12.3 for data preparation, regression and plotting. With the CPU environment active, run

```powershell
python -m pip install `
    numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0 `
    numba==0.65.0 threadpoolctl==3.5.0 POT==0.9.7.post1 torch==2.4.1 `
    scikit-learn==1.6.1 pandas==2.2.3 llvmlite==0.47.0 fonttools==4.55.3 `
    pillow==11.1.0 contourpy==1.3.1 kiwisolver==1.4.8 psutil==5.9.0
```

### GPU environment

Refitting the models also requires a separate GPU environment. The study used Python 3.12.15 with CUDA 12.8. Replace the example path with your GPU environment’s Python executable.

```powershell
$env:DOWNSTREAM_GPU_PYTHON = 'C:\path\to\cuda-environment\python.exe'
& $env:DOWNSTREAM_GPU_PYTHON -m pip install `
    --extra-index-url https://download.pytorch.org/whl/cu128 `
    torch==2.11.0+cu128 numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 `
    pandas==3.1.0 joblib==1.6.0 threadpoolctl==3.7.0
```

Keep the CPU environment active and use the same PowerShell session for the full run. The runner uses `DOWNSTREAM_GPU_PYTHON` for GPU fits.

## Data

The [download script](data/download/download.py) fetches 42 public-use XPT files from the CDC for the six 2007–2018 survey cycles. It reuses files already in `data/download/logs/`. The [preprocessing script](data/preprocess/preprocess.py) combines the survey components, constructs the 16,412-person cohort and creates the development and reporting samples using the [saved row indices](data/splits/). Run `python run.py data` for both steps.

## Code

Each script has a neighboring `logs/` folder for its local files. These include downloaded data, intermediate samples, fitting records and parameter searches. Only the empty folder markers are included on GitHub.

### Generative models

| Model | Parameter selection | Run |
| --- | --- | --- |
| Joint diffusion model | [Architecture and training length](code/generative_models/parameter_selection/joint/select_joint.py) | [Joint generation](code/generative_models/run/joint/joint.py) |
| Conditional generation (Remedy 1) | [Boosted means](code/generative_models/parameter_selection/conditional_means/select_means.py), [diffusion models](code/generative_models/parameter_selection/conditional_diffusion/select_diffusion.py) and [pilot comparisons](code/generative_models/parameter_selection/conditional_pilot/select_pilot.py) | [Conditional generation](code/generative_models/run/conditional/conditional.py) |

The [diagnostics script](code/generative_models/run/diagnostics/diagnostics.py) measures generator fidelity and checks for copying. It includes the copying test from [Meehan et al.](https://github.com/casey-meehan/data-copying), with its license.

### Regressions

| Analysis | Parameter selection | Run |
| --- | --- | --- |
| Baseline and Remedy 1 | [Boosted regression settings](code/regressions/parameter_selection/baseline/select_baseline.py) | [Cross-fitted regression](code/regressions/run/baseline/baseline.py) |
| Calibration (Remedy 2) | Uses the baseline settings and an independent pilot of the same size as the release | [Calibration](code/regressions/run/calibration/calibration.py) |
| Constrained spline (Remedy 3) | [Spline search](code/regressions/parameter_selection/splines/select_splines.py) | [Splines](code/regressions/run/splines/splines.py) |
| Constrained neural network (Remedy 3) | [Architecture, regularization and stopping](code/regressions/parameter_selection/groupsort/select_groupsort.py) | [GroupSort](code/regressions/run/groupsort/groupsort.py) |

The baseline, calibration and both constrained regressions share the same joint synthetic sample. Remedy 1 uses its own conditional sample. The [summary script](code/regressions/run/summary/summary.py) collects the estimates and draws the figure.

## Refit the study

The [runner](run.py) uses the recorded seeds, device choices and settings in [`code/settings.json`](code/settings.json). After setting up [both environments](#requirements), run

```powershell
python run.py data
python run.py all
```

A full run replaces the files in `outputs/`. To keep the published results intact, set `DOWNSTREAM_BUILD` to a separate output directory before running any commands. Use `python run.py case --group 1 --n 500 --rep 0` for one HDL replication. Use `--group 2` for systolic blood pressure. Add `--method calibrated` to limit the case to calibration. After running all cases individually, use `python run.py figure --from-runs` and `python run.py tables`.

The parameter searches are optional. For example, `python run.py tune boosting --group 1 --n 500` repeats the conditional-mean search. Other searches are `joint_search`, `diffusion`, `pilot`, `baseline_search`, `spline_search` and `groupsort_search`. Search outputs stay in the respective `logs/` folders.

The joint model used 40,000 updates for training sizes 500 and 2,000 and 20,000 updates for 8,000. The conditional pilot compares both outcomes at all three sizes. Its two replications per group informed the final choices and are included in the 30 reported replications.
