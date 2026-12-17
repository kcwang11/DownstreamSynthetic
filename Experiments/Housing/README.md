# California Housing

We estimate the association between median income and median house value after adjusting for latitude, longitude and median house age. Each of the three training sizes (500, 2,000 and 8,000) has 30 replications. The synthetic sample size is 20 times the training size.

## Results

| File | Contents |
| --- | --- |
| [Figure](results/housing_remedy_mse.pdf) | Coefficient error and held-out Wasserstein distance. |
| [Coefficients](results/coefficients.csv) | One row per replication. `beta_real` is the estimate from the real training sample. The next five columns give the synthetic estimates. The last column gives the joint generator's held-out distance. |
| [Figure data](results/figure_data.csv) | Means, standard errors and 95% intervals for the 18 plotted points. |
| [Appendix diagnostics](results/appendix_diagnostics.csv) | Training and test losses, Wasserstein distances and copying diagnostics by generator and sample size. |

The coefficient error is the squared difference from the real training estimate, averaged across replications. To redraw the figure from the included coefficients, use Python 3.12 and run these commands from this folder.

```sh
python -m pip install -r requirements-cpu.txt
python run.py figure
```

## Data

The [download script](data/download/download.py) fetches the California Housing data through scikit-learn. The [preprocessing script](data/preprocess/preprocess.py) scales the covariates and creates the development and reporting samples using the [saved row indices](data/splits/). Run `python run.py data` for both steps.

## Code

Each script has a neighboring `logs/` folder for its local files. These include downloaded data, intermediate samples, fitting records and parameter searches. Only the empty folder markers are included on GitHub.

### Generative models

| Model | Parameter selection | Run |
| --- | --- | --- |
| Joint diffusion model | [Width and training length](code/generative_models/parameter_selection/joint/select_joint.py) | [Joint generation](code/generative_models/run/joint/joint.py) |
| Conditional generation (Remedy 1) | [Boosted means](code/generative_models/parameter_selection/conditional_means/select_means.py) and [diffusion models](code/generative_models/parameter_selection/conditional_diffusion/select_diffusion.py) | [Conditional generation](code/generative_models/run/conditional/conditional.py) |

The [diagnostics script](code/generative_models/run/diagnostics/diagnostics.py) measures generator fidelity and checks for copying. It includes the copying test from [Meehan et al.](https://github.com/casey-meehan/data-copying), with its license.

### Regressions

| Analysis | Parameter selection | Run |
| --- | --- | --- |
| Baseline and Remedy 1 | [Regression pilot](code/regressions/parameter_selection/baseline/select_baseline.py) | [Cross-fitted regression](code/regressions/run/baseline/baseline.py) |
| Calibration (Remedy 2) | Uses the baseline settings and an independent pilot of the same size as the release | [Calibration](code/regressions/run/calibration/calibration.py) |
| Constrained spline (Remedy 3) | [Spline search](code/regressions/parameter_selection/splines/select_splines.py) | [Splines](code/regressions/run/splines/splines.py) |
| Constrained neural network (Remedy 3) | [Architecture, regularization and stopping](code/regressions/parameter_selection/groupsort/select_groupsort.py) | [GroupSort](code/regressions/run/groupsort/groupsort.py) |

The baseline, calibration and both constrained regressions share the same joint synthetic sample. Remedy 1 uses its own conditional sample. The [summary script](code/regressions/run/summary/summary.py) collects the estimates and draws the figure.

## Refit the study

The [runner](run.py) uses the recorded seeds, device choices and settings in [settings.json](settings.json). The paper used Python 3.12.3 for CPU work and a separate Python 3.12.15 environment with CUDA 12.8 for GPU fits. After installing the CPU requirements above, set the GPU interpreter path in PowerShell.

```powershell
$env:DOWNSTREAM_GPU_PYTHON = 'C:\path\to\cuda-environment\python.exe'
& $env:DOWNSTREAM_GPU_PYTHON -m pip install -r requirements-cuda.txt
python run.py data
python run.py all
```

A full run replaces the files in `results/`. To keep the published results intact, set `DOWNSTREAM_BUILD` to a separate output directory before running any commands. Use `python run.py case --n 500 --rep 0` for one replication. Add `--method calibrated` to limit the case to calibration. After running all cases individually, use `python run.py figure --from-runs` and `python run.py tables`.

The parameter searches are optional. For example, `python run.py tune boosting --n 500` repeats the conditional-mean search. Other searches are `joint_search`, `diffusion`, `baseline_search`, `spline_search` and `groupsort_search`. Search outputs stay in the respective `logs/` folders. For the joint model, the pilot selected 20,000 updates and the reported fits used 5,000.
