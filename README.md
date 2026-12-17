# Semiparametric Regression with Synthetic Data

This repository contains the five simulations and two experiments reported in [*Semiparametric Regression with Synthetic Data: When Does Distributional Accuracy Suffice?*](https://arxiv.org/abs/2612.23804) by Kevin Wang, Fei Zou, Baiming Zou, and Didong Li.

**When does a synthetic dataset preserve a regression coefficient?** In the partially linear model $Y = X^\top \beta_0 + g_0(Z) + \varepsilon$, the target is the association between $X$ and $Y$ after adjusting for $Z$. A synthetic distribution can be arbitrarily close to the real distribution in Wasserstein distance and still give the wrong coefficient. Drawing more synthetic observations reduces sampling error, but the gap between the two population coefficients can persist.

## Results and study folders

Simulations 1–5 correspond to Sections 4.1–4.5. Each remedy links to its simulation and both experimental implementations.

| Topic in the paper | Main finding | Study folders |
| --- | --- | --- |
| **Distributional accuracy** (§3.1) | As the Wasserstein distance shrinks, the synthetic estimate approaches zero while the real-data estimate approaches $1/8$. | [Simulation 1](<Simulations/Simulation 1/>) |
| **Conditional-mean smoothness** (§3.2) | Smoother conditional means give tighter bounds on coefficient error. Once the means are Lipschitz, the sharp bound is linear in $W_1$. | [Simulation 2](<Simulations/Simulation 2/>) |
| **Remedy 1. Conditional generation** (§3.3) | Preserving the joint distribution of $(X,Y)$ given $Z$, or just the conditional mean $E[Y \mid X,Z]$, can recover the coefficient. Generating $X$ and $Y$ independently given $Z$ can destroy their association. | [Simulation 3](<Simulations/Simulation 3/>) · [Housing](<Experiments/Housing/Remedy 1/>) · [NHANES](<Experiments/NHANES/Remedy 1/>) |
| **Remedy 2. Calibration** (§3.4) | We adjust fresh synthetic outcomes using the difference between the real-data estimate and an independent synthetic pilot estimate. The calibrated estimate approaches $0.25$ even though the generator’s coefficient stays near $0.49$. | [Simulation 4](<Simulations/Simulation 4/>) · [Housing](<Experiments/Housing/Remedy 2/>) · [NHANES](<Experiments/NHANES/Remedy 2/>) |
| **Remedy 3. Constrained regression** (§3.5) | On the same synthetic sample, constrained splines smooth out oscillations introduced by the generator and recover the real coefficient. The 5-nearest-neighbor fit follows those oscillations. | [Simulation 5](<Simulations/Simulation 5/>) · [Housing](<Experiments/Housing/Remedy 3/>) · [NHANES](<Experiments/NHANES/Remedy 3/>) |

### Experiments with real data

The population coefficient is unknown in both experiments, so we measure agreement with the estimate from the real training sample. Calibration came closest in both studies because it uses that estimate directly. The results for constrained regression varied by method and sample size.

- **[California Housing](Experiments/Housing/README.md) (§5.1).** Across 90 replications, the [joint generator](<Experiments/Housing/No remedy/>) improved in empirical $W_1$ as training size grew, yet its estimates of the income–house value association moved farther from the real-data estimates. Conditional generation improved agreement at every training size.
- **[NHANES](Experiments/NHANES/README.md) (§5.2).** Across 180 outcome-specific replications, the [joint generator](<Experiments/NHANES/No remedy/>) better preserved the associations of BMI and waist circumference with HDL cholesterol and systolic blood pressure as training size grew. Conditional generation improved agreement for both outcomes at $n=8{,}000$, with mixed results at smaller sizes.

## Reproducing the results

Each simulation runs independently from the Python script in its folder. Its `outputs/` folder contains the numerical results (CSV) and figure (PDF) used in the paper. The [Housing](Experiments/Housing/README.md) and [NHANES](Experiments/NHANES/README.md) guides link to the fitting and tuning scripts for each method.

The optional [`reproduce.py`](reproduce.py) script runs multiple studies from the repository root. Use `python reproduce.py simulations` to run all five simulations, or add `--sim 1 3` to run only Simulations 1 and 3. After completing the [experiment setup](#running-the-experiments), use `python reproduce.py data` to prepare both datasets and `python reproduce.py applications` to run both experiments. The `figures` command redraws figures from saved results and collects the PDFs in `build/figures/`.

## Running the simulations

Use Python 3.12. Each script lists the packages it needs and the command to install them. The simulations generate their own data.

For example, to reproduce Simulation 1 from the repository root, run

```sh
python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
python "Simulations/Simulation 1/simulation_1.py"
```

A full run replaces the files in [`outputs/`](<Simulations/Simulation 1/outputs/>). To redraw just the figure from the included CSVs, use

```sh
python "Simulations/Simulation 1/simulation_1.py" --figure-only
```

The same commands work for Simulations 2–5 with the corresponding script and dependencies. To redraw all five figures, install the dependencies for all five scripts and run `python reproduce.py figures --sim 1 2 3 4 5`.

## Running the experiments

Run the following commands in PowerShell from either `Experiments/Housing/` or `Experiments/NHANES/`. The paper used separate Python 3.12 environments for CPU and GPU work, with CUDA 12.8 for the GPU fits. Replace the example path with the Python executable in your GPU environment.

```powershell
python -m pip install -r requirements-cpu.txt
$env:DOWNSTREAM_GPU_PYTHON = 'C:\path\to\cuda-environment\python.exe'
& $env:DOWNSTREAM_GPU_PYTHON -m pip install -r requirements-cuda.txt
$env:DOWNSTREAM_VERIFY = "0"
```

The repository excludes raw data and archived run logs. Setting `DOWNSTREAM_VERIFY` to `0` skips comparisons with those logs.

### Obtain the data

The [California Housing loader](Experiments/Housing/code/kernels/Simulations/real_data/data.py) uses scikit-learn to download the California Housing dataset into `data/california/` the first time you run the preprocessing step.

The **NHANES** experiment uses 42 public-use XPT files from the six 2007–2018 survey cycles. Place these files in `data/nhanes/` or use the included [download helper](Experiments/NHANES/code/kernels/Simulations/nhanes_design/audit_available_cohort.py) to fetch them from the CDC.

<details>
<summary>Download the 42 files from the CDC</summary>

Run this command in PowerShell from `Experiments/NHANES/`. It reuses any files already in `data/nhanes/`.

```powershell
@'
import sys
from pathlib import Path

sys.path.insert(0, "code/kernels")
from Simulations.nhanes_design import audit_available_cohort as nhanes

nhanes.RAW = Path("data/nhanes")
nhanes.RAW.mkdir(parents=True, exist_ok=True)
for year, suffix in nhanes.CYCLES:
    for component in nhanes.COMPONENTS:
        nhanes.fetch((year, suffix, component))
'@ | python
```

</details>

### Prepare the data and fit the models

In either experiment folder, run the following commands to preprocess the data, construct the samples, and fit the models. The tables and figure are saved in `build/`.

```powershell
python run.py data
python run.py all
```

The five analyses cover joint generation (`No remedy/`), conditional generation (`Remedy 1/`), calibration (`Remedy 2/`), and two constrained regressions, spline and GroupSort (`Remedy 3/`). To try a single replication first, run `python run.py case --n 500 --rep 0`.
