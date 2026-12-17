# Semiparametric Regression with Synthetic Data

This repository contains the five simulations and two experiments reported in [Semiparametric Regression with Synthetic Data](https://arxiv.org/abs/2612.23804). Each study has its own self-contained folder.

Each simulation may be run independently from the Python script in its folder. Its `outputs/` folder contains the numerical results (CSV) and figure (PDF) used in the paper.

The two experiments use public data from California Housing and NHANES. Each experiment folder contains the code to prepare the data, fit the joint and conditional generative models, and run the downstream regressions. The [Housing](Experiments/Housing/README.md) and [NHANES](Experiments/NHANES/README.md) guides link to the fitting and tuning scripts for each method.

The optional [`reproduce.py`](reproduce.py) script runs multiple studies from the repository root. Use `python reproduce.py simulations` to run all five simulations, or add `--sim 1 3` to run only Simulations 1 and 3. After completing the [experiment setup](#running-the-experiments), use `python reproduce.py data` to prepare both datasets and `python reproduce.py applications` to run both experiments. The `figures` command redraws figures from saved results and collects the PDFs in `build/figures/`.

## Study folders

The five simulations illustrate the paper’s five main theorems in order.

| Study | Contents |
| --- | --- |
| [Simulation 1](<Simulations/Simulation 1/simulation_1.py>) | Synthetic data can closely resemble the real data and still give the wrong coefficient. |
| [Simulation 2](<Simulations/Simulation 2/simulation_2.py>) | When relationships are smooth, a closer distributional match can mean a more accurate coefficient. |
| [Simulation 3](<Simulations/Simulation 3/simulation_3.py>) | **Conditional generation** can preserve the coefficient by capturing how the outcome depends on the other variables. |
| [Simulation 4](<Simulations/Simulation 4/simulation_4.py>) | **Calibration** adjusts synthetic outcomes to bring the coefficient closer to the real-data estimate. |
| [Simulation 5](<Simulations/Simulation 5/simulation_5.py>) | **Constrained regression** can recover the coefficient by ignoring artificial patterns in the synthetic data. |
| [Housing](Experiments/Housing/README.md) | Median house value and income, with 90 reporting replications |
| [NHANES](Experiments/NHANES/README.md) | HDL cholesterol and systolic blood pressure, with 180 outcome-specific reporting replications |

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
