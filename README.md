# Semiparametric Regression with Synthetic Data

This repository contains the simulations and experiments for our study of when synthetic data preserve the regression coefficient in a partially linear model.

## Study folders

| Study | Contents |
| --- | --- |
| [Simulation 1](<Simulations/Simulation 1/simulation_1.py>) | Failure of coefficient recovery despite convergence in Wasserstein distance |
| [Simulation 2](<Simulations/Simulation 2/README.md>) | Coefficient error and conditional-mean smoothness |
| [Simulation 3](<Simulations/Simulation 3/README.md>) | Conditional generation |
| [Simulation 4](<Simulations/Simulation 4/README.md>) | Calibration |
| [Simulation 5](<Simulations/Simulation 5/README.md>) | Constrained regression |
| [Housing](Experiments/Housing/README.md) | Median house value and income, with 90 reporting replications |
| [NHANES](Experiments/NHANES/README.md) | HDL cholesterol and systolic blood pressure, with 180 outcome-specific reporting replications |

## Running the simulations

Simulation 1 is a standalone script. With Python 3.12, run these commands from the repository root.

```sh
cd "Simulations/Simulation 1"
python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0
python simulation_1.py
```

The [outputs folder](<Simulations/Simulation 1/outputs/>) contains the [figure](<Simulations/Simulation 1/outputs/sim1_failure.pdf>), population quantities, 600 pairs of coefficient estimates, and the coefficient decomposition at n = 4,096. Run `python simulation_1.py --figure-only` to redraw the figure using the included CSVs.

For Simulations 2–5, install the packages in each study's `requirements.txt` and run `python run.py` from that simulation folder. Results are written to `build/`.

## Experiments

The Housing and NHANES folders contain the code and settings for the baseline and three remedies. Raw datasets and archived run logs are excluded from this repository.
