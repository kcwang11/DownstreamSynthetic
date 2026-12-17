# Semiparametric Regression with Synthetic Data

This repository contains the simulations and experiments for our study of when synthetic data preserve the regression coefficient in a partially linear model.

## Study folders

| Study | Contents |
| --- | --- |
| [Simulation 1](<Simulations/Simulation 1/README.md>) | Failure of coefficient recovery despite convergence in Wasserstein distance |
| [Simulation 2](<Simulations/Simulation 2/README.md>) | Coefficient error and conditional-mean smoothness |
| [Simulation 3](<Simulations/Simulation 3/README.md>) | Conditional generation |
| [Simulation 4](<Simulations/Simulation 4/README.md>) | Calibration |
| [Simulation 5](<Simulations/Simulation 5/README.md>) | Constrained regression |
| [Housing](Experiments/Housing/README.md) | Median house value and income, with 90 reporting replications |
| [NHANES](Experiments/NHANES/README.md) | HDL cholesterol and systolic blood pressure, with 180 outcome-specific reporting replications |

To run a simulation, install the packages listed in its `requirements.txt` and run `python run.py` from that simulation folder. The script writes the results and figure to `build/`.

The Housing and NHANES folders contain the code and settings for the baseline and three remedies. Raw datasets and archived run logs are excluded from this repository.
