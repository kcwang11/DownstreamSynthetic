# Semiparametric Regression with Synthetic Data

This repository contains the simulations and experiments for the paper https://arxiv.org/abs/2612.23804. In the paper are 5 simulations and 2 experiments, which are organized into the self contained folders listed below. Each simulation may be reproduced independently by running the .py file, and collects all resources used in the paper in its outputs folder. Each experiment requires the user to first download the dataset from the official source into the corresponding Data folder, which includes a script to do so from the source available at the time of the paper's release, as well as a script to perform all data preprocessing. For each experiment, there are two generative models and a number of regressions that need to be fit and run. This code is available in...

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


## Running the experiments


