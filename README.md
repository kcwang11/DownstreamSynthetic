# Semiparametric Regression with Synthetic Data

This repository contains the simulations and experiments for the paper https://arxiv.org/abs/2612.23804. 

## Simulations

Each folder contains one standalone Python script and an `outputs/` folder with the numerical results and figure. The scripts generate their own data.

| Script | Question | Results |
| --- | --- | --- |
| [Simulation 1](<Simulations/Simulation 1/simulation_1.py>) | Can a synthetic distribution converge while the regression coefficient stays inconsistent? | [CSVs](<Simulations/Simulation 1/outputs/>) · [Figure](<Simulations/Simulation 1/outputs/sim1_failure.pdf>) |
| [Simulation 2](<Simulations/Simulation 2/simulation_2.py>) | How does conditional-mean smoothness affect the rate of coefficient recovery? | [CSVs](<Simulations/Simulation 2/outputs/>) · [Figure](<Simulations/Simulation 2/outputs/sim2_population_w1.pdf>) |
| [Simulation 3](<Simulations/Simulation 3/simulation_3.py>) | Which conditional relationships must the generator preserve? | [CSVs](<Simulations/Simulation 3/outputs/>) · [Figure](<Simulations/Simulation 3/outputs/sim3_population_error.pdf>) |
| [Simulation 4](<Simulations/Simulation 4/simulation_4.py>) | How do the real, pilot and synthetic sample sizes affect calibration? | [CSVs](<Simulations/Simulation 4/outputs/>) · [Figure](<Simulations/Simulation 4/outputs/sim4_calibration_three_panels.pdf>) |
| [Simulation 5](<Simulations/Simulation 5/simulation_5.py>) | How do constrained splines compare with five-nearest-neighbor regression? | [CSVs](<Simulations/Simulation 5/outputs/>) · [Figure](<Simulations/Simulation 5/outputs/sim5_combined_bound.pdf>) |

### Running the simulations

Use Python 3.12. Each script lists its dependencies at the top. To install the packages for all five simulations, run

```sh
python -m pip install numpy==1.26.4 scipy==1.12.0 joblib==1.4.2 matplotlib==3.10.0 numba==0.65.0 threadpoolctl==3.5.0
```

For example, from the repository root, run Simulation 2 from scratch with

```sh
python "Simulations/Simulation 2/simulation_2.py"
```

A full run replaces the CSVs and PDF in that study's `outputs/` folder. Use `--workers 1` to reduce memory use or `--figure-only` to redraw a plot from its CSVs without repeating the simulation.

To run all five studies, use `python reproduce.py simulations`. To redraw the five simulation figures and collect them in `build/figures/`, run

```sh
python reproduce.py figures --sim 1 2 3 4 5
```

## Experiments

The [California Housing](Experiments/Housing/README.md) and [NHANES](Experiments/NHANES/README.md) folders contain the code and settings for the baseline and three remedies. Raw datasets and archived run logs are excluded from this repository.
