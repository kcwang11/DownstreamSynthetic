# Semiparametric Regression with Synthetic Data

The [paper and appendix](Misc/paper/paper.pdf) study when synthetic data preserve a partially linear regression coefficient. Each simulation folder and each dataset folder can be copied on its own. It contains the programs, inputs, settings, reference results, and instructions for that study.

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
| [Misc](Misc) | Complete LaTeX source, bibliography, compiled paper, manuscript build logs, and reproducibility notes |

In a simulation folder, run `python run.py` to draw the samples, fit the regressions, and generate the figure. In a dataset folder, run `python run.py all` for all five analyses or `python "Remedy 1/run.py"` for conditional generation alone. Each dataset contains its own `No remedy`, `Remedy 1`, `Remedy 2`, and `Remedy 3` folders. Each method folder has a full-run entry point, a tuning entry point, and its original measurements in `Logs/`. Its data, random seeds, and support code are in the same dataset folder. The dataset README gives the CPU and GPU setup.

## Rebuild the whole paper

Run these commands from the export root. The figure check requires Poppler's `pdftoppm`. The manuscript build uses latexmk, BibTeX, and a TeX installation with the packages in the [preamble](Misc/paper/paper.tex).

```powershell
python reproduce.py verify
python reproduce.py figures
python check_paper.py
python reproduce.py paper --from-runs
```

This rebuilds the figures from saved measurements or population calculations, checks the seven figures and both application diagnostic tables, and compiles `build/paper/paper.pdf`. To compile directly with the supplied PDFs, run `python reproduce.py paper`.

To refit all studies from data, run the following commands after installing the study dependencies and setting `DOWNSTREAM_GPU_PYTHON`.

```powershell
python reproduce.py simulations
python reproduce.py applications
python reproduce.py figures --from-runs
python check_paper.py --from-runs
python reproduce.py paper --from-runs
```

Study outputs default to each study's `build/` directory. Setting `DOWNSTREAM_BUILD` on a root command gives each study its own subdirectory under the specified path. Setting `DOWNSTREAM_VERIFY=0` skips comparisons with archived measurements during refitting. The [experiment notes](Misc/REPRODUCIBILITY.md) describe the reporting runs, the tuning choices, and differences between the manuscript and the code.
