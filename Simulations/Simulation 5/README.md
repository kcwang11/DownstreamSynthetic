# Simulation 5

Fit the 5-nearest-neighbor and constrained spline regressions on the same 400,000 observations at each frequency and smoothness level.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the figure to `build/sim5_combined_bound.pdf`. Use `python run.py figure --from-runs` to redraw it after a full run. The [run driver](run.py) lists the calculation and plotting scripts in execution order.

The run also writes the five coupling bounds for each smoothness level to `build/fresh/results/sim5/coupling_table.csv`.
