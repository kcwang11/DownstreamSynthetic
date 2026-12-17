# Simulation 3

Calculate the coefficient under each of the three conditional generators, draw the samples, and fit the regressions.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the figure to `build/sim3_population_error.pdf`. Use `python run.py figure --from-runs` to redraw it after a full run. The [run driver](run.py) lists the calculation and plotting scripts in execution order.
