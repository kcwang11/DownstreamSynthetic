# Simulation 2

Calculate population coefficient errors and Wasserstein distances at four smoothness levels, draw the finite samples, and fit the regressions.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the paper figure to `build/sim2_population_w1.pdf`. Run `python run.py figure` to redraw the figure from the archived measurements or population laws. Use `python run.py figure --from-runs` to redraw it after a full run. Both the finite-sample fits and the population Wasserstein calculations are included. The [run driver](run.py) lists the calculation and plotting scripts in execution order. The [logs](Logs) contain the original measurements. The [paper folder](paper) contains the original figure and verbatim LaTeX excerpts for this study.

Run `python verify.py` to check this folder against its own SHA-256 manifest.
