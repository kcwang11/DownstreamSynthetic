# Simulation 5

Fit the 5-nearest-neighbor and constrained spline regressions on the same 400,000 observations at each frequency and smoothness level.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the paper figure to `build/sim5_combined_bound.pdf`. Run `python run.py figure` to redraw the figure from the archived measurements or population laws. Use `python run.py figure --from-runs` to redraw it after a full run. The [run driver](run.py) lists the calculation and plotting scripts in execution order. The [logs](Logs) contain the original measurements. The [paper folder](paper) contains the original figure and verbatim LaTeX excerpts for this study.

Run `python verify.py` to check this folder against its own SHA-256 manifest.

The run also writes the five-row appendix coupling table as CSV and LaTeX under `build/fresh/results/sim5/`. The figure-only command writes the same table under `build/recorded/results/sim5/`.
