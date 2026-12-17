# Simulation 4

Vary each of the real, pilot, and final sample sizes and estimate the calibrated coefficient in each replication.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the paper figure to `build/sim4_calibration_three_panels.pdf`. Run `python run.py figure` to redraw the figure from the archived measurements or population laws. Use `python run.py figure --from-runs` to redraw it after a full run. The [run driver](run.py) lists the calculation and plotting scripts in execution order. The [logs](Logs) contain the original measurements. The [paper folder](paper) contains the original figure and verbatim LaTeX excerpts for this study.

The pilot spline search used 1, 2, 4, 8, 16, and 32 intervals. The supplied appendix describes all integers from 1 to 32.

Run `python verify.py` to check this folder against its own SHA-256 manifest.
