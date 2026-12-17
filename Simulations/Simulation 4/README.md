# Simulation 4

Vary each of the real, pilot, and final sample sizes and estimate the calibrated coefficient in each replication.

Run these commands from this folder with Python 3.12.3.

```powershell
python -m pip install -r requirements.txt
python run.py
```

The full run writes the numerical outputs under `build/fresh/` and the figure to `build/sim4_calibration_three_panels.pdf`. Use `python run.py figure --from-runs` to redraw it after a full run. The [run driver](run.py) lists the calculation and plotting scripts in execution order.

The pilot spline search used 1, 2, 4, 8, 16, and 32 intervals.
