# NHANES

This folder contains the code and settings for 180 outcome-specific NHANES replications at training sizes 500, 2,000, and 8,000. Place the 42 public-use XPT files from the six 2007–2018 cycles in `data/nhanes/` to construct the 16,412-person cohort. The [design folder](design) supplies the original row indices, seeds, frozen settings, and device choices. The group number is 1 for HDL cholesterol and 2 for systolic blood pressure.

## Run the experiment

Use Python 3.12.3 for the CPU steps and a separate Python 3.12.15 installation with CUDA 12.8 for GPU fits. Set the GPU executable to your installation. The recorded device was an RTX 4080 SUPER. Run the commands from this dataset folder.

```powershell
python -m pip install -r requirements-cpu.txt
$env:DOWNSTREAM_GPU_PYTHON = 'C:\path\to\cuda-environment\python.exe'
& $env:DOWNSTREAM_GPU_PYTHON -m pip install -r requirements-cuda.txt
$env:DOWNSTREAM_VERIFY = "0"
python run.py all
```

The full run builds the samples, fits all five analyses, computes the generator diagnostics, writes the coefficient and diagnostic tables, and draws the figure. A single replication can be run with `python run.py case --n 500 --rep 0`. Add `--group` to select an outcome. The results go into `build/`. For all five fits together, the joint methods share the same generated observations. A method run by itself recreates that release from the same seed.

| Method | Full run | Hyperparameters |
| --- | --- | --- |
| No remedy — joint generation | [run.py](<No remedy/run.py>) | [tune.py](<No remedy/tune.py>) |
| Remedy 1 — conditional generation | [run.py](<Remedy 1/run.py>) | [tune.py](<Remedy 1/tune.py>) |
| Remedy 2 — calibration | [run.py](<Remedy 2/run.py>) | [tune.py](<Remedy 2/tune.py>) |
| Remedy 3 — constrained regression | [run.py](<Remedy 3/run.py>) | [tune.py](<Remedy 3/tune.py>) |

Run a method from this folder with `python "Remedy 1/run.py"`. For a single fit use `python "Remedy 1/run.py" case --n 500 --rep 0`. To rerun its tuning use `python "Remedy 1/tune.py"`. Each tuning script accepts `--help`. Remedy 2 uses the same joint generator and downstream regression as the baseline, with a pilot of size `m` and `b=0`. Its tuning script documents those fixed choices and can replay the shared searches. Remedy 3 includes both the spline and GroupSort implementations.

## Figures and diagnostics

After a full run, regenerate the figure and check the diagnostic table with

```powershell
python run.py figure --from-runs
python run.py tables --from-runs
```

The figure is saved in `build/`. The table command compares `build/real_data/appendix_diagnostics.csv` with the [reference values](design/expected_diagnostics.csv). If you ran the cases individually, run `python run.py collect` first.

The repository excludes raw datasets and archived logs. Setting `DOWNSTREAM_VERIFY=0` skips comparisons with archived fits. The diagnostic table check still runs.

The reported Remedy 1 results used a marginal covariate DDPM and a joint conditional residual DDPM. Two pilot replications per group informed the final choices and were included in the 30 reported replications. The baseline joint DDPM used 40,000 updates at training sizes 500 and 2,000 and 20,000 at 8,000.
