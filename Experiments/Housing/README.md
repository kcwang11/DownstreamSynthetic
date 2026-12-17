# Housing

This folder contains the data, code, settings, and logs for 90 Housing replications at training sizes 500, 2,000, and 8,000. The [data folder](data) holds 20,640 census block groups in the original scikit-learn cache. The [design folder](design) supplies the original row indices, seeds, frozen settings, and device choices. The group number is 0 for median house value.

## Run the experiment

Use Python 3.12.3 for the CPU steps and a separate Python 3.12.15 installation with CUDA 12.8 for GPU fits. Set the GPU executable to your installation. The recorded device was an RTX 4080 SUPER. Run the commands from this dataset folder.

```powershell
python -m pip install -r requirements-cpu.txt
$env:DOWNSTREAM_GPU_PYTHON = 'C:\path\to\cuda-environment\python.exe'
& $env:DOWNSTREAM_GPU_PYTHON -m pip install -r requirements-cuda.txt
python run.py all
```

The full run builds the samples, fits all five analyses, computes the generator diagnostics, writes the coefficient and diagnostic tables, and draws the figure. A single replication can be run with `python run.py case --n 500 --rep 0`. Add `--group` to select an outcome. The results go into `build/`. For all five fits together, the joint methods share the same generated observations. A method run by itself recreates that release from the same seed.

| Method | Full run | Hyperparameters | Original logs |
| --- | --- | --- | --- |
| No remedy — joint generation | [run.py](<No remedy/run.py>) | [tune.py](<No remedy/tune.py>) | [Logs](<No remedy/Logs>) |
| Remedy 1 — conditional generation | [run.py](<Remedy 1/run.py>) | [tune.py](<Remedy 1/tune.py>) | [Logs](<Remedy 1/Logs>) |
| Remedy 2 — calibration | [run.py](<Remedy 2/run.py>) | [tune.py](<Remedy 2/tune.py>) | [Logs](<Remedy 2/Logs>) |
| Remedy 3 — constrained regression | [run.py](<Remedy 3/run.py>) | [tune.py](<Remedy 3/tune.py>) | [Logs](<Remedy 3/Logs>) |

Run a method from this folder with `python "Remedy 1/run.py"`. For a single fit use `python "Remedy 1/run.py" case --n 500 --rep 0`. To rerun its tuning use `python "Remedy 1/tune.py"`. Each tuning script accepts `--help`. Remedy 2 uses the same joint generator and downstream regression as the baseline, with a pilot of size `m` and `b=0`. Its tuning script documents those fixed choices and can replay the shared searches. Remedy 3 includes both the spline and GroupSort implementations.

## Rebuild the paper outputs

```powershell
python run.py figure
python run.py tables
```

These commands use this folder's archived measurements. The figure is written to `build/`. The second command aggregates the diagnostic rows and compares them with [the appendix](paper/appendix.tex). After a full refit, use `python run.py figure --from-runs` and `python run.py tables --from-runs`. After running all cases individually or through all four method folders, run `python run.py collect` first. A full run from one method folder writes its own coefficient and diagnostic summaries under `build/real_data/summaries/`.

The [dataset logs](Logs) include the combined coefficient table, transport measurements, and run environments. Verification compares refits with the saved estimates. Set `DOWNSTREAM_VERIFY=0` to run from the data and frozen design without reading the historical measurements. Set `DOWNSTREAM_BUILD` to choose a separate output directory for this dataset.

The baseline joint DDPM used 5,000 updates. The held-out DDPM pilot selected the 20,000-update candidate. The pilot logs document that distinction. Remedy 1 fits boosted conditional means, a marginal covariate DDPM, and a conditional residual DDPM.

Run `python verify.py` to check this folder against its own SHA-256 manifest.
