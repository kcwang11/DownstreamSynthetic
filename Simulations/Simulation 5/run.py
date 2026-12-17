"""Run this simulation and draw its paper figure."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_PATHS = {
    "coupling_table.py": "coupling_table.py",
    "plot_sim5_combined_bound.py": "code/plot_sim5_combined_bound.py",
    "Simulations/sim5_alpha1_resolved.py": "Simulations/sim5_alpha1_resolved.py",
    "Simulations/sim5_knn_remedy3.py": "Simulations/sim5_knn_remedy3.py",
    "Simulations/sim5_real_sanity.py": "Simulations/sim5_real_sanity.py",
    "Simulations/sim5_reconstruction.py": "Simulations/sim5_reconstruction.py",
    "Simulations/__init__.py": "Simulations/__init__.py"
}
LOG_PATHS = {
    "config.json": "results/sim5/config.json",
    "progress.txt": "results/sim5/progress.txt",
    "replications.json": "results/sim5/replications.json",
    "summary.csv": "results/sim5/summary.csv",
    "summary.json": "results/sim5/summary.json"
}
FIT = ['-m', 'Simulations.sim5_knn_remedy3', '--sample-size', '400000', '--replications', '30', '--neighbors', '5', '--workers', '{workers}', '--output', 'results/sim5']
PLOT = [['code/plot_sim5_combined_bound.py'], ['coupling_table.py']]
FIGURE = 'sim5_combined_bound.pdf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "figure"], nargs="?", default="all")
    parser.add_argument("--from-runs", action="store_true", help="Plot measurements produced by a previous full run.")
    parser.add_argument("--workers", type=int, default=12, help="Worker count for Simulation 5.")
    args = parser.parse_args()
    fresh = args.stage == "all" or args.from_runs
    build = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()
    work = build / ("fresh" if fresh else "recorded")
    def stage_files(source, paths):
        for filename, relative in paths.items():
            path=work / relative
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT / source / filename,path)
    stage_files("code",SOURCE_PATHS)
    if not fresh:
        stage_files("Logs",LOG_PATHS)
    for name in ("results", "figures"):
        (work / name).mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    commands = []
    if args.stage == "all":
        commands.append([item.replace("{workers}", str(args.workers)) for item in FIT])
    commands.extend(PLOT)
    for cmd in commands:
        subprocess.run([sys.executable, "-B", *cmd], cwd=work, env=env, check=True)
    out = build / FIGURE
    shutil.copyfile(work / "figures" / FIGURE, out)
    print(out)


if __name__ == "__main__":
    main()

