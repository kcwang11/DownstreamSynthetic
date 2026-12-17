"""Run this simulation and draw its paper figure."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_PATHS = {
    "sim2_w1/calculate.py": "sim2_w1/calculate.py",
    "sim2_w1/plot.py": "sim2_w1/plot.py",
    "plm/popgrid.py": "code/plm/popgrid.py",
    "plm/simlib.py": "code/plm/simlib.py",
    "common.py": "code/sim/common.py",
    "sim2_rates.py": "code/sim/sim2_rates.py"
}
LOG_PATHS = {
    "plotted_points.csv": "sim2_w1/plotted_points.csv",
    "population_w1.csv": "sim2_w1/population_w1.csv",
    "sim2_mc.json": "code/sim/results/sim2_mc.json",
    "sim2_population.json": "code/sim/results/sim2_population.json"
}
FIT = ['code/sim/sim2_rates.py']
PLOT = [['sim2_w1/calculate.py'], ['sim2_w1/plot.py']]
FIGURE = 'sim2_population_w1.pdf'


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

