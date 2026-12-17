"""Run this simulation and draw its paper figure."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_PATHS = {
    "plot_sim4_three_panels.py": "code/plot_sim4_three_panels.py",
    "plm/popgrid.py": "code/plm/popgrid.py",
    "plm/simlib.py": "code/plm/simlib.py",
    "common.py": "code/sim/common.py",
    "make_figs.py": "code/sim/make_figs.py",
    "sim4_calibration.py": "code/sim/sim4_calibration.py"
}
LOG_PATHS = {
    "sim4_plotted_points.csv": "results/sim4_plotted_points.csv",
    "sim4_calibration.json": "code/sim/results/sim4_calibration.json"
}
FIT = ['code/sim/sim4_calibration.py']
PLOT = [['code/sim/make_figs.py'], ['code/plot_sim4_three_panels.py']]
FIGURE = 'sim4_calibration_three_panels.pdf'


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

