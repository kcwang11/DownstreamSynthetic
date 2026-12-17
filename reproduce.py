"""Run the simulations and experiments or collect their figures."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()


def studies(ids):
    return [ROOT / "Simulations" / f"Simulation {n}" for n in ids]


def applications():
    return [ROOT / "Experiments" / name for name in ("Housing","NHANES")]


def study_build(study):
    if "DOWNSTREAM_BUILD" in os.environ:
        return BUILD / study.relative_to(ROOT)
    return study / "build"


def invoke(study, *args):
    env = dict(os.environ, DOWNSTREAM_BUILD=str(study_build(study)), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-B",str(study / "run.py"),*args], cwd=study, env=env, check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["figures","simulations","applications","data"])
    p.add_argument("--sim",type=int,nargs="+",choices=range(1,6),default=list(range(1,6)))
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--from-runs",action="store_true")
    args=p.parse_args()
    if args.stage == "simulations":
        for folder in studies(args.sim):
            invoke(folder,"all","--workers",str(args.workers))
    elif args.stage in ("applications","data"):
        for folder in applications():
            invoke(folder,"all" if args.stage=="applications" else "data")
    else:
        dest = BUILD / "figures"
        dest.mkdir(exist_ok=True,parents=True)
        for folder in studies(args.sim)+applications():
            invoke(folder,"figure",*(["--from-runs"] if args.from_runs else []))
            # Each study writes its final PDF to the top of its build directory.
            figure, = study_build(folder).glob("*.pdf")
            shutil.copy2(figure, dest / figure.name)


if __name__ == "__main__":
    main()
