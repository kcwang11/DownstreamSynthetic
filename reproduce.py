"""Run the simulations and experiments or collect their figures."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SIMULATION_1 = ROOT / "Simulations" / "Simulation 1"
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()


def studies(ids):
    return [ROOT / "Simulations" / f"Simulation {n}" for n in ids]


def applications():
    return [ROOT / "Experiments" / name for name in ("Housing","NHANES")]


def study_build(study):
    if "DOWNSTREAM_BUILD" in os.environ:
        return BUILD / study.relative_to(ROOT)
    return study / ("outputs" if study == SIMULATION_1 else "build")


def invoke(study, *args):
    env = dict(os.environ, DOWNSTREAM_BUILD=str(study_build(study)), PYTHONDONTWRITEBYTECODE="1")
    script = study / "run.py"
    if study == SIMULATION_1:
        script = study / "simulation_1.py"
        if args[0] == "figure":
            source = study_build(study) if "--from-runs" in args else study / "outputs"
            args = ("--figure-only", str(source))
        else:
            args = args[1:]
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=study, env=env, check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["figures","simulations","applications","data"])
    p.add_argument("--sim", type=int, nargs="+", choices=range(1, 6), help="Limit runs or figures to these simulations")
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--from-runs",action="store_true")
    args=p.parse_args()
    selected = studies(args.sim or range(1, 6))
    if args.stage == "simulations":
        for folder in selected:
            invoke(folder,"all","--workers",str(args.workers))
    elif args.stage in ("applications","data"):
        for folder in applications():
            invoke(folder,"all" if args.stage=="applications" else "data")
    else:
        dest = BUILD / "figures"
        dest.mkdir(exist_ok=True,parents=True)
        if args.sim is None:
            selected.extend(applications())
        for folder in selected:
            invoke(folder,"figure",*(["--from-runs"] if args.from_runs else []))
            # Each study writes its final PDF to the top of its build directory.
            figure, = study_build(folder).glob("*.pdf")
            shutil.copy2(figure, dest / figure.name)


if __name__ == "__main__":
    main()
