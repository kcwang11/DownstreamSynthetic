"""Run the reporting experiments for this dataset."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
GROUPS = (1, 2)
METHODS = ("ordinary", "conditional", "calibrated", "constrained_spline", "constrained_nn")


def execute(program, *args, env=None):
    subprocess.run([sys.executable, "-B", str(program), *map(str, args)], cwd=ROOT, env=env, check=True)


def prepare(groups, sizes, reps):
    build = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve() / "real_data"
    if any(not (build / f"final_g{g}_n{n}_r{r}.npz").exists() for g in groups for n in sizes for r in reps):
        execute(CODE / "real_data.py", "data")


def main(methods=METHODS):
    parser = argparse.ArgumentParser(description=__doc__)
    full = tuple(methods) == METHODS
    stages = ["all","case","data","figure","collect","tables"] if full else ["all","case","collect"]
    parser.add_argument("stage", choices=stages, nargs="?", default="all")
    parser.add_argument("--group", type=int, choices=GROUPS)
    parser.add_argument("--n", type=int, choices=(500,2000,8000))
    parser.add_argument("--rep", type=int, choices=range(30))
    parser.add_argument("--from-runs", action="store_true", help="Use newly computed results for the figure or tables.")
    args = parser.parse_args()
    env = dict(os.environ, STUDY_METHODS=",".join(methods))
    if args.stage == "data":
        execute(CODE / "real_data.py", "data")
        return
    if args.stage in ("figure", "tables"):
        execute(CODE / "outputs.py", args.stage, *(["--from-runs"] if args.from_runs else []))
        return
    if args.stage == "collect":
        execute(CODE / "real_data.py", "collect",env=env)
        return
    single = args.stage == "case"
    groups = [args.group] if args.group is not None else GROUPS[:1] if single else GROUPS
    sizes = [args.n] if args.n is not None else [500] if single else [500,2000,8000]
    reps = [args.rep] if args.rep is not None else [0] if single else range(30)
    prepare(groups,sizes,reps)
    for g in groups:
        for n in sizes:
            for r in reps:
                execute(CODE / "real_data.py", "case", "--group", g, "--n", n, "--rep", r, env=env)
    if single or any(v is not None for v in (args.group,args.n,args.rep)):
        return
    execute(CODE / "real_data.py", "collect",env=env)
    if full:
        execute(CODE / "outputs.py", "figure", "--from-runs")
        execute(CODE / "outputs.py", "tables", "--from-runs")


if __name__ == "__main__":
    main()

