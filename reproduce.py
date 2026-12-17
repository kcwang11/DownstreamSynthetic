"""Run one or more self-contained studies and assemble the manuscript."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()
PAPER = ROOT / "Misc/paper"


def verify():
    with (ROOT / "SHA256SUMS.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        with (ROOT / row["path"]).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {row['path']}")
    print(f"Verified {len(rows)} files.")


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


def paper(fresh):
    output = BUILD / "paper"
    output.mkdir(exist_ok=True,parents=True)
    for name in ("paper.tex","ref.bib"):
        shutil.copy2(PAPER / name, output / name)
    if fresh:
        for fig in (PAPER/"figures").glob("*.pdf"):
            if not (output/"figures"/fig.name).is_file():
                raise FileNotFoundError(f"Run 'python reproduce.py figures --from-runs' to build {fig.name}.")
    else:
        shutil.copytree(PAPER/"figures",output/"figures",dirs_exist_ok=True)
    subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","paper.tex"],cwd=output,check=True)
    print(output/"paper.pdf")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["paper","figures","simulations","applications","data","verify"])
    p.add_argument("--sim",type=int,nargs="+",choices=range(1,6),default=list(range(1,6)))
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--from-runs",action="store_true")
    args=p.parse_args()
    if args.stage == "verify":
        verify()
    elif args.stage == "paper":
        paper(args.from_runs)
    elif args.stage == "simulations":
        for folder in studies(args.sim):
            invoke(folder,"all","--workers",str(args.workers))
    elif args.stage in ("applications","data"):
        for folder in applications():
            invoke(folder,"all" if args.stage=="applications" else "data")
    else:
        dest=BUILD/"paper/figures"
        dest.mkdir(exist_ok=True,parents=True)
        for folder in studies(args.sim)+applications():
            invoke(folder,"figure",*(["--from-runs"] if args.from_runs else []))
            reference,=(folder/"paper").glob("*.pdf")
            shutil.copy2(study_build(folder)/reference.name,dest/reference.name)


if __name__ == "__main__":
    main()

