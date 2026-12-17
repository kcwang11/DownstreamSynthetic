"""Refit the application hyperparameter searches using the development observations."""
import argparse
from itertools import product
import json
import os
from pathlib import Path
import sys
import zipfile

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve()
GROUPS = (1, 2)
for method in ("No remedy","Remedy 1","Remedy 3"):
    sys.path.append(str(ROOT/method))
DATA = BUILD / "real_data"
RESULTS = BUILD / "tuning"
RECORDS = ROOT / "Logs"
DESIGN = ROOT / "design"
VERIFY = os.environ.get("DOWNSTREAM_VERIFY", "1") != "0"
sys.path.insert(0, str(CODE / "sources"))
os.environ["SCIKIT_LEARN_DATA"] = str(ROOT / "data/california")
for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def archived(name, filename):
    paths = list(ROOT.glob("*/Logs/tuning/"+name+".zip"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one tuning archive for {name}, found {paths}.")
    with zipfile.ZipFile(paths[0]) as z:
        matches = [p for p in z.namelist() if p.endswith("/"+filename)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {filename} in {name}")
        return json.loads(z.read(matches[0]))


def development(g, reserve, split):
    from Simulations.nhanes_design import context
    context.ROOT = DATA
    if g:
        return context.development("observed",g-1,split)
    from Simulations.real_data.data import load_california_housing_split
    indices = read(DESIGN / "housing_spline_reserves.json")[f"rep{reserve}"]
    order = np.random.default_rng(context.seed(1400,split)).permutation(indices)
    full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    return full[order[:3000]], full[order[3000:]]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    stages=["boosting","splines","groupsort","groupsort-stopping"]
    if 1 in GROUPS:
        stages.append("nhanes-joint")
    parser.add_argument("stage",choices=stages)
    parser.add_argument("--group",type=int,choices=GROUPS,nargs="+",default=GROUPS)
    parser.add_argument("--n",type=int,choices=(500,2000,8000),nargs="+",default=[500,2000,8000])
    args=parser.parse_args()
    if args.stage in ("nhanes-joint","boosting"):
        if args.stage=="nhanes-joint":
            from joint_search import joint_nhanes as fit
        else:
            from boosting_search import boosting as fit
        for g in args.group:
            for n in args.n:
                fit(g,n)
    else:
        from regression_search import groupsort,splines,stopping
        fit={"groupsort":groupsort,"splines":splines,"groupsort-stopping":stopping}[args.stage]
        for g in args.group:
            fit(g)

if __name__=="__main__":
    sys.modules["tuning_support"]=sys.modules[__name__]
    main()
