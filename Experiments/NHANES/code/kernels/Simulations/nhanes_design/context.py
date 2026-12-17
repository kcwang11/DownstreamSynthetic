"""Observed NHANES data access and original seed conventions."""
from pathlib import Path
import hashlib
import json
import os
import joblib
import numpy as np
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run_v1"
NS = [500,2000,8000]
OUTCOMES = ["hdl","sbp"]

def seed(*parts):
    return int(np.random.SeedSequence([2026110207,*map(int,parts)]).generate_state(1)[0] % (2**31-1))


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def atomic_json(path,data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def save(path,data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    joblib.dump(data,temp,compress=0);os.replace(temp,path)


def load_data():
    return np.load(ROOT/"cohort.npz")


def values(data, indices, outcome):
    return np.column_stack((data["x"][indices],data["y"][indices,outcome],data["z"][indices]))

def training(exp,outcome,n,rep):
    if exp != "observed":
        raise ValueError("Only observed NHANES is active; historical experiments are under deprecated/code.")
    data=load_data();order=np.random.default_rng(seed(70,rep)).permutation(data["pool"])
    return values(data,order[:n],outcome)


def development(exp,outcome,split_seed):
    if exp != "observed":
        raise ValueError("Only observed NHANES is active; historical experiments are under deprecated/code.")
    data=load_data();order=np.random.default_rng(seed(80,split_seed)).permutation(data["construction"])
    return values(data,order[:3000],outcome),values(data,order[3000:],outcome)
