"""Environment-independent configuration and paths for the two-rep DDPM test."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parent;SIM=ROOT.parent;RUN=ROOT/'conditional_ddpm_pilot/run_v1';SOURCE=ROOT/'conditional_structure_revision/run_v1'
CPU='C:/ProgramData/miniconda3/python.exe';GPU='C:/Users/Mapache/.conda/envs/downstream-sims/python.exe'
GROUPS=[('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')];VARIANTS=['direct','boosted_residual','nn_residual'];CHECKPOINTS=[250,750,2000]
DIFFUSION_CHECKPOINTS=[500,1500,4000]


def seed(*parts):return int(np.random.SeedSequence([2026112254,*parts]).generate_state(1)[0]%(2**31-1))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(100):
        try:temp.replace(path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def key(g,n,r):return f'g{g}_n{n}_r{r}'
def zkey(d,n,r):return f'd{d}_n{n}_r{r}'
def cases():return [(g,n,r) for g in range(3) for n in [500,2000,8000] for r in [0,1]]
def zcases():return [(d,n,r) for d in [0,1] for n in [500,2000,8000] for r in [0,1]]
def k(g):return 2 if g==0 else 3
def data(g,n,r):
    with np.load(SOURCE/'data'/f'final_{key(g,n,r)}.npz') as d:return d['train'],d['test'],d['other']
def dev(g,n,s=0):
    with np.load(SOURCE/'data'/f'dev_g{g}_n{n}_s{s}.npz') as d:return d['train'],d['valid'],d['reference']
def mean_folder(g,n,r,family):return RUN/'mean_models'/key(g,n,r)/family
def model_folder(g,n,r,variant):return RUN/'models'/variant/key(g,n,r)
def input_path(g,n,r,variant):return RUN/'inputs'/variant/f'{key(g,n,r)}.npz'


def nn_configs(g):
    return [dict(width=w,dropout=dp,weight_decay=wd,lr=.001,horizon=2000,frequencies=f,continuous=3 if not g else 4) for w,dp,wd,f in [(64,.1,.001,0),(64,.3,.01,0),(128,.2,.01,0),(128,.2,.01,6)]]


def diffusion_configs(marginal=False):
    return [dict(width=64,dropout=dp,weight_decay=wd,lr=.001,horizon=4000,steps=200,marginal=marginal) for dp,wd in [(.1,.001),(.3,.01)]]


def progress(phase,done,total,started=None):
    value=dict(phase=phase,completed=done,total=total,percent=100*done/max(1,total),updated_unix=time.time())
    if started is not None and done:value['eta_seconds']=(time.time()-started)/done*(total-done)
    atomic(RUN/f'progress_{phase}.json',value)
