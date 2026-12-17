"""Expanded component-only search, observed housing and NHANES; no beta access."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
import torch
from Simulations.nhanes_design.context import atomic_json,seed,development
from Simulations.nhanes_design.nn_remedy import CANDIDATES
from Simulations.real_data.data import load_california_housing_split
from .model import fit,predict

ROOT=Path(__file__).parent;RUN=ROOT/'run_v1';WORKSPACE=ROOT.parents[1]
RESERVES=WORKSPACE/'Simulations/real_data/results/nn_remedy_v2_corrected/protocol.json'


def grid():
    result=[dict(width=c['width'],depth=c['depth'],max_updates=c['updates'],lr=c['lr'],
                 weight_decay=0.,parameter_bound=1.,lipschitz_cap=None,standardize_target=False,patience_checks=None) for c in CANDIDATES]
    rng=np.random.default_rng(2026110308)
    while len(result)<48:
        row=dict(width=int(rng.choice([32,64,128,256])),depth=int(rng.choice([1,2,3,4])),
                 max_updates=int(rng.choice([8000,30000])),lr=float(rng.choice([.0003,.001,.003])),
                 weight_decay=float(rng.choice([0.,1e-6,1e-4,1e-2])),parameter_bound=float(rng.choice([.25,1.,4.])),
                 lipschitz_cap=rng.choice([8.,32.,128.,512.,2048.,None]),
                 standardize_target=bool(rng.integers(2)),patience_checks=int(rng.choice([6,12])))
        if row not in result:result.append(row)
    return result


GRID=grid()


def contexts():return [('housing',r,0) for r in range(30)]+[('nhanes',0,o) for o in [0,1]]


def key(c):return f'{c[0]}_r{c[1]}_o{c[2]}'


def data(c,split):
    if c[0]=='nhanes':return development('observed',c[2],split)
    indices=json.loads(RESERVES.read_text())['reserve_by_replication'][f'rep{c[1]}']
    full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    order=np.random.default_rng(seed(1400,split)).permutation(indices)
    return full[order[:3000]],full[order[3000:]]


def prepare():
    RUN.mkdir(exist_ok=True)
    files=list(ROOT.glob('*.py'))+[RESERVES,WORKSPACE/'Simulations/nhanes_design/cohort.npz',
                                 WORKSPACE/'Simulations/nhanes_design/context.py',
                                 WORKSPACE/'Simulations/real_data/data.py']
    protocol=dict(grid=GRID,contexts=contexts(),observed_only=True,components=66,
                  split='2400 fit/600 early stopping inside each outer3000 training split; outer1000 ranks candidates. Two existing outer splits. No final test or coefficient results read.',
                  search='48 prespecified configurations. Screen each component on split0 with at most2000 updates; promote top6 plus all six original configurations. Finalists evaluated on both outer splits with their full budget/early stopping. Winner minimizes mean outer validation MSE; ties favor smaller candidate index.',
                  restriction='All parameters hard-bounded; optional explicit Lipschitz cap enforced per layer. Target standardization uses fit-only mean/SD; cap converted back to original output units. Output clipping fixed[-40,40].',
                  stopping='Check inner stopping MSE every200 updates. Restore lowest stopping-MSE checkpoint. Patience6/12 checks, minimum1000 updates, improvement threshold0.0001 of stopping response variance. Fixed-budget original configurations retain their best inner stopping checkpoint too.',
                  limitation='Successive screening may discard slow-learning configurations; outer validation scores are selection scores, not independent final-test performance. No asymptotic or global optimization claim.',
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path=RUN/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol)),'Tuning protocol changed'
    else:atomic_json(path,protocol)


def initialize(threads):
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(threads)
    global LIMITS
    LIMITS=threadpool_limits(limits=threads)


def task(args):
    stage,c,target,candidate,split=args
    path=RUN/stage/f'{key(c)}_t{target}_c{candidate}_s{split}.json'
    if path.exists():return
    outer,valid=data(c,split);targets=2 if c[0]=='housing' else 3
    # Outer training order is already independently shuffled; stop set never ranks candidates.
    net,diagnostics=fit(outer[:2400,targets:],outer[:2400,target],outer[2400:,targets:],outer[2400:,target],
                        GRID[candidate],seed(1410,split,target),2000 if stage=='screen' else None)
    score=float(np.mean((predict(net,valid[:,targets:],diagnostics)-valid[:,target])**2))
    atomic_json(path,dict(context=list(c),target=target,candidate=candidate,split=split,validation_mse=score,diagnostics=diagnostics))


def profile_worker(threads):
    initialize(threads)
    c=('nhanes',0,0);outer,_=data(c,0)
    config=dict(width=256,depth=4,max_updates=400,lr=.001,weight_decay=.0001,parameter_bound=4.,
                lipschitz_cap=2048.,standardize_target=True,patience_checks=12)
    start=time.time();fit(outer[:2400,3:],outer[:2400,0],outer[2400:,3:],outer[2400:,0],config,140)
    print(json.dumps(dict(threads=threads,seconds=time.time()-start)),flush=True)


def profile():
    records=[]
    for threads in [1,2,4]:
        name=f'profile_{threads}'
        with (RUN/f'{name}.stdout.log').open('w') as out,(RUN/f'{name}.stderr.log').open('w') as err:
            child=subprocess.Popen([sys.executable,'-m','Simulations.nn_component_tuning.launch','profile_worker','--threads',str(threads)],stdout=out,stderr=err)
            p=psutil.Process(child.pid);peak=0;cpu=0.
            while child.poll() is None:
                try:
                    peak=max(peak,sum(x.memory_info().rss for x in [p]+p.children(recursive=True)));cpu=max(cpu,p.cpu_percent(interval=.1))
                except psutil.Error:pass
                time.sleep(.05)
            if child.returncode:raise RuntimeError(f'Profile failed: {name}')
        r=json.loads((RUN/f'{name}.stdout.log').read_text().strip().splitlines()[-1]);records.append(dict(**r,peak_rss_bytes=peak,peak_cpu_percent=cpu))
    options=[]
    for r in records:
        per_job=math.ceil(1.5*(r['peak_rss_bytes']+256*2**20))
        workers=min(max(1,math.floor(.75*(psutil.cpu_count(logical=False) or 1))//r['threads']),math.floor(.7*psutil.virtual_memory().available/per_job))
        if workers:options.append(dict(threads=r['threads'],workers=workers,per_job_bytes=per_job,throughput=workers/r['seconds']))
    result=dict(measurements=records,chosen=max(options,key=lambda x:x['throughput']));atomic_json(RUN/'resources.json',result);return result['chosen']


def status(stage,**values):atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**values))


def batches(stage,tasks,resources):
    remaining=list(tasks)
    while remaining:
        load=psutil.cpu_percent(interval=1);cores=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))
        count=min(resources['workers'],cores//resources['threads'],math.floor(.7*psutil.virtual_memory().available/resources['per_job_bytes']))
        if count<1:time.sleep(5);continue
        batch,remaining=remaining[:count],remaining[count:]
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(batch),initializer=initialize,initargs=(resources['threads'],)) as pool:list(pool.map(task,batch))
        status(stage,remaining=len(remaining),total=len(tasks))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run','profile_worker']);parser.add_argument('--threads',type=int,default=1);args=parser.parse_args()
    if args.stage=='profile_worker':profile_worker(args.threads);return
    prepare()
    if args.stage=='prepare':return
    try:
        status('profiling');resources=profile()
        screen=[('screen',c,t,k,0) for c in contexts() for t in range(2 if c[0]=='housing' else 3) for k in range(48)]
        batches('screen',screen,resources)
        promotions={};tasks=[]
        for c in contexts():
            for t in range(2 if c[0]=='housing' else 3):
                rows=[json.loads(p.read_text()) for p in (RUN/'screen').glob(f'{key(c)}_t{t}_*.json')];assert len(rows)==48
                choices=sorted(set(range(6))|{r['candidate'] for r in sorted(rows,key=lambda r:(r['validation_mse'],r['candidate']))[:6]})
                promotions[f'{key(c)}_t{t}']=choices
                tasks += [('final',c,t,k,s) for k in choices for s in [0,1]]
        atomic_json(RUN/'promotions.json',promotions);batches('final',tasks,resources)
        selections={}
        for c in contexts():
            choices=[]
            for t in range(2 if c[0]=='housing' else 3):
                scores=[]
                for k in promotions[f'{key(c)}_t{t}']:
                    rows=[json.loads((RUN/'final'/f'{key(c)}_t{t}_c{k}_s{s}.json').read_text()) for s in [0,1]]
                    scores.append((float(np.mean([r['validation_mse'] for r in rows])),k,rows))
                score,k,rows=min(scores,key=lambda x:(x[0],x[1]))
                choices.append(dict(target=t,candidate=k,config=GRID[k],validation_mse=score,
                                    stopping_updates=[r['diagnostics']['selected_updates'] for r in rows]))
            selections[key(c)]=choices
        protocol=json.loads((RUN/'protocol.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items())
        atomic_json(RUN/'selections_frozen.json',dict(selections=selections,frozen_unix=time.time(),protocol_sha256=hashlib.sha256((RUN/'protocol.json').read_bytes()).hexdigest(),coefficient_evaluation_performed=False))
        status('complete',components=66,coefficient_evaluation_performed=False)
    except BaseException as error:status('failed',error=repr(error));raise


if __name__=='__main__':main()
