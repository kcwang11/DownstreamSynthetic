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
from Simulations.nhanes_design.context import atomic_json,seed
from Simulations.nn_component_tuning.run import data,key,contexts
from Simulations.nn_tuned_extension import run as evaluator
from Simulations.checkpoint_study.data import ordinary_configs
from .model import fit,fit_fold

ROOT=Path(__file__).parent;RUN=ROOT/'run_v1';SIM=ROOT.parent
PILOTS=[('housing',r,0) for r in [0,1,2]]+[('nhanes',0,o) for o in [0,1]]
GRID=[dict(intervals=k,multiplier=c) for k in [2,4,8] for c in [.5,1.,2.,4.]]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def group(c,t):return f'{c[0]}_o{c[2]}_t{t}'


def prepare():
    RUN.mkdir(exist_ok=True)
    paths=list(ROOT.glob('*.py'))+[SIM/'nn_tuned_extension/run.py',SIM/'nhanes_design/models.py',
             SIM/'real_data/constrained.py',SIM/'real_data/results/nn_remedy_v2_corrected/protocol.json']
    protocol=dict(grid=GRID,pilot_contexts=PILOTS,tuning_fits=288,evaluation_cells=810,observed_only=True,
                  selection='Independent per-target prediction MSE on two3000/1000 development splits. Housing pools3 pilot replicates. Base slope bounds use outer training records only. Freeze winning resolution/multiplier and median absolute slope vector across pilot training splits before evaluation.',
                  deployment='Same resolution, absolute slope bounds, ridge and amplitude bound across all n,m,replicates,folds. No evaluation-time tuning. Original releases/folds/targets/baselines reused.',
                  family='Housing full3D tensor linear hats; NHANES continuous main/pair hats and categorical contrasts. NHANES restriction is not a universal18D approximation class.',
                  solver='Constrained convex ridge least squares; normalized ridge1e-6; ADMM residual balancing,10000 iterations max,1e-5 residual tolerances. Reject uncertified fits; no silent fallback.',
                  source_sha256={str(p):sha(p) for p in paths})
    path=RUN/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:atomic_json(path,protocol)


def initialize(threads=1):
    evaluator.initialize(threads);evaluator.RUN=RUN;evaluator.fit_fold=fit_fold


def base_bounds(c,split):
    path=RUN/'bounds'/f'{key(c)}_s{split}.json'
    if path.exists():return json.loads(path.read_text())['bounds']
    outer,_=data(c,split)
    if c[0]=='housing':
        from Simulations.real_data.constrained import estimate_owner_smoothness_bounds
        from Simulations.real_data.data import TabularSample
        from Simulations.real_data.nuisance import PRIMARY_NUISANCE_SETTINGS
        b=estimate_owner_smoothness_bounds(TabularSample.from_matrix_xy_z(outer),PRIMARY_NUISANCE_SETTINGS,seed(1800,split))
        bounds=[b.x.tolist(),b.y.tolist()]
    else:
        from Simulations.nhanes_design.models import smoothness_bounds
        bounds,_=smoothness_bounds(outer,ordinary_configs(dict(dataset=c[0],experiment='observed',outcome=c[2])),seed(1801,split))
        bounds=bounds.tolist()
    atomic_json(path,dict(bounds=bounds));return bounds


def tune(args):
    c,target,candidate,split=args;path=RUN/'tuning'/f'{key(c)}_t{target}_c{candidate}_s{split}.json'
    if path.exists():return
    outer,valid=data(c,split);targets=2 if c[0]=='housing' else 3
    vector=(np.asarray(base_bounds(c,split)[target])*GRID[candidate]['multiplier']).tolist()
    config=dict(dataset=c[0],intervals=GRID[candidate]['intervals'],bounds=vector)
    try:
        model=fit(outer[:,targets:],outer[:,target],config)
        score=float(np.mean((model.predict(valid[:,targets:])-valid[:,target])**2));error=None
    except ValueError as exc:score=None;error=str(exc)
    atomic_json(path,dict(context=c,target=target,candidate=candidate,split=split,validation_mse=score,solver_error=error))


def freeze():
    rows=[json.loads(p.read_text()) for p in (RUN/'tuning').glob('*.json')];assert len(rows)==288
    choices={}
    for g in sorted(set(group(r['context'],r['target']) for r in rows)):
        relevant=[r for r in rows if group(r['context'],r['target'])==g];scores=[]
        for candidate in range(12):
            rr=[r for r in relevant if r['candidate']==candidate]
            if all(r['validation_mse'] is not None for r in rr):scores.append((float(np.mean([r['validation_mse'] for r in rr])),candidate,rr))
        if not scores:raise RuntimeError(f'No fully certified spline candidate for {g}')
        score,candidate,rr=min(scores,key=lambda x:(x[0],x[1]))
        vectors=[np.asarray(base_bounds(r['context'],r['split'])[r['target']])*GRID[candidate]['multiplier'] for r in rr]
        choices[g]=dict(candidate=candidate,validation_mse=score,config=dict(dataset=rr[0]['context'][0],intervals=GRID[candidate]['intervals'],bounds=np.median(vectors,axis=0).tolist()))
    selections={key(c):[choices[group(c,t)] for t in range(2 if c[0]=='housing' else 3)] for c in contexts()}
    atomic_json(RUN/'selections_frozen.json',dict(selections=selections,global_choices=choices,protocol_sha256=sha(RUN/'protocol.json'),frozen_unix=time.time()))


def probe(dataset):
    initialize(1);c=('housing',0,0) if dataset=='housing' else ('nhanes',0,0)
    outer,_=data(c,0);targets=2 if dataset=='housing' else 3
    matrix=outer[np.random.default_rng(1800).integers(len(outer),size=160000)]
    model=fit(matrix[:,targets:],matrix[:,0],dict(dataset=dataset,intervals=8,bounds=[32.]*(3 if dataset=='housing' else 4)),max_iterations=100,certify=False)
    assert np.isfinite(model.predict(matrix[:,targets:])).all()


def profile():
    records=[]
    for dataset in ['housing','nhanes']:
        with (RUN/f'profile_{dataset}.stdout.log').open('w') as out,(RUN/f'profile_{dataset}.stderr.log').open('w') as err:
            start=time.time();child=subprocess.Popen([sys.executable,'-m','Simulations.spline_frozen_extension.launch','probe',dataset],stdout=out,stderr=err)
            p=psutil.Process(child.pid);peak=0;cpu=0.
            while child.poll() is None:
                try:peak=max(peak,sum(x.memory_info().rss for x in [p]+p.children(recursive=True)));cpu=max(cpu,p.cpu_percent(interval=.1))
                except psutil.Error:pass
                time.sleep(.05)
            if child.returncode:raise RuntimeError(f'Spline profile failed: {dataset}')
        records.append(dict(dataset=dataset,peak_rss_bytes=peak,peak_cpu_percent=cpu,seconds=time.time()-start))
    # Include the separately measured saved-DDPM replay maximum as well.
    replay=json.loads((SIM/'nn_frozen_extension/run_v1/runtime_probe.json').read_text())['peak_tree_rss_bytes']
    budget=math.ceil(1.5*(max([r['peak_rss_bytes'] for r in records]+[replay])+256*2**20))
    workers=min(12,math.floor(.75*(psutil.cpu_count(logical=False) or 1)),math.floor(.7*psutil.virtual_memory().available/budget))
    if workers<1:raise RuntimeError('Insufficient spline headroom')
    resource=dict(workers=workers,threads=1,per_job_bytes=budget,measurements=records);atomic_json(RUN/'resources.json',resource);return resource


def status(stage,**v):atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**v))


def dispatch(task):
    kind,args=task
    return tune(args) if kind=='tune' else evaluator.evaluate(args)


def schedule(stage,tasks,r):
    remaining=iter(tasks);active={};exhausted=False;done_count=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=r['workers'],initializer=initialize,initargs=(1,)) as pool:
        while active or not exhausted:
            load=psutil.cpu_percent(interval=.2);cores=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))
            slots=min(r['workers']-len(active),cores,math.floor(.7*psutil.virtual_memory().available/r['per_job_bytes']))
            for _ in range(max(0,slots)):
                try:args=next(remaining)
                except StopIteration:exhausted=True;break
                active[pool.submit(dispatch,args)]=args
            if active:
                completed,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in completed:f.result();del active[f];done_count+=1
                status(stage,completed=done_count,total=len(tasks),active_fits=len(active))
            elif not exhausted:time.sleep(2)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='probe':probe(sys.argv[2]);return
    prepare()
    initialize(1)
    try:
        status('profiling');r=profile()
        if not (RUN/'selections_frozen.json').exists():
            for c in PILOTS:
                for s in [0,1]:base_bounds(c,s)
            tasks=[('tune',(c,t,k,s)) for c in PILOTS for t in range(2 if c[0]=='housing' else 3) for k in range(12) for s in [0,1]]
            schedule('pilot_tuning',tasks,r);freeze()
        tasks=[('eval',args) for _,args in evaluator.evaluation_tasks() if not (RUN/'cells'/f'{evaluator.cell_key(args)}.json').exists()]
        schedule('evaluation',tasks,r);initialize(1);evaluator.report();status('complete',cells=810)
    except BaseException as exc:status('failed',error=repr(exc));raise


if __name__=='__main__':main()
