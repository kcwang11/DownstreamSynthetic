import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import joblib
import numpy as np
import psutil
from sklearn.model_selection import KFold
from Simulations.nhanes_design.context import atomic_json,seed
from Simulations.nn_tuning_pilot.run import GRID,group
from Simulations.nn_component_tuning.run import contexts,data,initialize,key
from Simulations.nn_component_tuning.model import fit,predict
from .deploy import fit_fold

ROOT=Path(__file__).parent;RUN=ROOT/'run_v1';SIM=ROOT.parent
PILOT=SIM/'nn_tuning_pilot/run_v1';HOUSING=SIM/'real_data/results';NHANES=SIM/'nhanes_design/run_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    RUN.mkdir(exist_ok=True)
    paths=list(ROOT.glob('*.py'))+[PILOT/'promotions.json',PILOT/'selections_frozen.json',
            SIM/'nn_component_tuning/model.py',SIM/'nn_component_tuning/run.py',SIM/'nn_tuning_pilot/run.py',
            HOUSING/'nn_remedy_v2_corrected/protocol.json',NHANES.parent/'cohort.npz']
    protocol=dict(observed_only=True,n=[500,2000,8000],replications=30,m='n,5n,20n',coefficient_cells=810,
                  grids=json.loads((PILOT/'promotions.json').read_text()),
                  tuning='Pilot finalist configurations only. Independent X/Y or X1/X2/Y prediction MSE, two outer splits. Reuse exact matching pilot finalists. All66 components freeze before coefficient evaluation.',
                  stopping='Within each outer cross-fitting training fold, fit80% and early-stop on20%; then refit the entire training fold for that selected number of updates. No held-out cross-fitting outcomes used for stopping.',
                  releases='Housing: exact cached original releases, verify hash. NHANES: replay original saved CPU DDPM and release seed. Same outer folds, targets and baseline estimates.',
                  no_generator_retraining=True,no_new_fidelity_evaluation=True,coefficient_error_not_tuning_objective=True,
                  caveat='Practical finite-grid NN; neither asymptotic approximation conditions nor global optimization error certified.',
                  source_sha256={str(p):sha(p) for p in paths})
    path=RUN/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(protocol)),'Extension source changed'
    else:atomic_json(path,protocol)


def tuning_tasks():
    promotions=json.loads((PILOT/'promotions.json').read_text())
    return [('tune',(c,t,k,s)) for c in contexts() for t in range(2 if c[0]=='housing' else 3)
            for k in promotions[group(c,t)] for s in [0,1]]


def tune(args):
    c,target,candidate,split=args;name=f'{key(c)}_t{target}_c{candidate}_s{split}.json';path=RUN/'tuning'/name
    if path.exists():return
    previous=PILOT/'final'/name
    if previous.exists():
        row=json.loads(previous.read_text());row.update(reused_from=str(previous),reused_sha256=sha(previous));atomic_json(path,row);return
    outer,valid=data(c,split);targets=2 if c[0]=='housing' else 3
    net,d=fit(outer[:2400,targets:],outer[:2400,target],outer[2400:,targets:],outer[2400:,target],GRID[candidate],seed(1410,split,target))
    atomic_json(path,dict(context=c,target=target,candidate=candidate,split=split,
                          validation_mse=float(np.mean((predict(net,valid[:,targets:],d)-valid[:,target])**2)),diagnostics=d))


def freeze():
    promotions=json.loads((PILOT/'promotions.json').read_text());selections={}
    for c in contexts():
        selections[key(c)]=[]
        for target in range(2 if c[0]=='housing' else 3):
            scores=[]
            for candidate in promotions[group(c,target)]:
                rr=[json.loads((RUN/'tuning'/f'{key(c)}_t{target}_c{candidate}_s{s}.json').read_text()) for s in [0,1]]
                scores.append((float(np.mean([r['validation_mse'] for r in rr])),candidate))
            score,candidate=min(scores)
            selections[key(c)].append(dict(target=target,candidate=candidate,config=GRID[candidate],validation_mse=score))
    atomic_json(RUN/'selections_frozen.json',dict(selections=selections,protocol_sha256=sha(RUN/'protocol.json'),frozen_unix=time.time()))


def evaluation_tasks():
    return [('eval',(dataset,outcome,n,rep,m)) for dataset in ['housing','nhanes']
            for outcome in ([0] if dataset=='housing' else [0,1]) for n in [500,2000,8000]
            for rep in range(30) for m in [n,5*n,20*n]]


def cell_key(args):
    dataset,outcome,n,rep,m=args;return f'{dataset}_o{outcome}_n{n}_r{rep}_m{m}'


def evaluate(args):
    dataset,outcome,n,rep,m=args;name=cell_key(args);path=RUN/'cells'/f'{name}.json'
    if path.exists():return
    frozen=json.loads((RUN/'selections_frozen.json').read_text());assert frozen['protocol_sha256']==sha(RUN/'protocol.json')
    c=(dataset,rep if dataset=='housing' else 0,outcome)
    configs=[row['config'] for row in frozen['selections'][key(c)]]
    if dataset=='housing':
        old=HOUSING/'nn_remedy_v2_corrected/cells'/f'observed_n{n}_r{rep}_m{m}.json';row=json.loads(old.read_text())
        matrix=np.load(HOUSING/'nn_remedy_v1/releases'/f'observed_n{n}_r{rep}_m{m}.npz')['matrix']
        assert hashlib.sha256(matrix.tobytes()).hexdigest()==row['base_sample_sha256']
        source=json.loads((HOUSING/'paired_calibration_old_grid/cells'/f'observed_ddpm_n{n}_rep{rep}_m{m}.json').read_text())
        fold_seed=int(source['ordinary_analysis_seed']);target_beta=[row['target_beta']];baseline=row['baseline'];baseline['previous_nn']=row['estimate'];targets=2
    else:
        folder=NHANES/'cases'/f'observed_{outcome}_n{n}_r{rep}'
        row=json.loads((folder/f'm{m}.json').read_text());generator=joblib.load(folder/'joint.joblib')
        matrix=generator.generate(m,seed(310,rep,n,m,outcome));del generator
        fold_seed=seed(311,rep,n,m);target_beta=row['target_beta'];baseline=dict(row['estimates']);targets=3
        previous=json.loads((NHANES.parent/'run_nn_v1/cases'/folder.name/f'm{m}.json').read_text());baseline['previous_nn']=previous['estimate']
    prediction=np.empty((len(matrix),targets));diagnostics=[]
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for target in range(targets):
            model,d=fit_fold(matrix[a,targets:],matrix[a,target],configs[target],seed(1510,fold_seed,fold,target))
            prediction[b,target]=predict(model,matrix[b,targets:],d);diagnostics.append(dict(fold=fold,target=target,**d))
    residual=matrix[:,:targets]-prediction;x=residual[:,:targets-1];gram=x.T@x/len(x);eigen=np.linalg.eigvalsh(gram)
    if eigen[0]<=1e-9 or eigen[-1]/eigen[0]>1e10:raise ValueError('Ill-conditioned residual predictors')
    beta=np.linalg.solve(gram,x.T@residual[:,-1]/len(x))
    atomic_json(path,dict(dataset=dataset,outcome=outcome,n=n,replication=rep,m=m,estimate=beta.tolist(),target_beta=target_beta,
                          baseline=baseline,diagnostics=diagnostics,selection_sha256=sha(RUN/'selections_frozen.json'),
                          gram_min_eigenvalue=float(eigen[0]),release_sha256=hashlib.sha256(matrix.tobytes()).hexdigest()))


def dispatch(task):
    kind,args=task
    return tune(args) if kind=='tune' else evaluate(args)


def status(stage,**data):atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**data))


def schedule(stage,tasks,r):
    todo=iter(tasks);active={};exhausted=False;done_count=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=r['workers'],initializer=initialize,initargs=(r['threads'],)) as pool:
        while not exhausted or active:
            load=psutil.cpu_percent(interval=.2);cores=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))
            slots=min(r['workers']-len(active),cores//r['threads'],math.floor(.7*psutil.virtual_memory().available/r['per_job_bytes']))
            for _ in range(max(0,slots)):
                try:args=next(todo)
                except StopIteration:exhausted=True;break
                active[pool.submit(dispatch,args)]=args
            if active:
                completed,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in completed:f.result();del active[f];done_count+=1
                status(stage,completed=done_count,total=len(tasks),active_fits=len(active))
            elif not exhausted:time.sleep(2)


def report():
    groups={};rows=[json.loads(p.read_text()) for p in (RUN/'cells').glob('*.json')];assert len(rows)==810
    for row in rows:
        error=np.array(row['estimate'])-np.array(row['target_beta']);assert np.isfinite(error).all()
        groups.setdefault((row['dataset'],row['outcome'],row['n'],row['m']),[]).append(float(np.mean(error**2)))
    summary=[dict(zip(['dataset','outcome','n','m'],k),replications=len(v),rmse=float(np.sqrt(np.mean(v)))) for k,v in sorted(groups.items())]
    assert all(r['replications']==30 for r in summary)
    with (RUN/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    p=json.loads((RUN/'protocol.json').read_text());assert all(sha(path)==h for path,h in p['source_sha256'].items())
    atomic_json(RUN/'report.json',dict(status='complete',cells=810,source_hashes_unchanged=True,no_generator_refits=True))


def main():
    prepare()
    try:
        # Reuse conservative measured maximum4x256 NN and original DDPM profiles.
        nn=json.loads((SIM/'nn_component_tuning/run_v1/resources.json').read_text())['chosen']
        ddpm=json.loads((NHANES/'scheduler.json').read_text())['chosen']
        resources=dict(threads=1,workers=min(6,nn['workers']),per_job_bytes=max(nn['per_job_bytes'],ddpm['per_job_bytes']))
        atomic_json(RUN/'resources.json',dict(chosen=resources,initial_cpu_percent=psutil.cpu_percent(interval=1),initial_available_ram=psutil.virtual_memory().available,
                      rationale='Recent maximum4x256 NN profile and original maximum-size DDPM profile conservatively cover this extension; headroom checked per submission.'))
        if not (RUN/'selections_frozen.json').exists():schedule('tuning',tuning_tasks(),resources);freeze()
        schedule('evaluation',evaluation_tasks(),resources);report();status('complete',cells=810)
    except BaseException as error:status('failed',error=repr(error));raise


if __name__=='__main__':main()
