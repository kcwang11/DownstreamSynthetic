import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from Simulations.nhanes_design.context import atomic_json
from Simulations.nn_component_tuning.model import Network,project
from Simulations.nn_tuning_pilot.run import GRID
from Simulations.nn_tuned_extension import run as evaluator

ROOT=Path(__file__).parent;RUN=ROOT/'run_v1';SIM=ROOT.parent;PILOT=SIM/'nn_tuning_pilot/run_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixed_fit(z,y,config,random_seed):
    # All optimization choices, including duration, are frozen before evaluation.
    location=float(y.mean()) if config['standardize_target'] else 0.
    scale=max(float(y.std()),1e-6) if config['standardize_target'] else 1.
    with torch.random.fork_rng():
        torch.manual_seed(random_seed);net=Network(z.shape[1],config)
    project(net,config,scale)
    x=torch.tensor(z,dtype=torch.float32);target=torch.tensor(y,dtype=torch.float32)
    optimizer=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rng=torch.Generator().manual_seed(random_seed)
    for _ in range(config['frozen_updates']):
        ix=torch.randint(len(x),(min(512,len(x)),),generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss=(((net(x[ix])*scale+location).clamp(-40,40)-target[ix])/scale).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite frozen-fit loss')
        loss.backward();optimizer.step();project(net,config,scale)
    layers=[layer for layer in net.layers if isinstance(layer,torch.nn.Linear)]
    norms=[float(torch.linalg.vector_norm(layer.weight.detach().double(),ord=2 if i==0 else 1,dim=1).max()) for i,layer in enumerate(layers)]
    bound=scale*float(np.prod(norms))
    if config['lipschitz_cap'] is not None:assert bound<=config['lipschitz_cap']*(1+1e-5)
    return net.eval(),dict(target_location=location,target_scale=scale,selected_updates=config['frozen_updates'],
                           refit_n=len(z),early_stopping_in_evaluation=False,lipschitz_upper_bound=bound,
                           global_optimization_gap_certified=False)


def prepare():
    RUN.mkdir(exist_ok=True)
    rows=[json.loads(p.read_text()) for p in sorted((PILOT/'final').glob('*.json'))]
    promotions=json.loads((PILOT/'promotions.json').read_text());global_choices={}
    for group,candidates in promotions.items():
        scores=[]
        for candidate in candidates:
            rr=[r for r in rows if f"{r['context'][0]}_o{r['context'][2]}_t{r['target']}"==group and r['candidate']==candidate]
            assert len(rr)==(6 if group.startswith('housing') else 2)
            scores.append((float(np.mean([r['validation_mse'] for r in rr])),candidate,rr))
        score,candidate,rr=min(scores,key=lambda x:(x[0],x[1]))
        config=dict(GRID[candidate],frozen_updates=int(np.median([r['diagnostics']['selected_updates'] for r in rr])))
        global_choices[group]=dict(candidate=candidate,config=config,validation_mse=score)
    source=list(ROOT.glob('*.py'))+[SIM/'nn_tuned_extension/run.py',SIM/'nn_component_tuning/model.py',
                                    PILOT/'promotions.json',PILOT/'selections_frozen.json']
    source+=sorted((PILOT/'final').glob('*.json'))
    protocol=dict(observed_only=True,n=[500,2000,8000],replications=30,m='n,5n,20n',cells=810,
                  global_choices=global_choices,
                  selection='One specification per dataset/outcome/target, chosen by pooled pilot outer-validation MSE; housing pools3 pilot replicates and2 splits, NHANES pools2 splits. Duration is median selected pilot stopping update. No coefficient results used.',
                  deployment='Identical architecture, bounds, regularization, learning rate and update count across every n,m,replicate and fold. Fit weights and fit-only target location/scale anew; no evaluation-time early stopping or hyperparameter selection.',
                  reuse='Original observed releases, folds, targets and baseline comparisons; no generator retraining or new W1 calculation.',
                  limitations='Pilot data come from the same fixed source dataset; shared frozen choices do not establish population generalization or all theorem assumptions. Prior per-replicate-NN results retained separately.',
                  source_sha256={str(p):sha(p) for p in source})
    p=RUN/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Frozen specification changed'
    else:atomic_json(p,protocol)
    selections={}
    for c in evaluator.contexts():
        selections[evaluator.key(c)]=[dict(target=t,**global_choices[f'{c[0]}_o{c[2]}_t{t}'])
                                      for t in range(2 if c[0]=='housing' else 3)]
    # Repeated keys are an adapter for the existing evaluator. Configurations
    # are identical across housing replicates, verified explicitly here.
    for rep in range(30):assert selections[f'housing_r{rep}_o0']==selections['housing_r0_o0']
    p=RUN/'selections_frozen.json';record=dict(selections=selections,protocol_sha256=sha(RUN/'protocol.json'))
    if p.exists():assert json.loads(p.read_text())==record
    else:atomic_json(p,record)


def initialize(threads):
    evaluator.initialize(threads)
    # Reuse the verified original-release reader/coefficient calculation with
    # only its output path and regression fitter changed.
    evaluator.RUN=RUN;evaluator.fit_fold=fixed_fit


def evaluate(args):return evaluator.evaluate(args)


def status(stage,**values):atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**values))


def main():
    prepare()
    resources=json.loads((SIM/'nn_tuned_extension/run_v1/resources.json').read_text())['chosen']
    atomic_json(RUN/'resources.json',dict(chosen=resources,initial_cpu_percent=psutil.cpu_percent(interval=1),
                                        initial_available_ram=psutil.virtual_memory().available,
                                        rationale='Reuse conservative maximum-NN and DDPM resource measurements; check current headroom at each submission.'))
    tasks=[args for _,args in evaluator.evaluation_tasks() if not (RUN/'cells'/f'{evaluator.cell_key(args)}.json').exists()]
    remaining=iter(tasks);active={};exhausted=False
    try:
        status('evaluation',total=810,completed=810-len(tasks))
        with concurrent.futures.ProcessPoolExecutor(max_workers=resources['workers'],initializer=initialize,initargs=(resources['threads'],)) as pool:
            while active or not exhausted:
                load=psutil.cpu_percent(interval=.2);cores=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))
                slots=min(resources['workers']-len(active),cores//resources['threads'],math.floor(.7*psutil.virtual_memory().available/resources['per_job_bytes']))
                for _ in range(max(0,slots)):
                    try:args=next(remaining)
                    except StopIteration:exhausted=True;break
                    active[pool.submit(evaluate,args)]=args
                if active:
                    done,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
                    for f in done:f.result();del active[f]
                    status('evaluation',completed=len(list((RUN/'cells').glob('*.json'))),total=810,active_fits=len(active))
                elif not exhausted:time.sleep(2)
        initialize(1);evaluator.report();status('complete',cells=810)
    except BaseException as error:status('failed',error=repr(error));raise


if __name__=='__main__':main()
