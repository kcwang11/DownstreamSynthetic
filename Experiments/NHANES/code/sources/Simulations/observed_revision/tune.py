"""Development-only duration and regularization study for the observed NHANES DDPM."""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from Simulations.nhanes_design import context as nc
from Simulations.nhanes_design.models import Denoiser, DDPM
from Simulations.real_data.tune_observed_ddpm import RegularizedDenoiser
from Simulations.real_data.ddpm_memorization import epsilon_losses
from Simulations.real_data.published_copying import partition, reference_score, verify_reference
from Simulations.real_data.observed_memorization_w1 import exact_w1, write_csv

ROOT = Path(__file__).parent
RUN = ROOT/'run_v1'
CHECKPOINTS = [500,1000,2000,4000,8000,12000,20000]
CONFIGS = [dict(name='duration_only',width=128,dropout=0.,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='decay_1e4',width=128,dropout=0.,weight_decay=.0001,optimizer='AdamW',lr=.002,horizon=20000),
           dict(name='decay_1e3',width=128,dropout=0.,weight_decay=.001,optimizer='AdamW',lr=.002,horizon=20000),
           dict(name='dropout_005',width=128,dropout=.05,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='width64',width=64,dropout=0.,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='width64_decay',width=64,dropout=0.,weight_decay=.001,optimizer='AdamW',lr=.002,horizon=20000),
           dict(name='dropout_0075',width=128,dropout=.075,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='dropout_010',width=128,dropout=.1,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='dropout_015',width=128,dropout=.15,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='dropout_005_long',width=128,dropout=.05,weight_decay=0.,optimizer='Adam',lr=.002,horizon=40000,checkpoints=CHECKPOINTS+[30000,40000]),
           dict(name='dropout_010_long',width=128,dropout=.1,weight_decay=0.,optimizer='Adam',lr=.002,horizon=40000,checkpoints=CHECKPOINTS+[30000,40000]),
           dict(name='dropout_015_long',width=128,dropout=.15,weight_decay=0.,optimizer='Adam',lr=.002,horizon=40000,checkpoints=CHECKPOINTS+[30000,40000]),
           dict(name='width256_dropout015',width=256,dropout=.15,weight_decay=0.,optimizer='Adam',lr=.002,horizon=20000),
           dict(name='dropout_0175_long',width=128,dropout=.175,weight_decay=0.,optimizer='Adam',lr=.002,horizon=40000,checkpoints=CHECKPOINTS+[30000,40000])]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed(*args):return nc.seed(2100,*args)


def initialize():
    torch.set_num_threads(1)
    global LIMITS
    LIMITS=threadpool_limits(limits=1)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    verify_reference()
    data=nc.load_data()
    ids={k:set(data[k].tolist()) for k in ('construction','holdout','pool')}
    assert all(not ids[a]&ids[b] for a,b in [('construction','holdout'),('construction','pool'),('pool','holdout')])
    protocol=dict(scope='Observed Housing and NHANES only; target beta_hat_real; all five existing analysis methods',
                  affected_groups='NHANES HDL/SBP, n500/n2000; original Housing and NHANES n8000 retained',
                  development='Three seeded partitions of construction reserve only; n fit, 1000 validation, 1000 independent C_T reference. No pool or reporting-holdout record enters selection.',
                  checkpoints=CHECKPOINTS,candidates=CONFIGS,
                  schedule='Candidate cosine horizon20000, or40000 for explicitly extended regularized fits; final fits use the frozen stopping update and the SAME candidate horizon, not a shortened cosine horizon.',
                  stages='Duration-only first. Additional mild regularization candidates evaluated if duration-only leaves a substantial copying-direction signal. Candidate curves and selection tradeoffs retained.',
                  selection='See selection_policy.json and selection_priority_amendment.json: user prioritized copying reduction with modest MSE cost; stated practical10% validation-MSE limit. Published C_T itself is unchanged. No invented C_T p-value or published acceptable-gap claim.',
                  development_loss='All200 timesteps, two Gaussian noise draws per validation/training row; same evaluation seeds at all checkpoints',
                  development_generation='4000 per checkpoint, two disjoint2000-record C_T blocks; W1 uniform empirical500 per side over3 paired draws',
                  published_ct='Unmodified authors code; train-standardized Euclidean geometry; training-only kmeans starting5; tau20/m',
                  categorical_matching='Exact; tolerances only for noncategorical data, unchanged recording-precision convention',
                  final='30 paired replications per group, release sizes n/5n/20n; ordinary, conditional, calibrated, frozen spline and frozen neural regression; final diagnostics use same protocol as originals',
                  final_holdout_history='Reporting holdout was examined in prior diagnostics; this revision uses construction-only tuning and does not describe the reporting holdout as never previously inspected.',
                  cohort_sha256=sha(nc.ROOT/'cohort.npz'),original_selection_sha256=sha(nc.RUN/'selections_frozen.json'),
                  torch_version=torch.__version__,numpy_version=np.__version__)
    p=RUN/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:nc.atomic_json(p,protocol)
    return protocol


def development(outcome,n,split):
    data=nc.load_data();order=np.random.default_rng(seed(1,split)).permutation(data['construction'])
    indices=[order[:n],order[n:n+1000],order[n+1000:n+2000]]
    assert list(map(len,indices))==[n,1000,1000]
    return [nc.values(data,i,outcome) for i in indices],dict(training_indices=indices[0].tolist(),validation_indices=indices[1].tolist(),ct_reference_indices=indices[2].tolist())


def new_model(dimension,config,random_seed):
    with torch.random.fork_rng():
        torch.manual_seed(random_seed)
        net=(Denoiser(dimension,config['width']) if config['dropout']==0 else
             RegularizedDenoiser(dimension,config['width'],config['dropout']))
    return net


def fit_checkpoints(train,config,random_seed,checkpoints,callback=None):
    location=train.mean(0);scale=np.where(train.std(0)>1e-8,train.std(0),1.)
    data=torch.tensor((train-location)/scale,dtype=torch.float32)
    net=new_model(train.shape[1],config,random_seed)
    opt=(torch.optim.Adam if config['optimizer']=='Adam' else torch.optim.AdamW)(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    betas=torch.linspace(1e-4,.02,200);bars=torch.cumprod(1-betas,0)
    rng=torch.Generator().manual_seed(random_seed)
    groups=json.loads((nc.ROOT/'cohort_manifest.json').read_text())['categorical_z_groups']
    # Dropout has its own deterministic global stream, isolated from callers.
    with torch.random.fork_rng():
        torch.manual_seed(seed(random_seed,90))
        for update in range(1,max(checkpoints)+1):
            net.train();batch=data[torch.randint(len(data),(512,),generator=rng)]
            t=torch.randint(200,(512,),generator=rng);noise=torch.randn(batch.shape,generator=rng)
            noisy=bars[t,None].sqrt()*batch+(1-bars[t,None]).sqrt()*noise
            opt.zero_grad(set_to_none=True);loss=(net(noisy,t)-noise).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.param_groups[0]['lr']=config['lr']*.5*(1+math.cos(math.pi*(update-1)/max(config['horizon']-1,1)))
            opt.step()
            if update in checkpoints:
                generator=DDPM(net.eval(),location,scale,betas,bars,groups)
                if callback is not None:callback(update,generator)
    return DDPM(net.eval(),location,scale,betas,bars,groups)


def task(args):
    outcome,n,split,candidate=args;config=CONFIGS[candidate]
    folder=RUN/'development'/f'o{outcome}_n{n}_s{split}_c{candidate}'
    folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'complete.json'
    if complete.exists():return json.loads(complete.read_text())
    (train,valid,p),indices=development(outcome,n,split)
    nc.atomic_json(folder/'split.json',indices)
    loc=train.mean(0);scale=np.where(train.std(0)>1e-8,train.std(0),1.)
    a,b=(train-loc)/scale,(p-loc)/scale
    km,tl,pl,history=partition(a,b,seed(2,n,split))
    def evaluate(update,generator):
        path=folder/f'u{update}.json'
        if path.exists():return
        start=time.time()
        losses=[];se=[]
        for i,x in enumerate((train,valid)):
            values=epsilon_losses(generator.net,x,loc,scale,generator.bars,draws=2,seed=seed(3,outcome,n,split,i))
            per_row=values.astype(float).mean((0,1));losses.append(float(per_row.mean()));se.append(float(per_row.std(ddof=1)/np.sqrt(len(per_row))))
        q=generator.generate(4000,seed(4,outcome,n,split))
        clean=(q-loc)/scale
        ct=[reference_score(a,b,part,tl,pl,km.predict(part))['ct'] for part in np.split(clean,2)]
        wt=[];wv=[]
        for draw in range(3):
            rng=np.random.default_rng(seed(5,outcome,n,split,draw))
            qi=q[rng.choice(len(q),500,replace=False)]
            wt.append(exact_w1(train[rng.choice(len(train),500,replace=False)],qi,'nhanes'))
            wv.append(exact_w1(valid[rng.choice(len(valid),500,replace=False)],qi,'nhanes'))
        nc.save(folder/f'u{update}.joblib',copy.deepcopy(generator))
        nc.atomic_json(path,dict(outcome=outcome,n=n,split=split,candidate=candidate,updates=update,
                                train_mse=losses[0],validation_mse=losses[1],validation_row_se=se[1],
                                relative_gap_percent=100*(losses[1]/losses[0]-1),
                                train_w1=float(np.mean(wt)),validation_w1=float(np.mean(wv)),
                                ct_mean=float(np.mean(ct)),ct_draws=ct,cells=km.n_clusters,
                                model_sha256=sha(folder/f'u{update}.joblib'),seconds=time.time()-start))
    start=time.time()
    fit_checkpoints(train,config,seed(6,outcome,n,split),config.get('checkpoints',CHECKPOINTS),evaluate)
    result=dict(outcome=outcome,n=n,split=split,candidate=candidate,seconds=time.time()-start)
    nc.atomic_json(complete,result);return result


def summarize():
    rows=[json.loads(p.read_text()) for p in (RUN/'development').glob('*/u*.json')]
    if not rows:return
    rows.sort(key=lambda r:(r['outcome'],r['n'],r['candidate'],r['updates'],r['split']))
    write_csv(RUN/'development.csv',rows)
    result=[]
    keys=sorted({(r['outcome'],r['n'],r['candidate'],r['updates']) for r in rows})
    for outcome,n,c,u in keys:
        g=[r for r in rows if (r['outcome'],r['n'],r['candidate'],r['updates'])==(outcome,n,c,u)]
        if len(g)!=3:continue
        row=dict(outcome=outcome,n=n,candidate=c,updates=u,splits=3)
        for k in ['train_mse','validation_mse','relative_gap_percent','train_w1','validation_w1','ct_mean']:
            x=np.array([r[k] for r in g]);row[k]=float(x.mean());row[k+'_split_se']=float(x.std(ddof=1)/np.sqrt(3))
        result.append(row)
    if result:write_csv(RUN/'development_summary.csv',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidates',nargs='+',type=int,default=[0]);parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--summary-only',action='store_true');args=parser.parse_args()
    prepare()
    if args.summary_only:summarize();return
    tasks=[(o,n,s,c) for c in args.candidates for o in range(2) for n in [500,2000] for s in range(3)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        futures={pool.submit(task,t):t for t in tasks}
        for f in concurrent.futures.as_completed(futures):
            print(json.dumps(f.result()),flush=True);summarize()
    nc.atomic_json(RUN/'development_stage_complete.json',dict(candidates=args.candidates,task_count=len(tasks)))


if __name__=='__main__':main()
