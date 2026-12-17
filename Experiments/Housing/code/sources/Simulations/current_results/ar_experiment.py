"""All-n fully autoregressive Remedy 1, with m=20n only."""
from __future__ import annotations
import argparse
import concurrent.futures
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .full_autoregressive import FullAutoregressive,fit

ROOT=Path(__file__).resolve().parent
SIM=ROOT.parent
RUN=ROOT/'autoregressive_revision/run_v1'
GROUPS=[('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')]
CHECKPOINTS=[50,100,250,500,1000,2000,4000]
CONFIGS=[dict(name='original_standard',width=128,components=10,dropout=0.,minimum_scale=.025,weight_decay=.0001,rank=False),
         dict(name='original_rank',width=128,components=20,dropout=0.,minimum_scale=.025,weight_decay=.0001,rank=True),
         dict(name='regularized_standard',width=64,components=5,dropout=.2,minimum_scale=.05,weight_decay=.001,rank=False),
         dict(name='regularized_rank',width=64,components=5,dropout=.2,minimum_scale=.05,weight_decay=.001,rank=True),
         dict(name='small_standard',width=32,components=3,dropout=.3,minimum_scale=.1,weight_decay=.01,rank=False),
         dict(name='small_rank',width=32,components=3,dropout=.3,minimum_scale=.1,weight_decay=.01,rank=True)]
CONFIGS += [dict(name='narrow_standard',width=16,components=3,dropout=.4,minimum_scale=.1,weight_decay=.03,rank=False),
            dict(name='narrow_rank',width=16,components=3,dropout=.4,minimum_scale=.1,weight_decay=.03,rank=True),
            dict(name='smooth_standard',width=32,components=3,dropout=.5,minimum_scale=.2,weight_decay=.03,rank=False),
            dict(name='smooth_rank',width=32,components=3,dropout=.5,minimum_scale=.2,weight_decay=.03,rank=True)]
for c in CONFIGS:c.update(lr=.001,horizon=4000)
STAGES=[('Autoregressive development tuning',.40),('Freeze settings and review development results',.02),
        ('Fit 270 full autoregressive generators',.20),('Analyze 270 releases at m=20n',.20),
        ('New conditional memorization diagnostics',.13),('Audit, tables and appendix',.05)]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed(*parts):return int(np.random.SeedSequence([2026112247,*parts]).generate_state(1)[0]%(2**31-1))
def key(g,n,r):return f'g{g}_n{n}_r{r}'


def atomic(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)


def initialize():
    torch.set_num_threads(1)
    global LIMITS
    LIMITS=threadpool_limits(1)


def candidates(n):return range(10 if n==500 else 6)
def checkpoints(c):return CHECKPOINTS if c<6 else [50,100,250,500,1000]


def status(stage,done,total,start,initial=0,state='running'):
    rate=(time.time()-start)/(done-initial) if done>initial else None
    weight=STAGES[stage][1];fraction=done/max(1,total);overall=sum(w for _,w in STAGES[:stage])+weight*fraction
    atomic(RUN/'status.json',dict(state=state,stage=STAGES[stage][0],completed=done,total=total,
        percent=100*fraction,overall_percent=100*overall,eta_seconds=(total-done)*rate if rate else None,
        overall_eta_seconds=(1-overall)*total*rate/weight if rate else None,updated_unix=time.time()))


def batch(stage,tasks,fn,workers,completed_path):
    start=time.time();pending=[t for t in tasks if not completed_path(t).exists()];done=len(tasks)-len(pending);initial=done
    status(stage,done,len(tasks),start,initial)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        futures={pool.submit(fn,t):t for t in pending}
        for f in concurrent.futures.as_completed(futures):
            try:r=f.result()
            except Exception as exc:
                atomic(RUN/'failure.json',dict(stage=stage,task=futures[f],error=repr(exc)))
                status(stage,done,len(tasks),start,initial,'failed');raise
            done+=1;status(stage,done,len(tasks),start,initial)
            print(json.dumps(dict(stage=stage,completed=done,total=len(tasks),task=futures[f],seconds=r.get('seconds'))),flush=True)


def prepare():
    if (RUN/'development_amendment.json').exists():return read(RUN/'protocol.json')
    from . import conditional_retune as prior
    from .conditional_revision_diagnostics import real_records
    from Simulations.nhanes_design import context as nc
    from Simulations.real_data.data import load_california_housing_split
    RUN.mkdir(parents=True,exist_ok=True);before=RUN/'before';before.mkdir(exist_ok=True)
    for p in [SIM.parent/'current_working_draft.tex',ROOT/'run_v1/tables/main_results.csv',ROOT/'run_v1/tables/coefficient_raw.csv',
              ROOT/'run_v1/tables/housing_observed.tex',ROOT/'run_v1/tables/nhanes_observed.tex',ROOT/'run_v1/tables/conditional_memorization_observed.tex']:
        if not (before/p.name).exists():shutil.copy2(p,before/p.name)
    snapshot=RUN/'source_snapshot/ar_experiment_initial.py';snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():shutil.copy2(Path(__file__),snapshot)
    reserved=read(prior.RUN/'protocol.json')['reserved']
    full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z();nh=nc.load_data()
    sources={}
    for g,(dataset,outcome) in enumerate(GROUPS):
        for n in [500,2000,8000]:
            for s in range(3):
                ids=np.array(reserved['housing_development_indices'] if g==0 else reserved['nhanes_development_indices'])
                ids=np.random.default_rng(seed(1,s)).permutation(ids)
                fitting=min(n,3000);held=1000 if n<8000 else 500
                indices=[ids[:fitting],ids[fitting:fitting+held],ids[fitting+held:fitting+2*held]]
                values=[full[i] for i in indices] if g==0 else [nc.values(nh,i,int(outcome=='sbp')) for i in indices]
                p=RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz';p.parent.mkdir(exist_ok=True)
                if not p.exists():np.savez_compressed(p,train=values[0],valid=values[1],reference=values[2])
                atomic(p.with_suffix('.json'),dict(fitting_indices=indices[0].tolist(),validation_indices=indices[1].tolist(),ct_reference_indices=indices[2].tolist(),fitting_size=fitting))
                sources[str(p)]=sha(p)
            for rep in range(30):
                train,test,other,provenance=real_records(g,n,rep)
                p=RUN/'data'/f'final_{key(g,n,rep)}.npz'
                if not p.exists():np.savez_compressed(p,train=train,test=test,other=other)
                sources[str(p)]=sha(p)
    groups=read(nc.ROOT/'cohort_manifest.json')['categorical_z_groups']
    protocol=dict(scope='Observed Housing, NHANES HDL/SBP only; fully autoregressive generation of Z then all responses',
        n=[500,2000,8000],replications=30,m='20n only:10000,40000,160000',models=270,downstream_cells=270,
        families='Standard and training-only rank-transformed Gaussian-mixture autoregression, restoring earlier full-AR comparison; legal categorical-softmax factors for NHANES',
        factor_order='Housing:latitude,longitude,houseage,income,value. NHANES:categorical Z groups, four numeric Z coordinates, BMI,waist,outcome.',
        preprocessing='No HGB mean regressions or residualization in the generator. Original HGB downstream regressions and paired real targets retained.',
        configs=CONFIGS,checkpoints=CHECKPOINTS,groups=groups,data_sources=sources,
        development='Three partitions of fixed4000-record reserves. n500/2000: nfit,1000validation,1000independent CT reference. n8000:3000fit,500validation,500reference because reserve size is4000; selected architecture/update then refit on all8000. No final test or coefficient enters tuning.',
        selection='Within each rank-transform family, retain validation response-factor MSE within10% of best and native joint NLL within one descriptive split SE of best eligible. Pool families, retain full-record validation W1 within10% of best eligible, prefer nonnegative CT if available, then smallest absolute CT; treat scores within one descriptive split SE as comparable and select lower validation W1. These are documented tuning rules, not published acceptance thresholds. Overlapping splits give descriptive variation only.',
        first_diagnostic='Response-factor conditional-mean MSE in fitted standardized numeric coordinates; transformed coordinates for rank models. Native MSE/NLL levels are not compared across transform families. Full-record W1, published CT and recording-based matches are always in original experiment coordinates.',
        diagnostics='Four existing diagnostics; same ground distances, matched500 W1, unmodified authors CT on10x2000 records,20000 generated records per fitted model for recording-based tolerance lookup. Additional Z prediction loss/native likelihood saved separately.',
        reporting='Use the prior selection-excluded real reference records; no observed Z resampling; categorical groups exact, numeric recording tolerances unchanged; no claimed privacy guarantee.',
        source_sha256={str(p):sha(p) for p in [snapshot,ROOT/'full_autoregressive.py',ROOT/'autoregressive_z.py']},
        software=dict(python=sys.executable,torch=torch.__version__,numpy=np.__version__),
        old_work_preserved='Earlier comparisons and empirical-Z runs remain; new current outputs supersede every previous Remedy1 column.')
    path=RUN/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:atomic(path,protocol)
    return protocol


def dev_folder(t):g,n,s,c=t;return RUN/'development'/f'g{g}_n{n}_s{s}_c{c}'


def dev_task(t,early=False):
    from Simulations.real_data.published_copying import partition,reference_score
    from Simulations.real_data.observed_memorization_w1 import exact_w1
    from Simulations.real_data.recording_precision_lookup import physical,interval_mask
    g,n,s,c=t;folder=dev_folder(t);folder.mkdir(parents=True,exist_ok=True);start=time.time()
    marker=folder/('early_complete.json' if early else 'complete.json')
    if marker.exists():return read(marker)
    data=np.load(RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz');train,valid,reference=[data[k] for k in ['train','valid','reference']]
    dataset,outcome=GROUPS[g];groups=[] if g==0 else read(RUN/'protocol.json')['groups']
    loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.)
    a,b=(train-loc)/sd,(reference-loc)/sd
    km,tl,pl,history=partition(a,b,seed(2,g,n,s))
    def evaluate(update,model):
        model.save(folder/f'u{update}.npz');scores=[model.score(x) for x in [train,valid]]
        q=model.generate(4000,seed(3,g,n,s));np.savez_compressed(folder/f'u{update}_draws.npz',generated=q)
        clean=(q-loc)/sd;ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(clean,2)]
        w=[]
        for draw in range(3):
            rng=np.random.default_rng(seed(4,g,n,s,draw));z=q[rng.choice(len(q),500,replace=False)]
            w.append([exact_w1(train[rng.choice(len(train),500,replace=False)],z,dataset),exact_w1(valid[rng.choice(len(valid),500,replace=False)],z,dataset)])
        matches=int(interval_mask(physical(train,dataset,outcome),physical(q,dataset,outcome),dataset,outcome).sum())
        r=dict(g=g,n=n,split=s,candidate=c,updates=update,rank=CONFIGS[c]['rank'],
            train_mse=float(scores[0]['mse'].mean()),validation_mse=float(scores[1]['mse'].mean()),
            train_nll=float(scores[0]['native_nll'].mean()),validation_nll=float(scores[1]['native_nll'].mean()),
            train_z_mse=float(scores[0]['z_mse'].mean()),validation_z_mse=float(scores[1]['z_mse'].mean()),
            train_w1=float(np.mean(w,0)[0]),validation_w1=float(np.mean(w,0)[1]),ct_mean=float(np.mean(ct)),
            tolerance_matches=matches,generated_records=4000,model_sha256=sha(folder/f'u{update}.npz'),
            config=CONFIGS[c],fitting_size=len(train),validation_size=len(valid),ct_reference_size=len(reference))
        atomic(folder/f'u{update}.json',r)
    fit(train,groups,CONFIGS[c],seed(5,g,n,s),[50,100] if early else checkpoints(c),evaluate,device='cpu')
    r=dict(task=t,seconds=time.time()-start);atomic(marker,r);return r


def early_task(t):return dev_task(t,True)


def freeze():
    from .conditional_memorization import write_csv
    choices={};summary=[]
    for g in range(3):
        for n in [500,2000,8000]:
            rows=[]
            for c in candidates(n):
                for u in checkpoints(c):
                    rr=[read(dev_folder((g,n,s,c))/f'u{u}.json') for s in range(3)]
                    row=dict(g=g,n=n,candidate=c,updates=u,rank=CONFIGS[c]['rank'])
                    for name in ['train_mse','validation_mse','train_nll','validation_nll','validation_w1','ct_mean']:
                        row[name]=float(np.mean([r[name] for r in rr]));row[name+'_se']=float(np.std([r[name] for r in rr],ddof=1)/np.sqrt(3))
                    row['tolerance_matches']=sum(r['tolerance_matches'] for r in rr)
                    rows.append(row)
            eligible=[]
            for rank in [False,True]:
                family=[r for r in rows if r['rank']==rank];mse_limit=min(r['validation_mse'] for r in family)*1.10
                family=[r for r in family if r['validation_mse']<=mse_limit];best=min(family,key=lambda r:r['validation_nll'])
                limit=best['validation_nll']+max(best['validation_nll_se'],.10*abs(best['validation_nll']))
                eligible += [r for r in family if r['validation_nll']<=limit]
            wlimit=min(r['validation_w1'] for r in eligible)*1.10;eligible=[r for r in eligible if r['validation_w1']<=wlimit]
            fewest=min(r['tolerance_matches'] for r in eligible)
            eligible=[r for r in eligible if r['tolerance_matches']==fewest]
            nonnegative=[r for r in eligible if r['ct_mean']>=0]
            pool=nonnegative or eligible;closest=min(pool,key=lambda r:abs(r['ct_mean']))
            comparable=[r for r in pool if abs(r['ct_mean'])<=abs(closest['ct_mean'])+closest['ct_mean_se']]
            chosen=min(comparable,key=lambda r:(abs(r['validation_mse']/r['train_mse']-1),r['validation_w1']))
            choices[f'g{g}_n{n}']=dict(**chosen,config=CONFIGS[chosen['candidate']],w1_limit=wlimit)
            summary += [dict(**r,selected=(r['candidate'],r['updates'])==(chosen['candidate'],chosen['updates'])) for r in rows]
    write_csv(RUN/'development_summary.csv',summary)
    raw=[read(p) for p in (RUN/'development').glob('*/u*.json')]
    write_csv(RUN/'development_raw.csv',[{k:v for k,v in r.items() if k!='config'} for r in raw])
    result=dict(choices=choices,protocol_sha256=sha(RUN/'protocol.json'),
        source_sha256={str(p):sha(p) for p in (RUN/'development').glob('*/u*.json')},
        selection_before_final_coefficients=not bool(list((RUN/'cells').glob('*.json'))),frozen_unix=time.time())
    path=RUN/'selections_frozen.json'
    if path.exists():assert read(path)['choices']==choices
    else:atomic(path,result)
    return result


def final_folder(t):return RUN/'models'/key(*t)


def fit_final(t):
    g,n,r=t;folder=final_folder(t);folder.mkdir(parents=True,exist_ok=True);start=time.time()
    if (folder/'complete.json').exists():return read(folder/'complete.json')
    train=np.load(RUN/'data'/f'final_{key(g,n,r)}.npz')['train']
    choice=read(RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}'];groups=[] if g==0 else read(RUN/'protocol.json')['groups']
    model=fit(train,groups,choice['config'],seed(10,g,n,r),[choice['updates']],device='cpu');model.save(folder/'model.npz')
    result=dict(g=g,n=n,replication=r,model_sha256=sha(folder/'model.npz'),selection_sha256=sha(RUN/'selections_frozen.json'),
        training_sha256=hashlib.sha256(np.ascontiguousarray(train).tobytes()).hexdigest(),updates=choice['updates'],config=choice['config'],backend='cpu',seconds=time.time()-start)
    atomic(folder/'complete.json',result);return result


@dataclass
class ARRelease:
    model_path:str
    weights_sha256:str
    def generate(self,size,draw_seed):return FullAutoregressive.load(self.model_path,'cpu').generate(size,draw_seed)


def release_draw(generator,dataset,size,draw_seed):
    assert isinstance(generator,ARRelease),'Empirical-Z generators are forbidden in the corrected run'
    return generator.generate(size,draw_seed)


def downstream(t):
    from . import conditional_retune as old
    from . import conditional_memorization as diag
    from .conditional_downstream import evaluate
    import joblib
    g,n,r,m=t;folder=final_folder((g,n,r));wrapper=folder/'conditional.joblib'
    if not wrapper.exists():joblib.dump(ARRelease(str(folder/'model.npz'),sha(folder/'model.npz')),wrapper)
    old.RUN=RUN;old.STAGES=STAGES;diag.draw=release_draw
    return evaluate(t)


def launch(workers):
    steps=['prepare','dev','extend','freeze','fit','downstream','diagnostics','export']
    for command in steps:
        print(json.dumps(dict(event='stage_start',command=command)),flush=True)
        log=RUN/f'{command}.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a',encoding='utf-8') as stream:
            p=subprocess.run([sys.executable,'-u','-m','Simulations.current_results.ar_experiment',command,'--workers',str(workers)],stdout=stream,stderr=subprocess.STDOUT)
        if p.returncode:
            s=read(RUN/'status.json');s.update(state='failed',error=f'{command} failed; see {log}');atomic(RUN/'status.json',s);raise RuntimeError(s['error'])


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','pilot','dev','extend','freeze','fit','downstream','diagnostics','export','launch']);p.add_argument('--workers',type=int,default=12)
    args=p.parse_args();initialize()
    if args.command=='prepare':prepare()
    elif args.command=='pilot':
        print(json.dumps(dev_task((0,500,0,4))),flush=True)
        print(json.dumps(dev_task((1,500,0,5))),flush=True)
    elif args.command=='dev':
        tasks=[(g,n,s,c) for g in range(3) for n in [500,2000,8000] for s in range(3) for c in candidates(n)]
        batch(0,tasks,dev_task,args.workers,lambda t:dev_folder(t)/'complete.json')
    elif args.command=='extend':
        tasks=[(g,n,s,c) for g in range(3) for n in [500,2000,8000] for s in range(3) for c in range(6)]
        batch(0,tasks,early_task,args.workers,lambda t:dev_folder(t)/'early_complete.json')
    elif args.command=='freeze':
        status(1,0,1,time.time());print(json.dumps(freeze()),flush=True);status(1,1,1,time.time())
    elif args.command=='fit':
        tasks=[(g,n,r) for g in range(3) for n in [500,2000,8000] for r in range(30)]
        batch(2,tasks,fit_final,args.workers,lambda t:final_folder(t)/'complete.json')
    elif args.command=='downstream':
        tasks=[(g,n,r,20*n) for g in range(3) for n in [500,2000,8000] for r in range(30)]
        batch(3,tasks,downstream,args.workers,lambda t:RUN/'cells'/f'g{t[0]}_n{t[1]}_r{t[2]}_m{t[3]}.json')
    elif args.command=='diagnostics':
        from .ar_diagnostics import main_run
        main_run(args.workers)
    elif args.command=='export':
        from .ar_export import main_export
        main_export()
    else:launch(args.workers)


if __name__=='__main__':
    from Simulations.current_results.ar_experiment import main as canonical_main
    canonical_main()
