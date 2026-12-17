"""Expand the accepted original housing residual DDPM to thirty replicates."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import shutil
import subprocess
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from . import conditional_diffusion_common as c
from .conditional_mean_models import fit_means

RUN=c.ROOT/'housing_original_ddpm_full30_20261123/run_v1'
OLD=c.ROOT/'conditional_ddpm_pilot/run_v1'
BASE=c.ROOT/'conditional_autonomous/run_v1/full30_v16'
CASES=[(n,r) for n in [500,2000,8000] for r in range(30)]


def eval_seed(*parts):return c.seed(2026112383,*parts)
def key(n,r):return c.key(0,n,r)
def diagnostic_seed(*parts):return int(np.random.SeedSequence([2026112209,*parts]).generate_state(1)[0]%(2**31-1))


def register_sources(paths):
    protocol=c.read(RUN/'protocol.json')
    for path in paths:
        path=Path(path);sha=c.sha(path)
        if str(path) in protocol['source_sha256']:assert protocol['source_sha256'][str(path)]==sha,str(path)
        else:protocol['source_sha256'][str(path)]=sha
        shutil.copy2(path,RUN/'source_snapshot'/path.name)
    c.atomic(RUN/'protocol.json',protocol)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'protocol.json').exists():return
    (RUN/'before').mkdir(exist_ok=True);(RUN/'source_snapshot').mkdir(exist_ok=True)
    active=c.ROOT/'run_v1/tables'
    protected=[c.SIM.parent/'current_working_draft.tex',c.SIM.parent/'CURRENT_RESULTS.txt',c.ROOT/'current_remedy1_manifest.json',c.ROOT/'README.txt']
    protected += [p for p in active.iterdir() if p.is_file() and p.suffix in ['.csv','.tex','.html','.pdf']]
    for path in protected:shutil.copy2(path,RUN/'before'/path.name)
    existing=c.read(BASE/'analysis_manifest.json');old_manifest=c.read(OLD/'analysis_manifest.json');manifest={};inputs={}
    for n,r in CASES:
        k=key(n,r);s=existing[k];qseed=diagnostic_seed(0,n,r,0)
        spec=dict(g=0,n=n,replication=r,m=20*n,release_seed=s['release_seed'],analysis_seed=s['analysis_seed'],target_beta=s['target_beta'],
            release_z_seed=c.seed(21,int(s['release_seed'])),release_xy_seed=c.seed(22,int(s['release_seed'])),
            diagnostic_z_seed=c.seed(23,qseed),diagnostic_xy_seed=c.seed(24,qseed))
        if r<2:assert spec==old_manifest[k],k
        manifest[k]=spec
        path=c.SOURCE/'data'/f'final_{k}.npz';inputs[str(path)]=c.sha(path)
        for path in [BASE/'diagnostics/joint_ddpm'/f'{k}.json',BASE/'fidelity_references'/f'{k}.npz']:
            inputs[str(path)]=c.sha(path)
    for path in [OLD/'selections_frozen.json',OLD/'mean_choices_frozen.json',OLD/'z_choices_frozen.json',OLD/'protocol.json',BASE/'analysis_manifest.json']:
        inputs[str(path)]=c.sha(path)
    c.atomic(RUN/'analysis_manifest.json',manifest)
    shutil.copy2(OLD/'selections_frozen.json',RUN/'selections_frozen.json')
    sources=[Path(__file__),c.ROOT/'conditional_diffusion_models.py',c.ROOT/'conditional_diffusion_gpu.py',c.ROOT/'conditional_mean_models.py',
        c.ROOT/'conditional_diffusion_common.py',c.ROOT/'conditional_memorization.py',c.SIM/'real_data/nuisance.py',c.SIM/'real_data/data.py',
        c.SIM/'real_data/published_copying.py',c.SIM/'real_data/recording_precision_lookup.py',c.SIM/'real_data/observed_memorization_w1.py']
    assert c.sha(c.ROOT/'conditional_diffusion_models.py')==c.sha(OLD/'source_snapshot/conditional_diffusion_models.py')
    c.atomic(RUN/'protocol.json',dict(scope='Housing only; original accepted Z-DDPM plus boosted OOF means and joint residual conditional DDPM. 30 original paired training replicates per n500/2000/8000; m20n. Reuse six original pilot fits, fit84additional replicates. No retuning.',
        requested='Regenerate full30downstream results and diagnostic tables using the original Gaussian-reference DDPM architecture,not the later architecture-changing retry.',
        dependencies='Marginal Z and mean regressions fit real data independently. Five-fold OOF real response residuals train the conditional DDPM given clean real Z. Generate Z from a fitted DDPM Gaussian-start reverse process; never resample empirical Z rows.',
        fixed_choices='Exact original selections_frozen.json; original seeds, standardization, 200-step cosine schedule, Gaussian-reference epsilon skip, optimizer horizon4000and chosen update counts. No coefficient or reporting metric selects settings.',
        analysis='Original five-fold HGB nuisance regressions on each independent m20nrelease; unchanged settings/fold seeds; coefficient compared with its own real-training estimate. Report MSE and RMS with Monte Carlo uncertainty over30fits.',
        diagnostics='Original two-draw all200timesteps denoising MSE for Z/residual models; three matched500record train/test W1 comparisons; pinned published CT on ten2000record blocks; public recording-tolerance lookup. Report raw conditional-mean prediction MSE with64-draw MC variance correction separately and descriptively.',
        acceptance='User dropped absolute joint-W1 fidelity target and conditional-mean-MSE gap rejection. Do not retune or filter replicates. Z-only tolerance matches are compared with independent real overlap,not interpreted as complete-record copies.',
        conditional_accuracy='Descriptive generated-Z-weighted conditional-W1 nearest-neighbor approximation,64real neighbors primary,32/128sensitivity;256queries64draws. This proxy can smooth different conditional means together and does not verify population A5a. No acceptance threshold or model selection uses it.',
        prior_reporting='The first two reporting fits motivated this expansion. Previously examined reporting references are not claimed untouched. All90fits,including failures,remain in summaries.',
        source_sha256={str(p):c.sha(p) for p in sources},input_sha256=inputs,protected_sha256={str(p):c.sha(p) for p in protected},created_unix=time.time()))
    for path in sources:shutil.copy2(path,RUN/'source_snapshot'/path.name)


def mean_task(case):
    n,r=case;k=key(n,r);folder=RUN/'means'/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    start=time.time();choice=c.read(RUN/'selections_frozen.json')['means']['choices'][f'g0_n{n}']['boosted'];configs=choice['configs']
    if r<2:
        original=OLD/'mean_models'/k/'boosted'
        for name in ['means.joblib','residuals.npz']:shutil.copy2(original/name,folder/name)
        origin=dict(explicitly_reused=True,source=str(original),source_model_sha256=c.sha(original/'means.joblib'))
    else:
        train,test,other=c.data(0,n,r);held=np.vstack((test,other));models,residual=fit_means(train,[dict(family='legacy',**x) for x in configs],c.seed(25,0,n,r))
        predict=lambda z:np.column_stack([m.predict(z) for m in models]);mt,mh=predict(train[:,2:]),predict(held[:,2:])
        joblib.dump(models,folder/'means.joblib')
        np.savez_compressed(folder/'residuals.npz',train_residual=residual,train_deployed_residual=train[:,:2]-mt,mean_train=mt,mean_test=mh,oof_prediction=train[:,:2]-residual)
        origin=dict(explicitly_reused=False)
    c.atomic(folder/'complete.json',dict(n=n,replication=r,configs=configs,mean_seed=c.seed(25,0,n,r),models_sha256=c.sha(folder/'means.joblib'),residuals_sha256=c.sha(folder/'residuals.npz'),seconds=time.time()-start,**origin))
    print('Means complete',n,r,round(time.time()-start,1),flush=True)


def means():
    prepare();c.atomic(RUN/'means_started.json',dict(pid=os.getpid(),started_unix=time.time()))
    def worker(case):
        n,r=case
        if (RUN/'means'/key(n,r)/'complete.json').exists():return
        folder=RUN/'worker_logs';folder.mkdir(exist_ok=True)
        with (folder/f'means_{key(n,r)}.log').open('a',encoding='utf-8') as log:
            subprocess.run([c.CPU,'-u','-m','Simulations.current_results.housing_ddpm_full30','mean_case',str(n),str(r)],cwd=c.SIM.parent,
                stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        print('Means worker complete',n,r,flush=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(worker,t):t for t in CASES}
        for done,future in enumerate(cf.as_completed(futures),1):
            future.result();c.atomic(RUN/'means_status.json',dict(completed=done,total=90,updated_unix=time.time()))
    c.atomic(RUN/'means_complete.json',dict(cases=90,completed_unix=time.time()))


def input_task(case):
    n,r=case;k=key(n,r);path=RUN/'inputs'/f'{k}.npz';path.parent.mkdir(exist_ok=True)
    if path.with_suffix('.json').exists():return
    train,test,other=c.data(0,n,r);held=np.vstack((test,other));folder=RUN/'means'/k;models=joblib.load(folder/'means.joblib')
    predict=lambda z:np.column_stack([m.predict(z) for m in models])
    with np.load(folder/'residuals.npz') as a:res={x:a[x] for x in a.files}
    with np.load(RUN/'Z'/k/'draws.npz') as a:zd,zr=a['diagnostic'],a['release']
    ti=np.random.default_rng(eval_seed(25,n,r,0)).choice(n,min(n,1000),replace=False)
    hi=np.random.default_rng(eval_seed(25,n,r,1)).choice(len(held),1000,replace=False)
    query=zd[:256]
    np.savez_compressed(path,train=train,held=held,test=test,other=other,train_target=res['train_residual'],deployed_target=res['train_deployed_residual'],
        held_target=held[:,:2]-res['mean_test'],mean_train=res['mean_train'],mean_held=res['mean_test'],
        diagnostic_z=zd,release_z=zr,diagnostic_mean=predict(zd),release_mean=predict(zr),query_z=query,query_mean=predict(query),
        train_ids=ti,test_ids=hi,response_scale=train[:,:2].std(0))
    c.atomic(path.with_suffix('.json'),dict(n=n,replication=r,input_sha256=c.sha(path),mean_model_sha256=c.sha(folder/'means.joblib'),Z_draws_sha256=c.sha(RUN/'Z'/k/'draws.npz')))


def gpu_job(stage,case):
    n,r=case;folder=RUN/'worker_logs';folder.mkdir(exist_ok=True)
    with (folder/f'{stage}_{key(n,r)}.log').open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU,'-u','-m','Simulations.current_results.housing_ddpm_full30_gpu',stage,str(n),str(r)],cwd=c.SIM.parent,
            stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def controller():
    prepare();register_sources([c.ROOT/'housing_ddpm_full30_gpu.py',c.ROOT/'housing_ddpm_full30_evaluate.py',c.ROOT/'housing_ddpm_a5a_metrics.py'])
    from .housing_ddpm_full30_evaluate import analyze_case,finish
    import psutil
    if not (RUN/'means_complete.json').exists():
        alive=False
        if (RUN/'means_started.json').exists():
            try:alive='means' in psutil.Process(c.read(RUN/'means_started.json')['pid']).cmdline()
            except psutil.Error:pass
        if not alive:
            log=(RUN/'means.log').open('a',encoding='utf-8')
            subprocess.Popen([c.CPU,'-u','-m','Simulations.current_results.housing_ddpm_full30','means'],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));log.close()
    gpu_pool=cf.ThreadPoolExecutor(max_workers=3);input_pool=cf.ThreadPoolExecutor(max_workers=4);analysis_pool=cf.ThreadPoolExecutor(max_workers=5)
    running={};submitted=set();start=time.time()
    try:
        while True:
            for future,(stage,case) in list(running.items()):
                if future.done():future.result();running.pop(future)
            counts={name:sum((RUN/folder/key(n,r)/'complete.json').exists() for n,r in CASES) for name,folder in [('means','means'),('Z','Z'),('response','models')]}
            counts['inputs']=sum((RUN/'inputs'/f'{key(n,r)}.json').exists() for n,r in CASES)
            counts['analysis']=sum((RUN/'analysis'/f'{key(n,r)}.json').exists() for n,r in CASES)
            c.atomic(RUN/'status.json',dict(state='running',counts=counts,total=90,elapsed_seconds=time.time()-start,updated_unix=time.time()))
            if counts['analysis']==90:break
            slots=3-sum(s in ['Z','response'] for s,t in running.values())
            for stage in ['response','Z']:
                for case in CASES:
                    n,r=case;k=key(n,r);tag=(stage,case)
                    if slots<=0:break
                    marker=RUN/('models' if stage=='response' else 'Z')/k/'complete.json'
                    if marker.exists() or tag in submitted:continue
                    if stage=='response' and not (RUN/'inputs'/f'{k}.json').exists():continue
                    running[gpu_pool.submit(gpu_job,stage,case)]=tag;submitted.add(tag);slots-=1
            for stage,pool,fn in [('input',input_pool,input_task),('analysis',analysis_pool,analyze_case)]:
                limit=4 if stage=='input' else 5;slots=limit-sum(s==stage for s,t in running.values())
                for case in CASES:
                    if slots<=0:break
                    n,r=case;k=key(n,r);tag=(stage,case)
                    marker=RUN/('inputs' if stage=='input' else 'analysis')/f'{k}.json'
                    if marker.exists() or tag in submitted:continue
                    ready=(RUN/'Z'/k/'complete.json').exists() and (RUN/'means'/k/'complete.json').exists() if stage=='input' else (RUN/'models'/k/'complete.json').exists()
                    if not ready:continue
                    running[pool.submit(fn,case)]=tag;submitted.add(tag);slots-=1
            if not running and not (RUN/'means_complete.json').exists():
                pid=c.read(RUN/'means_started.json')['pid']
                if not psutil.pid_exists(pid):raise RuntimeError('Mean fitting stopped before completion; inspect means.log')
            time.sleep(2)
        finish()
        c.atomic(RUN/'status.json',dict(state='complete',counts=counts,total=90,completed_unix=time.time()))
    except Exception as error:
        c.atomic(RUN/'status.json',dict(state='failed',error=repr(error),updated_unix=time.time()));raise
    finally:
        for pool in [gpu_pool,input_pool,analysis_pool]:pool.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',nargs='?',default='run');parser.add_argument('parameters',nargs='*');args=parser.parse_args()
    with threadpool_limits(1):
        if args.phase=='means':means()
        elif args.phase=='mean_case':mean_task(tuple(int(x) for x in args.parameters))
        elif args.phase=='run':controller()
        else:raise ValueError(args.phase)


if __name__=='__main__':main()
