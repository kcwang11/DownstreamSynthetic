"""Prepared NHANES counterpart of the accepted original Housing DDPM method.

Default invocation validates the setup only. Fitting requires the explicit run phase.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from . import conditional_diffusion_common as c

RUN=c.ROOT/'nhanes_tuned_ddpm_full30_20261124/run_v2'
OLD=c.ROOT/'conditional_ddpm_pilot/run_v1'
REFERENCE=c.ROOT/'conditional_autonomous/run_v1/full30_v16'
CASES=[(g,n,r) for g in [1,2] for n in [500,2000,8000] for r in range(30)]
ZCASES=[(n,r) for n in [500,2000,8000] for r in range(30)]
OUTCOMES={1:'hdl',2:'sbp'}
RESPONSES=3


def key(g,n,r):return c.key(g,n,r)
def zkey(n,r):return c.zkey(1,n,r)
def diagnostic_seed(*parts):return int(np.random.SeedSequence([2026112209,*parts]).generate_state(1)[0]%(2**31-1))
def eval_seed(*parts):return c.seed(2026112383,*parts)
def require_started():
    if not (RUN/'RUN_STARTED.json').exists():raise RuntimeError('Setup only: fitting requires an explicit run command.')


def legal_z(z,groups):
    if z.ndim!=2 or z.shape[1]!=18 or not np.isfinite(z).all():raise ValueError('Expected finite18-column NHANES Z.')
    if not np.all((z[:,:4]>=0)&(z[:,:4]<=1)):raise ValueError('Numeric Z outside public scaled range.')
    for group in groups:
        a=z[:,group]
        if not np.all((a==0)|(a==1)) or not np.all(a.sum(1)<=1):raise ValueError('Illegal categorical contrast vertex.')


def source_paths():
    return [c.ROOT/name for name in ['nhanes_ddpm_full30.py','nhanes_ddpm_full30_gpu.py','nhanes_ddpm_full30_evaluate.py','nhanes_ddpm_full30_progress.py',
        'conditional_diffusion_common.py','conditional_diffusion_models.py','conditional_diffusion_gpu.py','conditional_mean_models.py','housing_ddpm_a5a_metrics.py']]+[
        c.SIM/'nhanes_design/models.py',c.SIM/'real_data/published_copying.py',c.SIM/'real_data/recording_precision_lookup.py',c.SIM/'real_data/observed_memorization_w1.py']


def validate():
    """Read metadata and existing records only; do not fit,generate or analyze releases."""
    if (RUN/'RUN_STARTED.json').exists():raise RuntimeError('Run already started; use status or run to resume without replacing its frozen setup.')
    RUN.mkdir(parents=True,exist_ok=True)
    selections=c.read(OLD/'selections_frozen.json');prior=c.read(OLD/'analysis_manifest.json');baseline=c.read(REFERENCE/'analysis_manifest.json')
    cohort=c.read(c.SIM/'nhanes_design/cohort_manifest.json');groups=cohort['categorical_z_groups'];manifest={};inputs={}
    for n,r in ZCASES:
        a,b=[c.data(g,n,r) for g in [1,2]]
        for left,right in zip(a,b):np.testing.assert_array_equal(left[:,3:],right[:,3:])
        for g,(train,test,other) in zip([1,2],[a,b]):
            if train.shape!=(n,21) or test.shape!=(2000,21) or other.shape!=(2000,21):raise ValueError((g,n,r,'unexpected data dimensions'))
            legal_z(train[:,3:],groups);legal_z(test[:,3:],groups);legal_z(other[:,3:],groups)
            k=key(g,n,r);spec=baseline[k];qseed=diagnostic_seed(g,n,r,0)
            row=dict(g=g,n=n,replication=r,m=20*n,release_seed=spec['release_seed'],analysis_seed=spec['analysis_seed'],target_beta=spec['target_beta'],
                release_z_seed=c.seed(21,int(spec['release_seed'])),release_xy_seed=c.seed(22,int(spec['release_seed'])),
                diagnostic_z_seed=c.seed(23,qseed),diagnostic_xy_seed=c.seed(24,qseed))
            assert len(row['target_beta'])==2
            if r<2:assert row==prior[k]
            manifest[k]=row
            path=c.SOURCE/'data'/f'final_{k}.npz';inputs[str(path)]=c.sha(path)
            for path in [REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json',c.SIM/'nhanes_design/run_v1/selection'/f'observed_{g-1}.json']:
                inputs[str(path)]=c.sha(path)
            choice=selections['means']['choices'][f'g{g}_n{n}']['boosted'];assert len(choice['configs'])==3
            d=selections['conditional'][f'g{g}_n{n}_boosted_residual'];assert d['config']['width']==64 and d['config']['steps']==200 and d['config']['horizon']==4000
            if r<2:
                for folder,names in [(OLD/'mean_models'/k/'boosted',['means.joblib','residuals.npz','complete.json']),
                        (OLD/'models/boosted_residual'/k,['model.npz','losses.npz','complete.json']),
                        (OLD/'z_draws'/k,['diagnostic.npz','release.npz']),
                        (OLD/'analysis/boosted_residual/cells',[f'{k}_m{20*n}.json',f'{k}_m{20*n}.npz'])]:
                    for name in names:
                        path=folder/name;inputs[str(path)]=c.sha(path)
                path=OLD/'draws/boosted_residual'/f'{k}.npz';inputs[str(path)]=c.sha(path)
                path=OLD/'inputs/boosted_residual'/f'{k}.npz';inputs[str(path)]=c.sha(path)
                with np.load(path) as old_input,np.load(OLD/'mean_models'/k/'boosted/residuals.npz') as residuals:
                    np.testing.assert_array_equal(old_input['train_z'],train[:,3:])
                    np.testing.assert_array_equal(old_input['test_z'],np.vstack((test,other))[:,3:])
                    np.testing.assert_array_equal(old_input['train_target'],residuals['train_residual'])
                    np.testing.assert_allclose(residuals['oof_prediction']+residuals['train_residual'],train[:,:3],rtol=1e-12,atol=1e-12)
                mean_record=c.read(OLD/'mean_models'/k/'boosted/complete.json')
                assert mean_record['configs']==choice['configs']
                assert mean_record['models_sha256']==c.sha(OLD/'mean_models'/k/'boosted/means.joblib')
                assert c.read(OLD/'models/boosted_residual'/k/'complete.json')['model_sha256']==c.sha(OLD/'models/boosted_residual'/k/'model.npz')
                with np.load(OLD/'models/boosted_residual'/k/'model.npz') as weights:
                    assert weights['location'].shape==(3,) and weights['condition_location'].shape==(18,)
        z=selections['z']['choices'][f'd1_n{n}'];assert z['config']['width']==64 and z['config']['steps']==200
        if r<2:
            folder=OLD/'z_models'/zkey(n,r)
            for name in ['model.npz','losses.npz','complete.json']:
                path=folder/name;inputs[str(path)]=c.sha(path)
            with np.load(folder/'model.npz') as weights:assert weights['location'].shape==(18,) and weights['condition_location'].shape==(0,)
            assert c.read(folder/'complete.json')['model_sha256']==c.sha(folder/'model.npz')
    # Sharing a model does not change the original outcome-specific draw streams.
    assert all(manifest[key(1,n,r)]['release_z_seed']!=manifest[key(2,n,r)]['release_z_seed'] for n,r in ZCASES)
    original=c.sha(OLD/'source_snapshot/conditional_diffusion_models.py')
    assert c.sha(c.ROOT/'conditional_diffusion_models.py')==original
    assert c.sha(c.ROOT/'housing_original_ddpm_full30_20261123/run_v1/source_snapshot/conditional_diffusion_models.py')==original
    for path in [OLD/'selections_frozen.json',OLD/'analysis_manifest.json',REFERENCE/'analysis_manifest.json',c.SIM/'nhanes_design/cohort_manifest.json']:
        inputs[str(path)]=c.sha(path)
    sources=source_paths();snap=RUN/'source_snapshot';snap.mkdir(exist_ok=True)
    for path in sources:shutil.copy2(path,snap/path.name)
    shutil.copy2(OLD/'selections_frozen.json',RUN/'selections_frozen.json');c.atomic(RUN/'analysis_manifest.json',manifest)
    protocol=dict(state='prepared_not_started',scope='HDL and systolic blood pressure; n500/2000/8000;30paired replicates each; m20n.180response-generator cases and90shared marginal-Z models.',
        generator='Exactly the Housing generator family: real-data boosted means with5-fold OOF residuals; joint three-response residual DDPM given clean real Z; separate fitted18-dimensional Z DDPM. Original Gaussian-reference epsilon prediction plus learned correction,three64-unit SiLU layers,200-step cosine schedule. No empirical Z resampling.',
        settings='Frozen original NHANES development selections by outcome,response and n. Same architecture and fitting procedure as Housing; numeric selected settings remain dataset-specific. No retuning on coefficients or reporting diagnostics.',
        Z_sharing='HDL and SBP share each fitted marginal-Z model. Preserve original independent outcome-specific Z sampling seeds and draws,so the existing pilot releases and paired analyses can be replayed exactly.',
        downstream='Original NHANES five-fold boosted nuisance regressions and two-coordinate residual regression,unchanged paired real-training targets and analysis seeds.',
        diagnostics='Native all200-step two-noise-draw denoising MSE;3matched500record W1 comparisons; pinned published CT on ten2000record blocks; public-precision complete-record and Z-only matches,including real-heldout controls. Also report actual-release matches.',
        interpretation='Negative CT indicates excess training closeness; positive CT can indicate underfitting in the chosen geometry. Do not label a high positive CT as generative accuracy. Mean-prediction MSE is separate and descriptive; no absolute joint-W1 rejection or replicate filtering.',
        conditional_accuracy='Do not transplant the Housing geographic nearest-neighbor W1 proxy into18mixed covariates. No population-A5a accuracy claim is made by these four diagnostics.',
        prior_reporting='Existing pilot and reporting records have already been examined. The prepared expansion is not claimed to use an untouched test set.',
        support='Additive residual DDPMs are unbounded,as in Housing. Do not silently replace them with a truncated/lognormal law or clip generated responses. Report BMI cohort-range departures and nonpositive physical responses descriptively.',
        existing_pilots='Reuse12original response/mean fits and6marginal-Z fits when their hashes and inputs match; add168response/mean fits and84marginal-Z fits.',
        source_sha256={str(path):c.sha(path) for path in sources},input_sha256=inputs,categorical_z_groups=groups,prepared_unix=time.time())
    c.atomic(RUN/'protocol.json',protocol)
    report=dict(passed=True,state='prepared_not_started',response_cases=180,shared_Z_models=90,replications_per_outcome_per_n=30,data_dimensions=[3,18],
        all180data_cases_checked=True,all90shared_Z_data_pairs_exact=True,original_Housing_DDPM_class_hash_matches=True,no_fitting_or_generation_performed=True,
        new_fitted_model_files=len(list(RUN.glob('models/*/model.npz')))+len(list(RUN.glob('Z/*/model.npz'))),created_unix=time.time())
    assert report['new_fitted_model_files']==0;c.atomic(RUN/'setup_validation.json',report)
    c.atomic(RUN/'status.json',dict(state='prepared_not_started',total_response_cases=180,total_Z_models=90,updated_unix=time.time()))
    print(report,flush=True);return report


def start_run():
    if not (RUN/'tuning/selections_complete.json').exists():raise RuntimeError('Complete the two-replicate development tuning before the reporting run.')
    if not (RUN/'setup_validation.json').exists():validate()
    spec=c.read(RUN/'protocol.json')
    for section in ['source_sha256','input_sha256']:assert all(c.sha(path)==v for path,v in spec[section].items()),section
    if (RUN/'RUN_STARTED.json').exists():return
    before=RUN/'before';before.mkdir(exist_ok=True);active=c.ROOT/'run_v1/tables'
    paths=[c.SIM.parent/'current_working_draft.tex',c.ROOT/'current_remedy1_manifest.json',c.SIM.parent/'CURRENT_RESULTS.txt']
    paths += [x for x in active.iterdir() if x.is_file() and x.suffix in ['.csv','.tex','.html','.pdf']]
    for path in paths:shutil.copy2(path,before/path.name)
    spec['protected_sha256']={str(path):c.sha(path) for path in paths};spec['state']='running';spec['started_unix']=time.time();c.atomic(RUN/'protocol.json',spec)
    c.atomic(RUN/'RUN_STARTED.json',dict(explicit_run_requested=True,started_unix=time.time()))


def mean_task(case):
    require_started();g,n,r=case;k=key(g,n,r);folder=RUN/'means'/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    from .conditional_mean_models import fit_means
    import joblib
    choice=c.read(RUN/'selections_frozen.json')['means']['choices'][f'g{g}_n{n}']['boosted'];configs=choice['configs'];started=time.time()
    train,test,other=c.data(g,n,r);held=np.vstack((test,other));models,oof=fit_means(train,[dict(family='legacy',**x) for x in configs],c.seed(25,g,n,r))
    predict=lambda z:np.column_stack([m.predict(z) for m in models]);mt,mh=predict(train[:,3:]),predict(held[:,3:])
    joblib.dump(models,folder/'means.joblib');np.savez_compressed(folder/'residuals.npz',train_residual=oof,train_deployed_residual=train[:,:3]-mt,
        mean_train=mt,mean_test=mh,oof_prediction=train[:,:3]-oof)
    c.atomic(folder/'complete.json',dict(g=g,n=n,replication=r,configs=configs,models_sha256=c.sha(folder/'means.joblib'),residuals_sha256=c.sha(folder/'residuals.npz'),explicitly_reused=False,seconds=time.time()-started))


def inputs_task(case):
    require_started();import joblib
    g,n,r=case;k=key(g,n,r);path=RUN/'inputs'/f'{k}.npz';path.parent.mkdir(exist_ok=True)
    if path.with_suffix('.json').exists():return
    train,test,other=c.data(g,n,r);held=np.vstack((test,other));models=joblib.load(RUN/'means'/k/'means.joblib')
    predict=lambda z:np.column_stack([m.predict(z) for m in models])
    with np.load(RUN/'means'/k/'residuals.npz') as a:res={x:a[x] for x in a.files}
    with np.load(RUN/'Z'/zkey(n,r)/f'draws_g{g}.npz') as a:zd,zr=a['diagnostic'],a['release']
    ti=np.random.default_rng(eval_seed(25,g,n,r,0)).choice(n,min(n,1000),replace=False)
    hi=np.random.default_rng(eval_seed(25,g,n,r,1)).choice(len(held),1000,replace=False)
    np.savez_compressed(path,train=train,held=held,test=test,other=other,train_target=res['train_residual'],deployed_target=res['train_deployed_residual'],
        held_target=held[:,:3]-res['mean_test'],mean_train=res['mean_train'],mean_held=res['mean_test'],diagnostic_z=zd,release_z=zr,
        diagnostic_mean=predict(zd),release_mean=predict(zr),train_ids=ti,test_ids=hi,response_scale=train[:,:3].std(0))
    c.atomic(path.with_suffix('.json'),dict(g=g,n=n,replication=r,input_sha256=c.sha(path)))


def subprocess_job(kind,case):
    require_started();logs=RUN/'worker_logs';logs.mkdir(exist_ok=True)
    label='_'.join(map(str,case))
    if kind=='mean':python=c.CPU;module='nhanes_ddpm_full30';args=['_mean',*map(str,case)]
    else:python=c.GPU;module='nhanes_ddpm_full30_gpu';args=[kind,*map(str,case)]
    with (logs/f'{kind}_{label}.log').open('a',encoding='utf-8') as log:
        subprocess.run([python,'-u','-m','Simulations.current_results.'+module,*args],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,
            check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run(pilot=False):
    if (RUN/'complete.json').exists():print('NHANES run already complete.',flush=True);return
    start_run()
    cases=[x for x in CASES if x[2]<2] if pilot else CASES
    zcases=[x for x in ZCASES if x[1]<2] if pilot else ZCASES
    from .nhanes_ddpm_full30_evaluate import analyze_case,export
    pools={name:cf.ThreadPoolExecutor(max_workers=count) for name,count in [('mean',8),('gpu',3),('input',4),('analysis',4)]}
    running={};submitted=set();started=time.time()
    try:
        while True:
            for f,tag in list(running.items()):
                if f.done():f.result();running.pop(f)
            counts={name:sum((RUN/folder/key(*t)/'complete.json').exists() for t in CASES) for name,folder in [('means','means'),('response','models')]}
            counts['Z']=sum((RUN/'Z'/zkey(*t)/'complete.json').exists() for t in ZCASES)
            for name in ['inputs','analysis']:counts[name]=sum((RUN/name/f'{key(*t)}.json').exists() for t in CASES)
            c.atomic(RUN/'status.json',dict(state='running',counts=counts,total_response_cases=180,total_Z_models=90,elapsed_seconds=time.time()-started,updated_unix=time.time()))
            if all((RUN/'analysis'/f'{key(*x)}.json').exists() for x in cases):break
            for stage,pool_name,limit,tasks in [('mean','mean',8,cases),('response','gpu',3,cases),('Z','gpu',3,zcases),('input','input',4,cases),('analysis','analysis',4,cases)]:
                slots=limit-sum(('gpu' if x[0] in ['response','Z'] else x[0])==pool_name for x in running.values())
                for case in tasks:
                    if slots<=0:break
                    tag=(stage,case)
                    if tag in submitted:continue
                    if stage=='Z':
                        marker=RUN/'Z'/zkey(*case)/'complete.json';ready=True
                    else:
                        g,n,r=case;k=key(*case)
                        marker=RUN/({'mean':'means','response':'models','input':'inputs','analysis':'analysis'}[stage])/k/'complete.json' if stage in ['mean','response'] else RUN/('inputs' if stage=='input' else 'analysis')/f'{k}.json'
                        ready=True if stage=='mean' else (RUN/'inputs'/f'{k}.json').exists() if stage=='response' else ((RUN/'means'/k/'complete.json').exists() and (RUN/'Z'/zkey(n,r)/'complete.json').exists()) if stage=='input' else (RUN/'models'/k/'complete.json').exists()
                    if marker.exists() or not ready:continue
                    fn=inputs_task if stage=='input' else analyze_case if stage=='analysis' else None
                    f=pools[pool_name].submit(fn,case) if fn else pools[pool_name].submit(subprocess_job,stage,case)
                    running[f]=tag;submitted.add(tag);slots-=1
            if not running:raise RuntimeError('No runnable NHANES tasks; inspect stage markers.')
            time.sleep(2)
        if pilot:
            c.atomic(RUN/'pilot_complete.json',dict(cases=12,replicates=2,selection_sha256=c.sha(RUN/'selections_frozen.json'),no_reselection_from_coefficients=True,completed_unix=time.time()))
        else:export()
        c.atomic(RUN/'status.json',dict(state='pilot_complete' if pilot else 'complete',counts=counts,total_response_cases=180,total_Z_models=90,completed_unix=time.time()))
    except Exception as error:c.atomic(RUN/'status.json',dict(state='failed',error=repr(error),updated_unix=time.time()));raise
    finally:
        for pool in pools.values():pool.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',nargs='?',default='validate',choices=['validate','run','status','_mean']);parser.add_argument('case',nargs='*',type=int);args=parser.parse_args()
    if args.phase=='status':print(c.read(RUN/'status.json') if (RUN/'status.json').exists() else dict(state='not_prepared'))
    elif args.phase=='validate':validate()
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):mean_task(tuple(args.case)) if args.phase=='_mean' else run()


if __name__=='__main__':main()
