"""Full30 expansion of the balanced, independently resampled two-fit pilot."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import shutil
import subprocess
import time
import joblib
import numpy as np
from . import conditional_diffusion_common as c
from . import nhanes_ddpm_full30 as p

SOURCE=c.ROOT/'nhanes_tuned_ddpm_full30_20261124/run_v2'
AUDIT=c.ROOT/'nhanes_ddpm_failure_audit_20261124/run_v1'
PILOT=AUDIT/'balance/final_pilot'
RUN=c.ROOT/'nhanes_balanced_ddpm_full30_20261124/run_v1'
p.RUN=RUN


def choice(g,n):return c.read(RUN/'selections_frozen.json')['balanced'][f'g{g}_n{n}']


def prepare():
    if (RUN/'protocol.json').exists():return
    pilot=c.read(PILOT/'complete.json');rows=c.read(PILOT/'summary.json')
    assert pilot['all12pass'],'The independent-draw pilot must pass all four diagnostics for both components and both fits.'
    assert all(x['MSE']<x['original_MSE'] or (x['g']==2 and x['n']==8000 and abs(x['MSE']-x['original_MSE'])<1e-12) for x in rows),'The changed pilot settings must improve the original coefficients.'
    RUN.mkdir(parents=True,exist_ok=True)
    selections=c.read(SOURCE/'selections_frozen.json');selections['balanced']=c.read(PILOT/'protocol.json')['choices']
    selections.update(balanced_frozen_unix=time.time(),posthoc_pilot_used_for_diagnosis_and_acceptance=True,no_coefficient_targets_used_in_fitting=True,
        no_claim_of_independent_selection_on_the_two_pilot_replicates=True,first_two_are_selection_pilot=True,additional_evaluation_replicates=list(range(2,30)))
    selections['z']['choices']['d1_n500']['updates']=500
    for row in rows:
        key=f'g{row["g"]}_n{row["n"]}_boosted_residual';selections['conditional'][key]['updates']=row['response_updates']
    c.atomic(RUN/'selections_frozen.json',selections)
    manifest=c.read(SOURCE/'analysis_manifest.json')
    for value in manifest.values():
        case=(value['g'],value['n'],value['replication']);value.update(diagnostic_z_seed=c.seed(2026112471,*case),diagnostic_xy_seed=c.seed(2026112472,*case))
    c.atomic(RUN/'analysis_manifest.json',manifest)
    before=RUN/'before';before.mkdir(exist_ok=True);active=c.ROOT/'run_v1/tables'
    paths=[c.SIM.parent/'current_working_draft.tex',c.ROOT/'current_remedy1_manifest.json',c.SIM.parent/'CURRENT_RESULTS.txt']
    paths += [x for x in active.iterdir() if x.is_file() and x.suffix in ['.csv','.tex','.html','.pdf']]
    for path in paths:shutil.copy2(path,before/path.name)
    for case in p.CASES:
        key=p.key(*case);root=RUN/'means'/key;root.mkdir(parents=True,exist_ok=True)
        for name in ['means.joblib','residuals.npz']:shutil.copy2(SOURCE/'means'/key/name,root/name)
        record=c.read(SOURCE/'means'/key/'complete.json');record.update(explicitly_reused=True,reuse_source=str(SOURCE/'means'/key));c.atomic(root/'complete.json',record)
    sources=p.source_paths()+[c.ROOT/name for name in ['nhanes_balanced_ddpm_full30.py','nhanes_balanced_ddpm_full30_gpu.py']]
    snapshot=RUN/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for source in sources:shutil.copy2(source,snapshot/source.name)
    protocol=dict(scope='NHANES HDL/SBP,n500/2000/8000,30original paired replicates each,m20n. Two inspected selection-pilot replicates plus28additional cases per group.',
        construction='Original Housing Gaussian-reference conditional DDPM class. Real-data boosted means and five-fold OOF residuals unchanged. Selected groups center/Cholesky-whiten the joint real OOF residual triple, fit the DDPM, and invert the transformation during sampling. All samplers retain fixed-small reverse variance.',
        selection='Balanced settings and success gate recorded in final_pilot/protocol.json and summary.json. All12 independently resampled pilot fits passed both-component four-diagnostic controls. The changed groups improved paired coefficient MSE; SBP n8000 remains an unchanged control.',
        prior_inspection='The two pilot reporting cases and earlier30-replicate outputs were inspected. Do not describe hyperparameter selection as untouched-test or independent. Report aggregate30 and separate additional28 results.',
        downstream='Original NHANES five-fold nuisance regressions,analysis seeds and paired real-training coefficient targets.',
        categorical_z_groups=c.read(SOURCE/'protocol.json')['categorical_z_groups'],source_sha256={str(x):c.sha(x) for x in sources},
        input_sha256={str(SOURCE/name):c.sha(SOURCE/name) for name in ['selections_frozen.json','analysis_manifest.json','summary.json']}|{str(PILOT/name):c.sha(PILOT/name) for name in ['protocol.json','summary.json','complete.json']},
        protected_sha256={str(x):c.sha(x) for x in paths},prepared_unix=time.time())
    c.atomic(RUN/'protocol.json',protocol);c.atomic(RUN/'RUN_STARTED.json',dict(explicit_conditional_full_run_authorized=True,pilot_success_gate_met=True,started_unix=time.time()))
    c.atomic(RUN/'status.json',dict(state='prepared',counts=dict(means=180,Z=0,inputs=0,response=0,analysis=0)))


def inputs(case):
    g,n,r=case;k=p.key(*case);path=RUN/'inputs'/f'{k}.npz';path.parent.mkdir(exist_ok=True)
    if path.with_suffix('.json').exists():return
    train,test,other=c.data(*case);held=np.vstack((test,other));models=joblib.load(RUN/'means'/k/'means.joblib');predict=lambda z:np.column_stack([m.predict(z) for m in models])
    with np.load(RUN/'means'/k/'residuals.npz') as d:res={name:d[name] for name in d.files}
    z=np.load(RUN/'Z'/p.zkey(n,r)/f'draws_g{g}.npz');td=res['train_residual'];hd=held[:,:3]-res['mean_test'];white=choice(g,n)['family']=='white'
    loc=td.mean(0) if white else np.zeros(3);center=td-loc;factor=np.linalg.cholesky(center.T@center/len(td)) if white else np.eye(3)
    transform=lambda x:np.linalg.solve(factor,(x-loc).T).T
    ti=np.random.default_rng(p.eval_seed(25,g,n,r,0)).choice(n,min(n,1000),replace=False);hi=np.random.default_rng(p.eval_seed(25,g,n,r,1)).choice(len(held),1000,replace=False)
    np.savez_compressed(path,train=train,held=held,test=test,other=other,train_target=td,deployed_target=res['train_deployed_residual'],held_target=hd,
        fit_target=transform(td),fit_held=transform(hd),fit_deployed=transform(res['train_deployed_residual']),residual_location=loc,residual_factor=factor,
        mean_train=res['mean_train'],mean_held=res['mean_test'],diagnostic_z=z['diagnostic'],release_z=z['release'],diagnostic_mean=predict(z['diagnostic']),release_mean=predict(z['release']),
        train_ids=ti,test_ids=hi,response_scale=train[:,:3].std(0))
    c.atomic(path.with_suffix('.json'),dict(input_sha256=c.sha(path)))


def analyze(case):
    from Simulations.nhanes_design.models import oof_means,coefficient
    from .nhanes_ddpm_full30_evaluate import diagnostics,support
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();g,n,r=case;k=p.key(*case);out=RUN/'analysis'/f'{k}.json';out.parent.mkdir(exist_ok=True)
    if out.exists():return
    started=time.time();spec=c.read(RUN/'analysis_manifest.json')[k];data=np.load(RUN/'models'/k/'draws.npz');q,release=data['generated'],data['release'];train,test,other=c.data(*case)
    if r<2:
        old=np.load(PILOT/k/'draws.npz');np.testing.assert_array_equal(release,old['release']);pred=np.load(PILOT/k/'downstream.npz')['predictions'];reuse='balanced_selection_pilot'
    elif g==2 and n==8000:
        with np.load(SOURCE/'analysis'/f'{k}.npz') as old:np.testing.assert_array_equal(release,old['matrix']);pred=old['predictions']
        reuse='unchanged_SBP_n8000_control'
    else:
        params=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{g-1}.json')['means'];pred=oof_means(release,params,spec['analysis_seed'])[0];reuse=None
    beta,gram=coefficient(release,None,spec['analysis_seed'],pred);rvec=release[:,:3]-pred;np.testing.assert_allclose(beta,np.linalg.lstsq(rvec[:,:2],rvec[:,2],rcond=None)[0],rtol=1e-10,atol=1e-12)
    np.savez_compressed(out.with_suffix('.npz'),matrix=release,predictions=pred)
    anchor=c.read(p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json');rd=diagnostics(case,train,test,other,q,release,anchor);zd=diagnostics(case,train[:,3:],test[:,3:],other[:,3:],q[:,3:],release[:,3:],anchor,True)
    model=c.read(RUN/'models'/k/'complete.json');zm=c.read(RUN/'Z'/p.zkey(n,r)/'complete.json')
    for d,native in [(rd,model['native']),(zd,zm['native'])]:d.update(train_mse=native['train_mse'],test_mse=native['test_mse'],mse_gap_percent=100*(native['test_mse']/native['train_mse']-1))
    target=np.array(spec['target_beta']);c.atomic(out,dict(g=g,dataset='nhanes',outcome=g-1,outcome_name=p.OUTCOMES[g],n=n,replication=r,m=20*n,method='conditional',
        estimate=beta.tolist(),target_beta=target.tolist(),mean_squared_coordinate_error=float(np.mean((beta-target)**2)),squared_coordinate_errors=((beta-target)**2).tolist(),
        release_seed=spec['release_seed'],analysis_seed=spec['analysis_seed'],gram=gram,response_diagnostics=rd,Z_diagnostics=zd,raw_conditional_mean=model['raw_conditional_mean'],
        physical_support=support(q,p.OUTCOMES[g]),physical_release_support=support(release,p.OUTCOMES[g]),selection_sha256=c.sha(RUN/'selections_frozen.json'),response_model_sha256=model['model_sha256'],Z_model_sha256=zm['model_sha256'],
        samples_sha256=c.sha(out.with_suffix('.npz')),explicitly_reused_pilot=r<2,reused_analysis=reuse,seconds=time.time()-started))


def worker(stage,case):
    logs=RUN/'worker_logs';logs.mkdir(exist_ok=True);label='_'.join(map(str,case));cpu=stage=='analysis'
    module='nhanes_balanced_ddpm_full30' if cpu else 'nhanes_balanced_ddpm_full30_gpu'
    with (logs/f'{stage}_{label}.log').open('a',encoding='utf-8') as log:subprocess.run([c.CPU if cpu else c.GPU,'-u','-m','Simulations.current_results.'+module,stage,*map(str,case)],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def rms_statistics(values):
    values=np.asarray(values,dtype=float);assert len(values)>=2 and np.isfinite(values).all()
    rms=float(np.sqrt(values.mean()));jack=np.sqrt((values.sum()-values)/(len(values)-1))
    return rms,float(np.sqrt((len(values)-1)/len(values)*np.sum((jack-jack.mean())**2)))


def export():
    from .nhanes_ddpm_full30_evaluate import export as original_export
    original_export()
    root=RUN/'tables'
    for name in ['nhanes_residual_diagnostics.tex','memorization_nhanes_combined.tex']:
        path=root/name;text=path.read_text();text=text.replace('original boosted-mean residual conditional DDPM','balanced boosted-mean residual conditional DDPM')
        text=text.replace('the conditional model noises the three OOF response residuals given clean real $Z$','the conditional model noises the three OOF response residual coordinates given clean real $Z$, after joint covariance whitening for the selected groups')
        path.write_text(text,encoding='utf-8')
    from .report import write_csv,statistics
    rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            for reps,label in [(range(30),'all30'),(range(2,30),'additional28')]:
                values=[c.read(RUN/'analysis'/f'{p.key(g,n,r)}.json')['mean_squared_coordinate_error'] for r in reps];rms,se=rms_statistics(values)
                rows.append(dict(outcome=p.OUTCOMES[g],n=n,scope=label,replications=len(values),MSE=float(np.mean(values)),MSE_MCSE=float(np.std(values,ddof=1)/np.sqrt(len(values))),RMS=rms,RMS_MCSE=se))
    write_csv(root/'nhanes_pilot_and_additional_results.csv',rows)


def run():
    prepare()
    if (RUN/'complete.json').exists():return
    pools={name:cf.ThreadPoolExecutor(max_workers=size) for name,size in [('gpu',3),('input',4),('analysis',8)]};running={};submitted=set();started=time.time()
    try:
        while True:
            for f,tag in list(running.items()):
                if f.done():f.result();running.pop(f)
            counts=dict(means=180,Z=sum((RUN/'Z'/p.zkey(*x)/'complete.json').exists() for x in p.ZCASES),response=sum((RUN/'models'/p.key(*x)/'complete.json').exists() for x in p.CASES),
                inputs=sum((RUN/'inputs'/f'{p.key(*x)}.json').exists() for x in p.CASES),analysis=sum((RUN/'analysis'/f'{p.key(*x)}.json').exists() for x in p.CASES))
            c.atomic(RUN/'status.json',dict(state='running',counts=counts,total_response_cases=180,total_Z_models=90,elapsed_seconds=time.time()-started,updated_unix=time.time()))
            if counts['analysis']==180:break
            for stage,pool_name,limit,tasks in [('response','gpu',3,p.CASES),('Z','gpu',3,p.ZCASES),('input','input',4,p.CASES),('analysis','analysis',8,p.CASES)]:
                slots=limit-sum(('gpu' if tag[0] in ['Z','response'] else tag[0])==pool_name for tag in running.values())
                for case in tasks:
                    if slots<=0:break
                    tag=(stage,case)
                    if tag in submitted:continue
                    if stage=='Z':marker=RUN/'Z'/p.zkey(*case)/'complete.json';ready=True
                    else:
                        g,n,r=case;k=p.key(*case);marker=RUN/'models'/k/'complete.json' if stage=='response' else RUN/('inputs' if stage=='input' else 'analysis')/f'{k}.json'
                        ready=(RUN/'inputs'/f'{k}.json').exists() if stage=='response' else (RUN/'Z'/p.zkey(n,r)/'complete.json').exists() if stage=='input' else (RUN/'models'/k/'complete.json').exists()
                    if marker.exists() or not ready:continue
                    f=pools[pool_name].submit(inputs,case) if stage=='input' else pools[pool_name].submit(worker,stage,case);running[f]=tag;submitted.add(tag);slots-=1
            if not running:raise RuntimeError('No runnable balanced NHANES tasks.')
            time.sleep(2)
        export();c.atomic(RUN/'status.json',dict(state='complete',counts=counts,total_response_cases=180,total_Z_models=90,completed_unix=time.time()))
    except Exception as error:c.atomic(RUN/'status.json',dict(state='failed',error=repr(error),updated_unix=time.time()));raise
    finally:
        for pool in pools.values():pool.shutdown(wait=True,cancel_futures=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','analysis','status']);parser.add_argument('case',nargs='*',type=int);args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.phase=='analysis':analyze(tuple(args.case))
        elif args.phase=='status':print(c.read(RUN/'status.json'))
        else:run()


if __name__=='__main__':main()
