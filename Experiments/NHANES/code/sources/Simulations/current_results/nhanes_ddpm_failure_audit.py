"""Diagnose conditional-generator coefficient errors without changing full30 outputs."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
from pathlib import Path
import subprocess
import time
import numpy as np
from . import conditional_diffusion_common as c
from . import nhanes_ddpm_full30 as p

RUN=c.ROOT/'nhanes_ddpm_failure_audit_20261124/run_v1'
PILOT=[(g,n,r) for g in [1,2] for n in [500,2000,8000] for r in [0,1]]
VARIANTS=['longer','whitened_selected','whitened_longer','gaussian_reference']


def moments(residual):
    a=residual.T@residual/len(residual);values,vectors=np.linalg.eigh(a[:2,:2]);beta=np.linalg.solve(a[:2,:2],a[:2,2])
    scale=np.sqrt(np.diag(a));corr=a/np.outer(scale,scale)
    return dict(beta=beta.tolist(),second_moment=a.tolist(),correlation=corr.tolist(),mean=residual.mean(0).tolist(),
        min_X_eigenvalue=float(values[0]),X_condition=float(values[-1]/values[0]),weak_X_direction=vectors[:,0].tolist())


def scan():
    RUN.mkdir(parents=True,exist_ok=True);records=[];started=time.time()
    for case in p.CASES:
        k=p.key(*case);out=RUN/'moments'/f'{k}.json'
        if out.exists():records.append(c.read(out));continue
        stored=c.read(p.RUN/'analysis'/f'{k}.json');target=np.array(stored['target_beta'])
        with np.load(p.RUN/'inputs'/f'{k}.npz') as data:
            a={name:data[name] for name in ['train_target','deployed_target','held_target','release_mean','response_scale']}
        with np.load(p.RUN/'analysis'/f'{k}.npz') as data:
            release=data['matrix'];downstream=data['predictions']
        stages={name:moments(value) for name,value in [('real_OOF',a['train_target']),('real_full_fit',a['deployed_target']),('real_heldout',a['held_target']),
            ('synthetic_raw',release[:,:3]-a['release_mean']),('synthetic_downstream',release[:,:3]-downstream)]}
        np.testing.assert_allclose(stages['synthetic_downstream']['beta'],stored['estimate'],rtol=1e-10,atol=1e-12)
        for stage in stages.values():stage['coefficient_MSE']=float(np.mean((np.array(stage['beta'])-target)**2))
        ref=np.array(stages['real_OOF']['second_moment']);sd=np.sqrt(np.diag(ref))
        for name in ['synthetic_raw','synthetic_downstream']:
            a0=np.array(stages[name]['second_moment']);stages[name]['relative_second_moment_error']=((a0-ref)/np.outer(sd,sd)).tolist()
        record=dict(g=case[0],n=case[1],replication=case[2],target=target.tolist(),stages=stages,
            downstream_mean_minus_generation_offset_MSE=np.mean(((downstream-a['release_mean'])/a['response_scale'])**2,0).tolist(),
            native=stored['response_diagnostics'],mean_risk=stored['raw_conditional_mean'])
        c.atomic(out,record);records.append(record)
    summary=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            rr=[r for r in records if r['g']==g and r['n']==n];row=dict(outcome=p.OUTCOMES[g],n=n,replicates=30)
            for name in rr[0]['stages']:
                errors=np.array([np.array(r['stages'][name]['beta'])-r['target'] for r in rr]);mean=errors.mean(0)
                row[name]=dict(MSE=float(np.mean(errors**2)),mean_error=mean.tolist(),squared_bias=float(np.mean(mean**2)),
                    variation=float(np.mean((errors-mean)**2)),mean_beta=np.mean([r['stages'][name]['beta'] for r in rr],0).tolist(),
                    mean_correlation=np.mean([r['stages'][name]['correlation'] for r in rr],0).tolist(),
                    mean_second_moment=np.mean([r['stages'][name]['second_moment'] for r in rr],0).tolist(),
                    mean_condition=float(np.mean([r['stages'][name]['X_condition'] for r in rr])))
            a=np.array([r['stages']['synthetic_downstream']['beta'] for r in rr]);b=np.array([r['stages']['synthetic_raw']['beta'] for r in rr])
            row['downstream_vs_raw_MSE']=float(np.mean((a-b)**2));row['mean_target']=np.mean([r['target'] for r in rr],0).tolist()
            row['worst_replicates']=[r['replication'] for r in sorted(rr,key=lambda r:r['stages']['synthetic_downstream']['coefficient_MSE'],reverse=True)[:5]]
            summary.append(row)
    c.atomic(RUN/'moment_summary.json',summary);c.atomic(RUN/'moments_complete.json',dict(cases=180,seconds=time.time()-started))
    for row in summary:print(row['outcome'],row['n'],{k:round(row[k]['MSE'],7) for k in row if isinstance(row[k],dict) and 'MSE' in row[k]},'post-vs-raw',round(row['downstream_vs_raw_MSE'],7),flush=True)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'protocol.json').exists():return
    protected={str(p.RUN/name):c.sha(p.RUN/name) for name in ['selections_frozen.json','summary.json','verification.json','analysis_manifest.json']}
    protocol=dict(started_unix=time.time(),scope='Posthoc diagnostic pilot: reporting replicates0/1, HDL/SBP, n500/2000/8000. No new full30 run, no replacement of accepted or staged results.',
        question='Locate the coefficient error in mean fitting, residual covariance generation, Z marginal weighting, or downstream nuisance regression. Test whether targeted residual-model fixes reduce it.',
        fixed='Same real observations, trained real-data boosted means, DDPM-generated Z releases, sample sizes m20n, response fitting seeds, downstream nuisance parameters and analysis seeds.',
        variants=dict(longer='Original residual DDPM with the same architecture/config/seed, trained to4000updates. Replay the original selected checkpoint exactly.',
            whitened_selected='Center and Cholesky-whiten the real OOF residual triple; fit the same conditional DDPM at its original selected update count; invert the transform when sampling.',
            whitened_longer='Same whitened fit continued to4000updates.',
            gaussian_reference='Draw a correlated Gaussian with mean/covariance estimated solely from real OOF residuals, independently of Z; add the same boosted means. This diagnostic baseline tests the residual second moments without a neural density fit.'),
        whitening='Use covariance with denominator n, Cholesky factor L, U=(R-mean)@inv(L.T). R=U@L.T+mean. This is fixed real-training preprocessing, not post-generation coefficient calibration. No coefficient target enters fitting.',
        conditional_checks='At256 real-heldout and256 generated Z contexts, draw128 residual triples each. Estimate the model-implied coefficient by averaged within-context sample covariances, canceling the conditional means. Report jackknife MCSE over16 context blocks. These are sampled fitted-model calculations, not known real-population quantities.',
        interpretation='Exploratory comparisons on previously inspected reporting replicates. Any improved pilot result needs separate development validation and full replication before adoption.',
        protected_sha256=protected)
    c.atomic(RUN/'protocol.json',protocol)
    for case in PILOT:
        k=p.key(*case);path=RUN/'inputs'/f'{k}.npz'
        with np.load(p.RUN/'inputs'/f'{k}.npz') as d:a={name:d[name] for name in d.files}
        r=a['train_target'];loc=r.mean(0);centered=r-loc;cov=centered.T@centered/len(r);factor=np.linalg.cholesky(cov)
        white=np.linalg.solve(factor,centered.T).T
        np.testing.assert_allclose(white.T@white/len(r),np.eye(3),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(white@factor.T+loc,r,rtol=1e-12,atol=1e-12)
        with np.load(p.RUN/'analysis'/f'{k}.npz') as d:prediction=d['predictions']
        ids=np.random.default_rng(c.seed(2026112491,*case)).choice(len(a['release_z']),256,replace=False)
        hi=np.random.default_rng(c.seed(2026112492,*case)).choice(len(a['held']),256,replace=False)
        a.update(whitened_target=white,residual_location=loc,residual_factor=factor,
            generated_context_ids=ids,generated_context_downstream_mean=prediction[ids],real_context_ids=hi)
        path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**a)
        gaussian=np.random.default_rng(c.seed(2026112493,*case)).standard_normal((20*case[1],3))@factor.T+loc
        folder=RUN/'variants/gaussian_reference'/k;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'release.npz',matrix=np.column_stack((gaussian+a['release_mean'],a['release_z'])))
        c.atomic(folder/'generated.json',dict(case=case,variant='gaussian_reference',fit_from_real_OOF_residuals_only=True))
    c.atomic(RUN/'prepared.json',dict(cases=12,variants=VARIANTS,created_unix=time.time()))


def subprocess_task(stage,case,variant=None):
    logs=RUN/'logs';logs.mkdir(exist_ok=True);label=p.key(*case)+(('_'+variant) if variant else '')
    module='nhanes_ddpm_failure_audit_gpu' if stage=='gpu' else 'nhanes_ddpm_failure_audit'
    args=list(map(str,case)) if stage=='gpu' else ['_evaluate',variant,*map(str,case)]
    with (logs/f'{stage}_{label}.log').open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU if stage=='gpu' else c.CPU,'-u','-m','Simulations.current_results.'+module,*args],cwd=c.SIM.parent,
            stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def evaluate(case,variant):
    from Simulations.nhanes_design.models import oof_means,coefficient
    k=p.key(*case);folder=RUN/'variants'/variant/k;out=folder/'analysis.json'
    if out.exists():return
    started=time.time();spec=c.read(p.RUN/'analysis_manifest.json')[k]
    release=np.load(folder/'release.npz')['matrix'];params=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{case[0]-1}.json')['means']
    prediction=oof_means(release,params,spec['analysis_seed'])[0];beta,gram=coefficient(release,None,spec['analysis_seed'],prediction)
    with np.load(RUN/'inputs'/f'{k}.npz') as a:
        raw=release[:,:3]-a['release_mean'];raw_stats=moments(raw)
    np.testing.assert_array_equal(release[:,3:],np.load(p.RUN/'inputs'/f'{k}.npz')['release_z'])
    target=np.array(spec['target_beta']);c.atomic(out,dict(g=case[0],n=case[1],replication=case[2],variant=variant,estimate=beta.tolist(),target=target.tolist(),
        MSE=float(np.mean((beta-target)**2)),raw_residual=raw_stats,gram=gram,seconds=time.time()-started))
    np.savez_compressed(folder/'downstream_predictions.npz',predictions=prediction)


def summarize():
    summary=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            base=[c.read(p.RUN/'analysis'/f'{p.key(g,n,r)}.json') for r in [0,1]]
            row=dict(outcome=p.OUTCOMES[g],n=n,replicates=2,original_MSE=float(np.mean([x['mean_squared_coordinate_error'] for x in base])))
            for v in VARIANTS:
                rows=[c.read(RUN/'variants'/v/p.key(g,n,r)/'analysis.json') for r in [0,1]]
                row[v+'_MSE']=float(np.mean([x['MSE'] for x in rows]))
            summary.append(row)
    c.atomic(RUN/'pilot_summary.json',summary)
    from .report import write_csv
    write_csv(RUN/'pilot_summary.csv',summary)
    for row in summary:print(row,flush=True)
    assert all(c.sha(path)==value for path,value in c.read(RUN/'protocol.json')['protected_sha256'].items())
    c.atomic(RUN/'pilot_complete.json',dict(cases=12,variants=4,completed_unix=time.time(),original_full30_results_unchanged=True))


def run():
    prepare()
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for done,value in enumerate(pool.map(lambda case:subprocess_task('gpu',case),PILOT),1):print('GPU pilot',done,12,flush=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(subprocess_task,'cpu',case,v) for case in PILOT for v in VARIANTS]
        for done,f in enumerate(cf.as_completed(futures),1):f.result();print('Pilot analysis',done,48,flush=True)
    summarize()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['scan','prepare','run','_evaluate','summarize']);parser.add_argument('rest',nargs='*');args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.phase=='_evaluate':evaluate(tuple(map(int,args.rest[1:])),args.rest[0])
        else:globals()[args.phase]()


if __name__=='__main__':main()
