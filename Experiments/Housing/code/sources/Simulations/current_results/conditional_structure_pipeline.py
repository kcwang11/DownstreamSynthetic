"""Observed Remedy 1 repair: fixed learned Z and validated residual responses."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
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
import joblib
import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern,WhiteKernel,ConstantKernel
import torch
from . import ar_experiment as old
from .full_autoregressive import FullAutoregressive,fit as fit_ar
from .conditional_structure_models import fit_means,fit_global,fit_neural,extract_marginal,draw_z,ConditionalStructureRelease

ROOT=old.ROOT;SIM=old.SIM;RUN=ROOT/'conditional_structure_revision/run_v1'
GROUPS=old.GROUPS
STAGES=[('Prepare paired data and reporting references',.02),('Fit development mean regressions and Z stages',.12),
        ('Bayesian response-model development search',.28),('Two-replication validation pilot',.08),
        ('Fit final conditional response generators',.15),('Analyze Remedy 1 releases at m=20n',.18),
        ('Paired generator memorization diagnostics',.12),('Audit, tables and manuscript',.05)]
TRIALS=16


def read(path):return old.read(path)
def sha(path):return old.sha(path)
def atomic(path,x):return old.atomic(path,x)
def seed(*parts):return old.seed(2026112249,*parts)
def key(g,n,r):return old.key(g,n,r)
def case_tasks():return [(g,n,r) for g in range(3) for n in [500,2000,8000] for r in range(30)]
def data(g,n,r):
    with np.load(RUN/'data'/f'final_{key(g,n,r)}.npz') as d:return [d[k] for k in ['train','test','other']]


def status(stage,done,total,start,initial=0,state='running'):
    rate=(time.time()-start)/(done-initial) if done>initial else None;fraction=done/max(1,total);weight=STAGES[stage][1]
    before=sum(w for _,w in STAGES[:stage]);overall=before+weight*fraction
    atomic(RUN/'status.json',dict(state=state,stage=STAGES[stage][0],completed=done,total=total,percent=100*fraction,
        overall_percent=100*overall,eta_seconds=rate*(total-done) if rate else None,
        overall_eta_seconds=(1-overall)*total*rate/weight if rate else None,updated_unix=time.time()))


def batch(stage,tasks,fn,done_path,workers):
    start=time.time();pending=[t for t in tasks if not done_path(t).exists()];done=len(tasks)-len(pending);initial=done
    status(stage,done,len(tasks),start,initial)
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=old.initialize) as pool:
        futures={pool.submit(fn,t):t for t in pending}
        for f in cf.as_completed(futures):
            result=f.result();done+=1;status(stage,done,len(tasks),start,initial)
            print(json.dumps(dict(stage=stage,completed=done,total=len(tasks),task=futures[f],seconds=result.get('seconds'))),flush=True)


def mean_configs(g,n):
    if not g:original=dict(max_iter=4000,learning_rate=.01,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.)
    else:
        from Simulations.nhanes_design import context as nc
        original=read(nc.RUN/f'selection/observed_{g-1}.json')['means'][0]
    legacy=read(ROOT/'conditional_revision/run_v1/selections_frozen.json')['choices'][f'g{g}_n{n}']['mean_config'] if n<8000 else original
    moderate=dict(max_iter=1000 if not g else 600,learning_rate=.03,max_leaf_nodes=15,min_samples_leaf=max(20 if not g else 50,n//100),l2_regularization=3.)
    smooth=dict(max_iter=300,learning_rate=.03,max_leaf_nodes=7,min_samples_leaf=max(50,n//40),l2_regularization=10.)
    return [original,legacy,moderate,smooth]


def candidate_pool(g,n):
    candidates=[]
    for m in range(4):
        for family,components in [('gaussian',1),('gmm',3)]:candidates.append(dict(mean=m,family=family,components=components,updates=0))
    if n<8000:
        previous=read(ROOT/'conditional_revision/run_v1/selections_frozen.json')['choices'][f'g{g}_n{n}']
        legacy=dict(previous['density_config']);updates=previous['updates']
    else:legacy=dict(width=128 if not g else 64,components=10 if not g else 5,dropout=0.,minimum_scale=.025,weight_decay=.0001,lr=.001,horizon=8000 if not g else 4000);updates=legacy['horizon']
    candidates.append(dict(mean=1,family='mdn',components=legacy['components'],updates=updates,neural=legacy,legacy=True))
    settings=[dict(width=32,components=3,dropout=.25,minimum_scale=.1,weight_decay=.01,lr=.001,horizon=4000),
              dict(width=32,components=1,dropout=.3,minimum_scale=.2,weight_decay=.01,lr=.001,horizon=4000),
              dict(width=64,components=5,dropout=.1,minimum_scale=.05,weight_decay=.001,lr=.001,horizon=4000)]
    for m in range(4):
        for d in settings:
            for u in [250,1000,4000]:candidates.append(dict(mean=m,family='mdn',components=d['components'],updates=u,neural=d))
    return candidates


def prepare():
    from Simulations.nhanes_design import context as nc
    from Simulations.real_data.data import load_california_housing_split
    path=RUN/'protocol.json'
    if path.exists():return read(path)
    start=time.time();status(0,0,1,start);RUN.mkdir(parents=True,exist_ok=True);(RUN/'data').mkdir(exist_ok=True)
    before=RUN/'before';before.mkdir(exist_ok=True)
    for p in [SIM.parent/'current_working_draft.tex',ROOT/'run_v1/tables/main_results.csv',ROOT/'run_v1/tables/coefficient_raw.csv',ROOT/'run_v1/tables/housing_observed.tex',ROOT/'run_v1/tables/nhanes_observed.tex',ROOT/'run_v1/tables/memorization_observed.tex',ROOT/'run_v1/tables/conditional_memorization_observed.tex']:
        if not (before/p.name).exists():shutil.copy2(p,before/p.name)
    reserved=read(ROOT/'conditional_revision/run_v1/protocol.json')['reserved'];full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z();nh=nc.load_data()
    hid=np.array(reserved['housing_development_indices']);extra=np.setdiff1d(np.arange(len(full)),hid)
    hid=np.concatenate((hid,np.random.default_rng(seed(1)).choice(extra,6000,replace=False)))
    nid=np.concatenate((nh['construction'],np.random.default_rng(seed(2)).choice(nh['pool'],6000,replace=False)))
    sources={};development=[];reporting=[];manifest=read(SIM/'real_data/results/ddpm_copying_full/manifest.json')
    for g in range(3):
        for n in [500,2000,8000]:
            pool=hid if not g else nid
            for s in range(3):
                order=np.random.default_rng(seed(3,s)).permutation(pool);ids=[order[:n],order[8000:9000],order[9000:10000]]
                arrays=[full[ix] for ix in ids] if not g else [nc.values(nh,ix,g-1) for ix in ids]
                target=RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz';np.savez_compressed(target,train=arrays[0],valid=arrays[1],reference=arrays[2]);sources[str(target)]=sha(target)
                item=dict(g=g,n=n,split=s,fitting_indices=ids[0].tolist(),validation_indices=ids[1].tolist(),reference_indices=ids[2].tolist());atomic(target.with_suffix('.json'),item);development.append(item)
            for r in range(30):
                original=np.load(old.RUN/'data'/f'final_{key(g,n,r)}.npz');train=original['train']
                if not g:
                    record=next(x for x in manifest if (x['experiment'],x['n'],x['replication'])==('housing',n,r));available=np.setdiff1d(np.arange(len(full)),np.union1d(hid,record['train_indices']))
                    assert len(available)>=4000
                    ix=np.random.default_rng(seed(4,n,r)).choice(available,4000,replace=False);held=full[ix]
                    reporting.append(dict(g=g,n=n,replication=r,indices=ix.tolist(),training_indices=record['train_indices'],available=len(available)))
                else:held=np.concatenate((original['test'],original['other']));reporting.append(dict(g=g,n=n,replication=r,source='Original4000-record NHANES reporting holdout, disjoint from construction and training pool'))
                target=RUN/'data'/f'final_{key(g,n,r)}.npz';np.savez_compressed(target,train=train,test=held[:2000],other=held[2000:]);sources[str(target)]=sha(target)
    snapshot=RUN/'source_snapshot/initial_pipeline.py';snapshot.parent.mkdir(exist_ok=True);shutil.copy2(__file__,snapshot)
    protocol=dict(scope='Observed Housing, NHANES HDL/SBP; m20n only; paired real-training targets;30 final replications',
        approach='Frozen previously fitted AR Z marginal plus fitted conditional means and a joint residual autoregression. No empirical conditioning-row sampler.',
        development='Three seeded partitions of a fixed10000-record nonreporting pool; actual n fitting records at all three n,1000 validation,1000 separate CT reference. The1000 validation records also supply independent real Q controls for CT. This tuning pool can overlap final training samples. It includes all earlier4000 development records.',
        references='Housing reporting:4000 real records per model outside the complete10000-record development pool and that model training IDs. NHANES:original4000 reporting holdout. References were examined in earlier work and are not described as untouched. DDPM and new conditional diagnostics use identical references and matched500 W1 selections.',
        housing_development_indices=hid.tolist(),nhanes_development_indices=nid.tolist(),development_sources=sources,
        development_groups=development,reporting_records=reporting,
        mean_candidates={f'g{g}_n{n}':mean_configs(g,n) for g in range(3) for n in [500,2000,8000]},
        response_candidates={f'g{g}_n{n}':candidate_pool(g,n) for g in range(3) for n in [500,2000,8000]},
        search='16 configurations per group: Gaussian/GMM residual baselines for all mean specifications and the exact earlier residual-MDN hyperparameters are mandatory. Additional candidates use Gaussian-process expected improvement on heldout outcome conditional-mean MSE. This is Bayesian search, not claimed to implement BOHB.',
        quality='Keep outcome conditional-mean MSE within10% of the best, then conditional energy score within max(2% of its best absolute value,one descriptive split SE). This uses common original response scales. NLL includes all target-scale Jacobians and is secondary selection evidence.',
        copying='Prefer candidates with no excess tolerance-match rate relative to heldout real controls and mean authors CT above the empirical fifth percentile of real-versus-real CT controls. This is an explicitly declared development convention, not a published acceptance cutoff or privacy guarantee. Among eligible candidates choose the best conditional NLL; within its descriptive split SE prefer simpler residual families, then outcome MSE. Do not minimize training-test gaps.',
        residual_assumptions='Global Gaussian/GMM residuals have exactly zero joint mean and are independent of Z: they preserve the fitted conditional means and model the joint OOF residual distribution. The Gaussian is a linear Gaussian residual autoregression. MDNs allow Z-dependent residual laws and require direct mean validation. These are alternative conditional models, not post-generation coefficient calibration.',
        no_coefficient_selection=True,replications=30,training_sizes=[500,2000,8000],development_splits=3,
        protected_main_nonR1_source_sha256=sha(ROOT/'run_v1/tables/coefficient_raw.csv'),
        fixed_Z_selection_sha256=sha(old.RUN/'selections_frozen.json'),
        sources={str(snapshot):sha(snapshot),str(ROOT/'conditional_structure_models.py'):sha(ROOT/'conditional_structure_models.py')},
        software=dict(python=sys.executable,numpy=np.__version__,torch=torch.__version__))
    atomic(path,protocol);status(0,1,1,start);return protocol


def mean_folder(t):g,n,s,m=t;return RUN/'means'/f'g{g}_n{n}_s{s}_m{m}'
def dev_z_folder(t):g,n,s=t;return RUN/'development_z'/f'g{g}_n{n}_s{s}'


def mean_task(t):
    g,n,s,m=t;start=time.time();folder=mean_folder(t);folder.mkdir(parents=True,exist_ok=True)
    d=np.load(RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz');train,valid,reference=[d[x] for x in ['train','valid','reference']]
    config=read(RUN/'protocol.json')['mean_candidates'][f'g{g}_n{n}'][m];means,residual=fit_means(train,config,seed(5,g,n,s))
    joblib.dump(dict(means=means,residual=residual,response_scale=train[:,:len(means)].std(0)),folder/'context.joblib')
    result=dict(g=g,n=n,split=s,mean_candidate=m,config=config,seconds=time.time()-start,context_sha256=sha(folder/'context.joblib'))
    atomic(folder/'complete.json',result);return result


def dev_z_task(t):
    g,n,s=t;start=time.time();folder=dev_z_folder(t);folder.mkdir(parents=True,exist_ok=True)
    matrix=np.load(RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz')['train'];choice=read(old.RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}']
    groups=[] if not g else read(old.RUN/'protocol.json')['groups']
    model=fit_ar(matrix,groups,choice['config'],seed(6,g,n,s),[choice['updates']]);model.save(folder/'joint_fitted.npz');extract_marginal(folder/'joint_fitted.npz').save(folder/'marginal.npz')
    z=draw_z(FullAutoregressive.load(folder/'marginal.npz'),4000,seed(7,g,n,s));np.savez_compressed(folder/'draws.npz',z=z)
    result=dict(task=t,seconds=time.time()-start,model_sha256=sha(folder/'marginal.npz'));atomic(folder/'complete.json',result);return result


def development_setup(workers):
    tasks=[(g,n,s,m) for g in range(3) for n in [500,2000,8000] for s in range(3) for m in range(4)]
    batch(1,tasks,mean_task,lambda t:mean_folder(t)/'complete.json',workers)
    tasks=[(g,n,s) for g in range(3) for n in [500,2000,8000] for s in range(3)]
    batch(1,tasks,dev_z_task,lambda t:dev_z_folder(t)/'complete.json',workers)


def energy(response,valid,scale,random_seed):
    k=response.k;z=valid[:,k:];scores=[]
    for j in range(4):
        a=response.given_z(z,seed(random_seed,j,0))[:,:k];c=response.given_z(z,seed(random_seed,j,1))[:,:k]
        scores.append(float((np.linalg.norm((a-valid[:,:k])/scale,axis=1)-.5*np.linalg.norm((a-c)/scale,axis=1)).mean()))
    return float(np.mean(scores))


def reference_context(g,n,s):
    from Simulations.real_data.published_copying import partition,reference_score
    path=RUN/'reference_controls'/f'g{g}_n{n}_s{s}.joblib';path.parent.mkdir(exist_ok=True)
    if path.exists():return joblib.load(path)
    d=np.load(RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz');train,valid,reference=[d[x] for x in ['train','valid','reference']]
    loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.);a,b=(train-loc)/sd,(reference-loc)/sd
    km,tl,pl,history=partition(a,b,seed(8,g,n,s));null=[]
    for j in range(16):
        ix=np.random.default_rng(seed(9,g,n,s,j)).choice(len(valid),500,replace=False);q=(valid[ix]-loc)/sd
        null.append(reference_score(a,b,q,tl,pl,km.predict(q))['ct'])
    result=dict(loc=loc,sd=sd,train=a,reference=b,km=km,tl=tl,pl=pl,null_ct=null,history=history)
    joblib.dump(result,path);return result


def trial(g,n,c):
    from Simulations.real_data.published_copying import reference_score
    from Simulations.real_data.recording_precision_lookup import physical,interval_mask
    candidate=candidate_pool(g,n)[c];rows=[]
    for s in range(3):
        folder=RUN/'development'/f'g{g}_n{n}_c{c}_s{s}';folder.mkdir(parents=True,exist_ok=True);result_path=folder/'metrics.json'
        if result_path.exists():rows.append(read(result_path));continue
        start=time.time();d=np.load(RUN/'data'/f'dev_g{g}_n{n}_s{s}.npz');train,valid,reference=[d[x] for x in ['train','valid','reference']]
        context=joblib.load(mean_folder((g,n,s,candidate['mean']))/'context.joblib');means,residual,scale=[context[x] for x in ['means','residual','response_scale']]
        if candidate['family']=='mdn':response=fit_neural(means,residual,train,scale,candidate['neural'],seed(10,g,n,s,c),[candidate['updates']])[candidate['updates']]
        else:response=fit_global(means,residual,scale,candidate['components'],seed(10,g,n,s,c))
        joblib.dump(response,folder/'response.joblib');scores=[response.score(x) for x in [train,valid]]
        z=np.load(dev_z_folder((g,n,s))/'draws.npz')['z'];q=response.given_z(z,seed(11,g,n,s));np.savez_compressed(folder/'generated.npz',generated=q)
        ref=reference_context(g,n,s);cq=(q-ref['loc'])/ref['sd']
        ct=[reference_score(ref['train'],ref['reference'],block,ref['tl'],ref['pl'],ref['km'].predict(block))['ct'] for block in np.split(cq,8)]
        dataset,outcome=GROUPS[g];tp,vp,qp=[physical(x,dataset,outcome) for x in [train,valid,q]]
        result=dict(g=g,n=n,split=s,candidate=c,family=candidate['family'],mean_candidate=candidate['mean'],updates=candidate['updates'],
            train_y_mse=float(scores[0]['mse'][:,-1].mean()),validation_y_mse=float(scores[1]['mse'][:,-1].mean()),
            train_mse=float(scores[0]['mse'].mean()),validation_mse=float(scores[1]['mse'].mean()),
            train_nll=float(scores[0]['nll'].mean()),validation_nll=float(scores[1]['nll'].mean()),
            validation_energy=energy(response,valid,scale,seed(12,g,n,s)),ct_mean=float(np.mean(ct)),ct_draws=ct,null_ct=ref['null_ct'],
            tolerance_matches=int(interval_mask(tp,qp,dataset,outcome).sum()),validation_tolerance_matches=int(interval_mask(tp,vp,dataset,outcome).sum()),
            generated_records=4000,validation_records=len(valid),response_sha256=sha(folder/'response.joblib'),seconds=time.time()-start)
        atomic(result_path,result);rows.append(result)
    result=dict(candidate=c,spec=candidate)
    for name in ['train_y_mse','validation_y_mse','train_mse','validation_mse','train_nll','validation_nll','validation_energy','ct_mean']:
        result[name]=float(np.mean([x[name] for x in rows]));result[name+'_se']=float(np.std([x[name] for x in rows],ddof=1)/np.sqrt(3))
    result['tolerance_matches']=sum(x['tolerance_matches'] for x in rows);result['validation_tolerance_matches']=sum(x['validation_tolerance_matches'] for x in rows)
    result['null_ct_floor']=float(np.quantile(np.concatenate([x['null_ct'] for x in rows]),.05))
    return result


def vector(candidate):
    v=[float(candidate['mean']==m) for m in range(4)]+[float(candidate['family']==f) for f in ['gaussian','gmm','mdn']]
    d=candidate.get('neural',{});v += [np.log2(d.get('width',32))/8,np.log2(candidate['components']+1)/5,d.get('dropout',0),d.get('minimum_scale',.1),np.log10(d.get('weight_decay',.01))/5,np.log2(candidate['updates']+1)/14]
    return v


def development_group(t):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    g,n=t;start=time.time();folder=RUN/'search'/f'g{g}_n{n}';folder.mkdir(parents=True,exist_ok=True);pool=candidate_pool(g,n);observed=[]
    initial=list(range(9))
    for iteration in range(TRIALS):
        path=folder/f'trial_{iteration}.json'
        if path.exists():observed.append(read(path));continue
        if iteration<len(initial):c=initial[iteration]
        else:
            used={x['candidate'] for x in observed};remaining=[c for c in range(len(pool)) if c not in used]
            x=np.array([vector(pool[v['candidate']]) for v in observed]);y=np.array([v['validation_y_mse'] for v in observed])
            noise=np.array([max(v['validation_y_mse_se']**2,1e-8) for v in observed]);normalizer=max(float(y.std()),1e-6)
            gp=GaussianProcessRegressor(kernel=ConstantKernel(1.,(1e-3,1e3))*Matern(np.ones(x.shape[1]),nu=2.5)+WhiteKernel(1e-5,(1e-8,.1)),alpha=noise/(normalizer**2),normalize_y=True,random_state=seed(13,g,n,iteration),n_restarts_optimizer=0)
            with warnings.catch_warnings():warnings.simplefilter('ignore',ConvergenceWarning);gp.fit(x,y)
            mean,sd=gp.predict(np.array([vector(pool[c]) for c in remaining]),return_std=True);sd=np.maximum(sd,1e-10);improve=y.min()-mean;z=improve/sd
            ei=improve*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi);c=remaining[int(np.argmax(ei))]
        result=trial(g,n,c);atomic(path,result);observed.append(result)
        atomic(folder/'progress.json',dict(completed=len(observed),total=TRIALS,g=g,n=n,updated_unix=time.time()))
    best=min(x['validation_y_mse'] for x in observed);eligible=[x for x in observed if x['validation_y_mse']<=1.1*best]
    e=min(eligible,key=lambda x:x['validation_energy']);elimit=e['validation_energy']+max(.02*abs(e['validation_energy']),e['validation_energy_se'])
    eligible=[x for x in eligible if x['validation_energy']<=elimit]
    clear=[x for x in eligible if x['ct_mean']>=x['null_ct_floor'] and x['tolerance_matches']/12000<=x['validation_tolerance_matches']/3000]
    if clear:eligible=clear
    else:
        closest=max(x['ct_mean']-x['null_ct_floor'] for x in eligible);eligible=[x for x in eligible if x['ct_mean']-x['null_ct_floor']>=closest-1e-12]
    best_density=min(eligible,key=lambda x:x['validation_nll']);limit=best_density['validation_nll']+best_density['validation_nll_se'];eligible=[x for x in eligible if x['validation_nll']<=limit]
    order={'gaussian':0,'gmm':1,'mdn':2};chosen=min(eligible,key=lambda x:(order[x['spec']['family']],x['validation_y_mse']))
    result=dict(g=g,n=n,choice=chosen,all_candidates=observed,mean_config=mean_configs(g,n)[chosen['spec']['mean']],
        y_mse_limit=1.1*best,energy_limit=elimit,copying_control_comparable=bool(clear),seconds=time.time()-start)
    atomic(folder/'complete.json',result);return result


def freeze():
    from .conditional_memorization import write_csv
    choices={};rows=[]
    for g in range(3):
        for n in [500,2000,8000]:
            value=read(RUN/'search'/f'g{g}_n{n}/complete.json');choices[f'g{g}_n{n}']=value
            rows += [dict(g=g,n=n,selected=x['candidate']==value['choice']['candidate'],**{k:v for k,v in x.items() if k!='spec'}) for x in value['all_candidates']]
    write_csv(RUN/'development_summary.csv',rows)
    implementation={}
    for name in ['conditional_structure_pipeline.py','conditional_structure_models.py','conditional_structure_finish.py','conditional_structure_verify.py']:
        source=ROOT/name;target=RUN/'source_snapshot'/name
        if not target.exists():shutil.copy2(source,target)
        assert sha(source)==sha(target)
        implementation[str(target)]=sha(target)
    result=dict(choices=choices,protocol_sha256=sha(RUN/'protocol.json'),implementation_sha256=implementation,selection_before_final_coefficients=not bool(list((RUN/'cells').glob('*.json'))),
        source_sha256={str(p):sha(p) for p in (RUN/'search').glob('*/trial_*.json')},frozen_unix=time.time())
    path=RUN/'selections_frozen.json'
    if path.exists():assert read(path)['choices']==choices
    else:atomic(path,result)


def launch(workers):
    for command in ['prepare','setup','develop','freeze','pilot','final','downstream','diagnostics','export']:
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/f'{command}.log').open('a',encoding='utf-8') as stream:
            process=subprocess.run([sys.executable,'-u','-m','Simulations.current_results.conditional_structure_pipeline',command,'--workers',str(workers)],stdout=stream,stderr=subprocess.STDOUT)
        if process.returncode:
            value=read(RUN/'status.json');value.update(state='failed',error=f'{command} failed; see {RUN/command}.log');atomic(RUN/'status.json',value);raise RuntimeError(value['error'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','setup','develop','freeze','pilot','final','downstream','diagnostics','export','launch']);parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();old.initialize()
    if args.command=='prepare':prepare()
    elif args.command=='setup':development_setup(args.workers)
    elif args.command=='develop':batch(2,[(g,n) for g in range(3) for n in [500,2000,8000]],development_group,lambda t:RUN/'search'/f'g{t[0]}_n{t[1]}/complete.json',min(args.workers,9))
    elif args.command=='freeze':freeze()
    elif args.command in ['pilot','final','downstream','diagnostics','export']:
        from .conditional_structure_finish import execute
        execute(args.command,args.workers)
    else:launch(args.workers)


if __name__=='__main__':
    from Simulations.current_results.conditional_structure_pipeline import main as canonical_main
    canonical_main()
