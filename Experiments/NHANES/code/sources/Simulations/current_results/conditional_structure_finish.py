"""Frozen-model fitting, paired downstream analysis and reporting for Remedy 1."""
import time
import joblib
import numpy as np
from . import conditional_structure_pipeline as run
from .conditional_structure_models import fit_means,fit_global,fit_neural,extract_marginal,draw_z,ConditionalStructureRelease
from . import conditional_memorization as legacy
from .full_autoregressive import FullAutoregressive
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.observed_memorization_w1 import exact_w1
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,PROFILES


def folder(t):return run.RUN/'models'/run.key(*t)
def diagnostic_folder(t,family='conditional'):return run.RUN/'diagnostics'/family/run.key(*t)


def fit_final(t):
    g,n,r=t;start=time.time();target=folder(t);target.mkdir(parents=True,exist_ok=True)
    if (target/'complete.json').exists():return run.read(target/'complete.json')
    train=run.data(*t)[0];selection=run.read(run.RUN/'selections_frozen.json');choice=selection['choices'][f'g{g}_n{n}'];c=choice['choice']['spec']
    means,residual=fit_means(train,choice['mean_config'],run.seed(20,g,n,r));scale=train[:,:len(means)].std(0)
    if c['family']=='mdn':response=fit_neural(means,residual,train,scale,c['neural'],run.seed(21,g,n,r),[c['updates']])[c['updates']]
    else:response=fit_global(means,residual,scale,c['components'],run.seed(21,g,n,r))
    joblib.dump(response,target/'response.joblib')
    source=run.old.RUN/'models'/run.key(*t)/'model.npz';marginal=extract_marginal(source);marginal.save(target/'marginal.npz')
    k=len(means);np.testing.assert_array_equal(draw_z(marginal,200,713),FullAutoregressive.load(source).generate(200,713)[:,k:])
    wrapper=ConditionalStructureRelease(str(target/'marginal.npz'),str(target/'response.joblib'));joblib.dump(wrapper,target/'conditional.joblib')
    record=dict(g=g,n=n,replication=r,config=c,mean_config=choice['mean_config'],training_sha256=legacy.fingerprint(train),
        model_sha256=run.sha(target/'conditional.joblib'),response_sha256=run.sha(target/'response.joblib'),marginal_sha256=run.sha(target/'marginal.npz'),
        marginal_source=str(source),marginal_source_sha256=run.sha(source),selection_sha256=run.sha(run.RUN/'selections_frozen.json'),seconds=time.time()-start)
    run.atomic(target/'complete.json',record);return record


def draw(generator,dataset,size,seed):
    assert isinstance(generator,ConditionalStructureRelease),'Empirical conditioning-row generators are forbidden'
    return generator.generate(size,seed)


def downstream(t):
    from . import conditional_retune as previous
    from .conditional_downstream import evaluate
    previous.RUN=run.RUN;legacy.draw=draw
    return evaluate(t)


def ddpm_samples(t):
    g,n,r=t;dataset,outcome=run.GROUPS[g]
    if not g:path=legacy.OLD/f'ddpm_copying_full/cases/housing_n{n}_rep{r}_draws.npz';field='synthetic'
    elif n<8000:path=run.SIM/f'observed_revision/run_v1/diagnostics/{outcome}_n{n}_r{r}/samples.npz';field='generated'
    else:path=legacy.OLD/f'observed_ddpm_diagnostics/nhanes_cases/{outcome}_n{n}_rep{r}.npz';field='generated'
    with np.load(path) as d:q=d[field].copy()
    assert len(q)==20000
    return q,path


def evaluate(t,family='conditional'):
    g,n,r=t;start=time.time();target=diagnostic_folder(t,family);target.mkdir(parents=True,exist_ok=True)
    if (target/'metrics.json').exists():return run.read(target/'metrics.json')
    dataset,outcome=run.GROUPS[g];train,test,other=run.data(*t);held=np.concatenate((test,other));k=2 if not g else 3
    if family=='conditional':
        response=joblib.load(folder(t)/'response.joblib');wrapper=joblib.load(folder(t)/'conditional.joblib');generation_seed=legacy.seed(g,n,r,0)
        q=draw(wrapper,dataset,20000,generation_seed);scores=[response.score(a) for a in [train,held]]
        model_source=folder(t)/'response.joblib';tm,vm=[s['mse'] for s in scores];tn,vn=[s['nll'] for s in scores]
    else:
        q,model_source=ddpm_samples(t);generation_seed=None
        from .report import csv_rows
        old=next(x for x in csv_rows(run.RUN/'before/memorization_models.csv') if (x['dataset'],int(x['n']),int(x['replication']),x['outcome'])==(dataset,n,r,outcome))
        tm=np.array([float(old['train_mse'])]);tn=vn=np.array([np.nan])
        if not g:
            losses=run.read(run.RUN/'ddpm_reporting_mse'/f'n{n}_r{r}.json');vm=np.array([losses['test_mse']])
        else:vm=np.array([float(old['test_mse'])])
    loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.);a,b,c=[(x-loc)/sd for x in [train,test,q]]
    partitions=run.read(legacy.OLD/'published_copying_observed/partitions.json')
    ps=next(x['seed'] for x in partitions if (x['stage'],x['dataset'],x['outcome'],x['n'],x['replication'])==('original',dataset,outcome,n,r))
    km,tl,pl,history=partition(a,b,ps);ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(c,10)]
    w=[]
    for j in range(3):
        ix=[np.random.default_rng(legacy.seed(g,n,r,10+j,i)).choice(len(x),500,replace=False) for i,x in enumerate([train,test,q])]
        x,y,z=[v[i] for v,i in zip([train,test,q],ix)]
        w.append(dict(train_w1=exact_w1(x,z,dataset),test_w1=exact_w1(y,z,dataset),indices=[i.tolist() for i in ix]))
    tp,hp,qp=[physical(x,dataset,outcome) for x in [train,held,q]]
    counts={p:dict(generated=int(interval_mask(tp,qp,dataset,outcome,f).sum()),heldout=int(interval_mask(tp,hp,dataset,outcome,f).sum())) for p,f in PROFILES.items()}
    np.savez_compressed(target/'samples.npz',generated=q,train_mse=tm,test_mse=vm,train_nll=tn,test_nll=vn)
    zset=set(map(tuple,train[:,k:]));record=dict(dataset=dataset,outcome=outcome,g=g,n=n,replication=r,family=family,
        train_mse=float(tm.mean()),test_mse=float(vm.mean()),relative_mse_gap_percent=float(100*(vm.mean()/tm.mean()-1)),
        train_nll=float(tn.mean()) if family=='conditional' else None,test_nll=float(vn.mean()) if family=='conditional' else None,
        nll_gap=float(vn.mean()-tn.mean()) if family=='conditional' else None,
        train_mse_by_factor=tm.mean(0).tolist(),test_mse_by_factor=vm.mean(0).tolist(),
        train_w1=float(np.mean([x['train_w1'] for x in w])),test_w1=float(np.mean([x['test_w1'] for x in w])),ct_mean=float(np.mean(ct)),ct_draws=ct,
        partition_seed=ps,partition_cells=km.n_clusters,partition_history=history,w1_sampling=w,
        tolerance_matches=counts['primary']['generated'],generated_records_searched=20000,heldout_tolerance_matches=counts['primary']['heldout'],heldout_records_searched=len(held),tolerance_sensitivity=counts,
        generated_training_z_fraction=float(np.mean([tuple(z) in zset for z in q[:,k:]])),heldout_training_z_fraction=float(np.mean([tuple(z) in zset for z in held[:,k:]])),
        model_path=str(model_source),model_sha256=run.sha(model_source),training_sha256=legacy.fingerprint(train),test_sha256=legacy.fingerprint(held),
        samples_source=str(target/'samples.npz'),samples_sha256=run.sha(target/'samples.npz'),generation_seed=generation_seed,
        selection_sha256=run.sha(run.RUN/'selections_frozen.json'),fully_generated_Z=True,empirical_Z_resampling=False,seconds=time.time()-start)
    if family=='conditional':
        record['train_y_mse']=float(scores[0]['mse'][:,-1].mean());record['test_y_mse']=float(scores[1]['mse'][:,-1].mean())
        record['test_energy']=run.energy(response,held, response.response_scale,run.seed(22,g,n,r))
    run.atomic(target/'metrics.json',record);return record


def ddpm_evaluate(t):return evaluate(t,'ddpm')


def pilot_task(t):
    start=time.time();fit_final(t);record=evaluate(t)
    assert np.isfinite([record[k] for k in ['train_mse','test_mse','train_w1','test_w1','ct_mean','test_energy']]).all()
    record=dict(record,seconds=time.time()-start)
    return record


def execute(command,workers):
    tasks=run.case_tasks()
    if command=='pilot':
        tasks=[t for t in tasks if t[2]<2]
        run.batch(3,tasks,pilot_task,lambda t:diagnostic_folder(t)/'metrics.json',workers)
        run.atomic(run.RUN/'pilot_complete.json',dict(models=18,selection_frozen=True,no_pilot_coefficient_selection=True))
    elif command=='final':run.batch(4,tasks,fit_final,lambda t:folder(t)/'complete.json',workers)
    elif command=='downstream':
        cases=[(*t,20*t[1]) for t in tasks];run.batch(5,cases,downstream,lambda t:run.RUN/'cells'/f'{run.key(*t[:3])}_m{t[3]}.json',workers)
    elif command=='diagnostics':
        verify_reference();run.batch(6,tasks,evaluate,lambda t:diagnostic_folder(t)/'metrics.json',workers)
        from .conditional_structure_reporting_loss import compute
        compute()
        run.batch(6,tasks,ddpm_evaluate,lambda t:diagnostic_folder(t,'ddpm')/'metrics.json',workers)
    else:
        from .conditional_structure_export import main
        main()
