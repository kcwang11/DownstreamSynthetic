"""CPU preparation, frozen selection and paired analysis for the DDPM pilot."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
from dataclasses import dataclass
from pathlib import Path
import time
import shutil
import joblib
import numpy as np
from . import conditional_diffusion_common as c
from . import conditional_structure_pipeline as prior
from . import conditional_memorization as legacy
from .conditional_diffusion_models import NeuralMeans
from .conditional_diffusion_pilot import initialize
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,PROFILES
from Simulations.real_data.observed_memorization_w1 import exact_w1


def z_select():
    choices={};allrows=[]
    for d in [0,1]:
        for n in [500,2000,8000]:
            rows=[c.read(c.RUN/'z_development'/f'd{d}_n{n}_c{i}/u{u}.json') for i in range(2) for u in c.DIFFUSION_CHECKPOINTS]
            choices[f'd{d}_n{n}']=min(rows,key=lambda a:a['validation_energy']);allrows+=rows
    c.atomic(c.RUN/'z_choices_frozen.json',dict(choices=choices,frozen_unix=time.time(),criterion='Minimum development distribution energy; no pilot records or coefficients'))
    c.atomic(c.RUN/'z_development_summary.json',allrows)


def boosted_dev(g,n):
    choice=c.read(c.RUN/'mean_choices_frozen.json')['choices'][f'g{g}_n{n}']['boosted'];models=[];residual=[]
    for j,candidate in enumerate(choice['candidates']):
        context=joblib.load(prior.mean_folder((g,n,0,candidate))/'context.joblib');models.append(context['means'][j]);residual.append(context['residual'][:,j])
    return models,np.column_stack(residual)


def predictor(g,n,r,family,phase):
    if family=='boosted':
        if phase=='dev':models,residual=boosted_dev(g,n);return lambda z:np.column_stack([m.predict(z) for m in models]),residual,None
        folder=c.mean_folder(g,n,r,'boosted');models=joblib.load(folder/'means.joblib');model=lambda z:np.column_stack([m.predict(z) for m in models])
    else:
        folder=c.RUN/'nn_contexts'/phase/c.key(g,n,r);model=NeuralMeans.load(folder/'full.npz').predict
    with np.load(folder/'residuals.npz') as a:arrays={k:a[k].copy() for k in a.files}
    return model,arrays['train_residual'],arrays


def dev_inputs():
    choices=c.read(c.RUN/'z_choices_frozen.json')['choices']
    for g in range(3):
        for n in [500,2000,8000]:
            train,valid,_=c.dev(g,n);k=c.k(g);d=int(g>0);ch=choices[f'd{d}_n{n}'];z=np.load(c.RUN/'z_development'/f'd{d}_n{n}_c{ch["candidate"]}/u{ch["updates"]}_draws.npz')['generated'];ids=np.random.default_rng(c.seed(30,g,n)).choice(len(valid),512,replace=False);ez=np.tile(valid[ids,k:],(4,1))
            for variant in c.VARIANTS:
                path=c.RUN/'dev_inputs'/variant/f'g{g}_n{n}.npz';path.parent.mkdir(parents=True,exist_ok=True)
                if variant=='direct':target=train[:,:k];vt=valid[:,:k];fresh=np.zeros((len(z),k));em=np.zeros((len(ez),k))
                else:
                    model,target,_=predictor(g,n,0,'boosted' if variant=='boosted_residual' else 'nn','dev');vt=valid[:,:k]-model(valid[:,k:]);fresh=model(z);em=model(ez)
                np.savez_compressed(path,train_target=target,train_z=train[:,k:],validation_target=vt,validation_z=valid[:,k:],fresh_z=z,fresh_mean=fresh,energy_z=ez,energy_mean=em,energy_truth=valid[ids,:k],response_scale=train[:,:k].std(0))
    c.atomic(c.RUN/'dev_inputs_complete.json',dict(inputs=27,source_sha256=c.sha(c.RUN/'mean_choices_frozen.json')))


def conditional_select_task(task):
    g,n,variant=task;train,valid,_=c.dev(g,n);dataset,outcome=c.GROUPS[g];ref=prior.reference_context(g,n,0);tp,vp=[physical(x,dataset,outcome) for x in [train,valid]];real_matches=int(interval_mask(tp,vp,dataset,outcome).sum());rows=[]
    for candidate in range(2):
        for u in c.DIFFUSION_CHECKPOINTS:
            folder=c.RUN/'conditional_development'/variant/f'g{g}_n{n}_c{candidate}';row=c.read(folder/f'u{u}.json');q=np.load(folder/f'u{u}_draws.npz')['generated'];normalized=(q-ref['loc'])/ref['sd'];scores=[reference_score(ref['train'],ref['reference'],block,ref['tl'],ref['pl'],ref['km'].predict(block))['ct'] for block in np.split(normalized,8)]
            matches=int(interval_mask(tp,physical(q,dataset,outcome),dataset,outcome).sum());floor=float(np.quantile(ref['null_ct'],.05));row.update(ct_mean=float(np.mean(scores)),ct_draws=scores,null_ct_floor=floor,tolerance_matches=matches,validation_tolerance_matches=real_matches,generated_records=len(q),validation_records=len(valid));row['copying_control_comparable']=row['ct_mean']>=floor and matches/len(q)<=real_matches/len(valid);rows.append(row)
    best=min(x['validation_energy'] for x in rows);eligible=[x for x in rows if x['validation_energy']<=best+.05*abs(best)];clear=[x for x in eligible if x['copying_control_comparable']];chosen=min(clear or eligible,key=lambda a:a['validation_energy']);value=dict(choice=chosen,candidates=rows,energy_limit=best+.05*abs(best),copying_control_comparable=bool(clear))
    c.atomic(c.RUN/'conditional_selection'/f'g{g}_n{n}_{variant}.json',value);return value


def conditional_select(workers):
    tasks=[(g,n,v) for g in range(3) for n in [500,2000,8000] for v in c.VARIANTS];batch('conditional_selection',tasks,conditional_select_task,workers)
    values={f'g{g}_n{n}_{v}':c.read(c.RUN/'conditional_selection'/f'g{g}_n{n}_{v}.json')['choice'] for g,n,v in tasks}
    sources={}
    for source in c.ROOT.glob('conditional_diffusion_*.py'):
        target=c.RUN/'source_snapshot'/source.name;shutil.copy2(source,target);sources[str(source)]=c.sha(source)
    c.atomic(c.RUN/'selections_frozen.json',dict(conditional=values,means=c.read(c.RUN/'mean_choices_frozen.json'),z=c.read(c.RUN/'z_choices_frozen.json'),frozen_unix=time.time(),no_pilot_coefficients_used=True,selection_before_any_pilot_coefficients=not bool(list((c.RUN/'analysis').glob('*/cells/*.json'))),protocol_sha256=c.sha(c.RUN/'protocol.json'),evaluation_addendum_sha256=c.sha(c.RUN/'evaluation_addendum.json'),source_sha256=sources))


def pilot_input_task(task):
    g,n,r=task;train,test,other=c.data(g,n,r);held=np.concatenate((test,other));k=c.k(g);zdir=c.RUN/'z_draws'/c.key(g,n,r);zd=np.load(zdir/'diagnostic.npz')['z'];zr=np.load(zdir/'release.npz')['z'];ids=np.random.default_rng(c.seed(31,g,n,r)).choice(len(held),1000,replace=False);tids=np.random.default_rng(c.seed(32,g,n,r)).choice(len(train),min(1000,len(train)),replace=False);ez=np.tile(held[ids,k:],(4,1));tz=np.tile(train[tids,k:],(4,1));checks={}
    for variant in c.VARIANTS:
        if variant=='direct':target=deployed=train[:,:k];tt=held[:,:k];dm=np.zeros((len(zd),k));rm=np.zeros((len(zr),k));em=np.zeros((len(ez),k));tm=np.zeros((len(tz),k))
        else:
            family='boosted' if variant=='boosted_residual' else 'nn';model,target,arrays=predictor(g,n,r,family,'pilot');deployed=arrays['train_deployed_residual'];tt=held[:,:k]-arrays['mean_test'];dm=model(zd);rm=model(zr);em=model(ez);tm=model(tz);replayed=model(train[:min(n,100),k:]);maxerr=float(np.max(np.abs(replayed-arrays['mean_train'][:len(replayed)])));assert maxerr<1e-4,maxerr;checks[family]=dict(cpu_gpu_prediction_max_error=maxerr)
        path=c.input_path(g,n,r,variant);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,train_target=target,train_deployed_target=deployed,test_target=tt,train_z=train[:,k:],test_z=held[:,k:],diagnostic_z=zd,diagnostic_mean=dm,release_z=zr,release_mean=rm,energy_z=ez,energy_mean=em,energy_truth=held[ids,:k],mean_train_z=tz,mean_train_offset=tm,mean_train_truth=train[tids,:k],response_scale=train[:,:k].std(0))
    c.atomic(c.RUN/'input_checks'/f'{c.key(g,n,r)}.json',checks);return dict(g=g,n=n,r=r)


def fidelity_references():
    protocol=c.read(c.SOURCE/'protocol.json');records=protocol['reporting_records']
    for g,n,r in c.cases():
        path=c.RUN/'fidelity_references'/f'{c.key(g,n,r)}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():continue
        train,test,other=c.data(g,n,r);held=np.concatenate((test,other));info=dict(g=g,n=n,replication=r)
        if not g:
            from Simulations.real_data.data import load_california_housing_split
            full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z();row=next(a for a in records if (a['g'],a['n'],a['replication'])==(g,n,r));ti=row['training_indices'];hi=row['indices'];np.testing.assert_array_equal(full[ti],train);np.testing.assert_array_equal(full[hi],held);exclude=set(ti+hi+protocol['housing_development_indices']);pool=np.array([i for i in range(len(full)) if i not in exclude]);extra=np.random.default_rng(c.seed(32,g,n,r)).choice(pool,1000,replace=False);held=np.concatenate((held,full[extra]));info.update(reference_indices=hi+extra.tolist(),training_indices=ti,extra_reference_excludes_entire_development_pool=True)
        assert len(held)==(5000 if not g else 4000);np.savez_compressed(path,reference=held);info.update(records=len(held),sha256=c.sha(path));c.atomic(path.with_suffix('.json'),info)


@dataclass
class StoredPilotRelease:
    path:str
    size:int
    seed:int
    sha256:str
    def generate(self,size,seed):
        assert (size,seed)==(self.size,self.seed);assert c.sha(self.path)==self.sha256
        with np.load(self.path) as a:result=a['release'].copy()
        assert len(result)==size;return result


def stored_draw(generator,dataset,size,seed):
    assert isinstance(generator,StoredPilotRelease);return generator.generate(size,seed)


def downstream_task(task):
    from . import conditional_retune as previous
    from .conditional_downstream import evaluate
    g,n,r,variant=task;root=c.RUN/'analysis'/variant;folder=root/'models'/c.key(g,n,r);folder.mkdir(parents=True,exist_ok=True);spec=c.read(c.RUN/'analysis_manifest.json')[c.key(g,n,r)];source=c.RUN/'draws'/variant/f'{c.key(g,n,r)}.npz';joblib.dump(StoredPilotRelease(str(source),20*n,spec['release_seed'],c.sha(source)),folder/'conditional.joblib');assert c.sha(root/'selections_frozen.json')==c.sha(c.RUN/'selections_frozen.json');previous.RUN=root;legacy.draw=stored_draw;result=evaluate((g,n,r,20*n));assert result['target_beta']==spec['target_beta'];assert result['analysis_seed']==spec['analysis_seed'];return result


def diagnostic_task(task):
    g,n,r,variant=task;path=c.RUN/'diagnostics'/variant/f'{c.key(g,n,r)}.json';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return c.read(path)
    start=time.time();dataset,outcome=c.GROUPS[g];train,test,other=c.data(g,n,r);held=np.concatenate((test,other));k=c.k(g)
    if variant in c.VARIANTS:
        source=c.RUN/'draws'/variant/f'{c.key(g,n,r)}.npz';model_record=c.read(c.model_folder(g,n,r,variant)/'complete.json');tm,vm=model_record['train_mse'],model_record['test_mse'];kind='DDPM epsilon prediction (XY conditional on Z)';extras={x:model_record[x] for x in ['conditional_energy','conditional_mean_train_mse','conditional_mean_test_mse','conditional_mean_train_mse_by_factor','conditional_mean_test_mse_by_factor','deployed_train_mse','early_train_mse','early_test_mse','middle_train_mse','middle_test_mse','late_train_mse','late_test_mse']}
    else:
        family='ddpm' if variant=='standard_joint_ddpm' else 'conditional';folder=c.SOURCE/'diagnostics'/family/c.key(g,n,r);source=folder/'samples.npz';model_record=c.read(folder/'metrics.json');tm,vm=model_record['train_mse'],model_record['test_mse'];kind='DDPM epsilon prediction (joint XYZ)' if family=='ddpm' else 'Teacher-forced autoregressive conditional mean MSE';extras={'conditional_energy':model_record.get('test_energy')}
    with np.load(source) as a:q=a['generated'].copy()
    assert len(q)==20000;loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.);a,b,cq=[(x-loc)/sd for x in [train,test,q]];partitions=c.read(legacy.OLD/'published_copying_observed/partitions.json');ps=next(x['seed'] for x in partitions if (x['stage'],x['dataset'],x['outcome'],x['n'],x['replication'])==('original',dataset,outcome,n,r));km,tl,pl,history=partition(a,b,ps);ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(cq,10)];w=[]
    for j in range(3):
        indices=[np.random.default_rng(legacy.seed(g,n,r,10+j,i)).choice(len(x),500,replace=False) for i,x in enumerate([train,test,q])];ta,tb,tq=[x[ix] for x,ix in zip([train,test,q],indices)];w.append(dict(train_w1=exact_w1(ta,tq,dataset),test_w1=exact_w1(tb,tq,dataset),indices=[i.tolist() for i in indices]))
    reference=np.load(c.RUN/'fidelity_references'/f'{c.key(g,n,r)}.npz')['reference'];ix=np.random.default_rng(c.seed(33,g,n,r)).choice(len(q),len(reference),replace=False);fidelity=exact_w1(reference,q[ix],dataset);tp,hp,qp=[physical(x,dataset,outcome) for x in [train,held,q]];counts={p:dict(generated=int(interval_mask(tp,qp,dataset,outcome,f).sum()),heldout=int(interval_mask(tp,hp,dataset,outcome,f).sum())) for p,f in PROFILES.items()};zset=set(map(tuple,train[:,k:]));record=dict(g=g,n=n,replication=r,variant=variant,dataset=dataset,outcome=outcome,mse_kind=kind,train_mse=tm,test_mse=vm,relative_mse_gap_percent=100*(vm/tm-1),train_w1=float(np.mean([x['train_w1'] for x in w])),test_w1=float(np.mean([x['test_w1'] for x in w])),ct_mean=float(np.mean(ct)),ct_draws=ct,partition_seed=ps,partition_history=history,w1_sampling=w,fidelity_test_w1=fidelity,fidelity_sample_size=len(reference),fidelity_generated_indices=ix.tolist(),tolerance_matches=counts['primary']['generated'],generated_records=20000,heldout_matches=counts['primary']['heldout'],heldout_records=len(held),tolerance_sensitivity=counts,generated_training_z_fraction=float(np.mean([tuple(z) in zset for z in q[:,k:]])),source=str(source),source_sha256=c.sha(source),seconds=time.time()-start,**extras);c.atomic(path,record);return record


def batch(phase,tasks,fn,workers):
    start=time.time();c.progress(phase,0,len(tasks),start)
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        futures={pool.submit(fn,t):t for t in tasks}
        for done,future in enumerate(cf.as_completed(futures),1):future.result();c.progress(phase,done,len(tasks),start);print(phase,done,len(tasks),futures[future],flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['z_select','dev_inputs','conditional_select','pilot_inputs','fidelity_references','downstream','diagnostics','baselines']);parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();initialize()
    if args.phase in ['z_select','dev_inputs','fidelity_references']:globals()[args.phase]()
    elif args.phase=='conditional_select':conditional_select(args.workers)
    elif args.phase=='pilot_inputs':batch('pilot_inputs',c.cases(),pilot_input_task,args.workers)
    elif args.phase=='downstream':
        if (c.RUN/'stream_analysis_started.json').exists():
            while not (c.RUN/'stream_analysis_complete.json').exists():
                if (c.RUN/'stream_analysis_failed.json').exists():raise RuntimeError('Concurrent pilot analysis failed; inspect stream_analysis.log')
                time.sleep(2)
        for variant in c.VARIANTS:
            root=c.RUN/'analysis'/variant;root.mkdir(parents=True,exist_ok=True);shutil.copy2(c.RUN/'selections_frozen.json',root/'selections_frozen.json')
        batch('downstream',[(*t,v) for t in c.cases() for v in c.VARIANTS],downstream_task,args.workers)
    else:verify_reference();batch(args.phase,[(*t,v) for t in c.cases() for v in ['standard_joint_ddpm','previous_remedy1']+([] if args.phase=='baselines' else c.VARIANTS)],diagnostic_task,args.workers)


if __name__=='__main__':
    from Simulations.current_results.conditional_diffusion_stages import main as canonical_main
    canonical_main()
