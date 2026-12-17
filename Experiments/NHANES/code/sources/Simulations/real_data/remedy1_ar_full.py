"""Full additive Remedy 1 run: frozen boosted means + conditional AR only.

CPU mean workers -> one CUDA fitting stream -> CPU metric/analysis workers.
Saved cells are the authoritative checkpoint; original experiments are read-only.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from threading import RLock,BoundedSemaphore
import csv,json,os,time,hashlib,shutil,traceback
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import conditional_rough_benchmark as b
from . import conditional_accuracy_benchmark as c
from . import conditional_improvement_benchmark as p
from . import regression_performance_tuning as r
from . import semisynthetic_housing_pilot as s
from .data import TabularSample,load_california_housing_split,draw_training_sample
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'remedy1_ar_full'
NS=(500,2000,8000)
MEAN_WORKERS=4
ANALYSIS_WORKERS=4
CONFIG_HASH=None
def key(exp,n,rep):return f'{exp}_n{n}_rep{rep}'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def subset(sample,indices):return TabularSample(sample.x[indices],sample.y[indices],sample.z[indices])
def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def atomic_copy(source,target):
    if target.exists():assert sha(source)==sha(target);return
    temporary=target.with_suffix(target.suffix+'.tmp');shutil.copyfile(source,temporary);os.replace(temporary,target)

def prepare_contexts():
    full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz')
    observed=rows(k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv')
    semi=rows(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/m20000_extension/combined_raw.csv')
    kernel=rows(k.RESULTS_DIRECTORY/'within_sample_kernel_raw.csv')
    owner={(int(x['n']),int(x['replication'])):float(x['beta_hat_real']) for x in kernel}
    cases=[]
    for exp,source in (('observed',observed),('semisynthetic',[x for x in semi if x['generator']=='ddpm'])):
        for n in NS:
            for rep in range(30):
                fitkey=key(exp,n,rep);file=ROOT/'contexts'/f'{fitkey}.pt'
                group=[x for x in source if int(x['n'])==n and int(x['replication'])==rep]
                assert len(group)==3 and len({x['beta_hat_real'] for x in group})==1
                release_specs=[dict(m=int(x['m']),release_seed=int(x['ordinary_release_seed']),analysis_seed=int(x['ordinary_analysis_seed'])) for x in group]
                release_specs.sort(key=lambda x:x['m'])
                if file.exists():ctx=torch.load(file,weights_only=False,map_location='cpu')
                else:
                    if exp=='observed':
                        primary=next(x for x in group if int(x['m'])==n)
                        train=subset(full,indices[f'train_n{n}_rep{rep}'])
                        sampled=draw_training_sample(full,n,np.random.default_rng(int(primary['training_selection_seed'])))
                        assert np.array_equal(train.matrix_xy_z(),sampled.matrix_xy_z())
                        hold_indices=indices[f'heldout_rep{rep}']
                        assert not set(hold_indices)&set(indices[f'train_n{n}_rep{rep}'])
                        beta=float(primary['beta_hat_real']);assert beta==owner[n,rep]
                        # Verify that the saved no-remedy model used this exact sample.
                        saved=torch.load(k.RESULTS_DIRECTORY/'within_sample_ddpm_models'/f'n{n}_rep{rep}.pt',weights_only=False,map_location='cpu')['generator']
                        assert np.allclose(saved.location,train.matrix_xy_z().mean(0),atol=1e-12,rtol=0)
                        del saved
                        held=subset(full,hold_indices)
                        seeds=dict(small_real=int(primary['w1_real_seed']),small_synthetic=int(primary['w1_synthetic_seed']))
                    else:
                        saved=torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/contexts'/f'n{n}_rep{rep}.pt',weights_only=False,map_location='cpu')
                        train=saved.real;beta=saved.beta_hat_real;held=None;seeds={}
                        assert beta==float(group[0]['beta_hat_real'])
                    ctx=dict(experiment=exp,n=n,replication=rep,fit_key=fitkey,real=train,heldout=held,beta_hat_real=beta,
                        training_sha256=b.fingerprint(train),release_specs=release_specs,w1_seeds=seeds,configuration_sha256=CONFIG_HASH,
                        fit_seed=b.seed(0 if exp=='observed' else 1,rep,2,1),source_real_analysis_seed=int(group[0]['real_analysis_seed']))
                    save_model(file,ctx)
                assert ctx['configuration_sha256']==CONFIG_HASH and ctx['release_specs']==release_specs
                assert ctx['beta_hat_real']==float(group[0]['beta_hat_real'])
                cases.append(ctx)
    return cases

def mean_worker(context_path,booster,root_string):
    root=Path(root_string)
    with threadpool_limits(limits=2):
        ctx=torch.load(context_path,weights_only=False,map_location='cpu');fitkey=ctx['fit_key'];path=root/'means'/f'{fitkey}.pt'
        if path.exists():return dict(fit_key=fitkey,path=str(path),reused=True)
        train=ctx['real'];n=ctx['n'];rep=ctx['replication'];exp_i=0 if ctx['experiment']=='observed' else 1
        target=np.column_stack((train.x,train.y));pred=np.empty_like(target);coverage=np.zeros(n,dtype=int);start=time.perf_counter()
        for fold,(a,v) in enumerate(KFold(5,shuffle=True,random_state=r.seed(exp_i,rep,19)).split(train.z)):
            assert not np.intersect1d(a,v).size
            checkpoint=root/'folds'/f'{fitkey}_fold{fold}.pt'
            if checkpoint.exists():
                saved=torch.load(checkpoint,weights_only=False,map_location='cpu')
                assert saved['training_sha256']==ctx['training_sha256'] and np.array_equal(saved['validation_indices'],v)
                pred[v]=saved['predictions']
            else:
                model=r.fit_boost(train.z[a],target[a],booster,r.seed(exp_i,rep,fold,9));pred[v]=model.predict(train.z[v])
                save_model(checkpoint,dict(predictions=pred[v].copy(),validation_indices=v,training_sha256=ctx['training_sha256']))
            coverage[v]+=1
        assert np.all(coverage==1)
        full=r.fit_boost(train.z,target,booster,r.seed(exp_i,rep,9,9))
        residual=target-pred;assert np.isfinite(residual).all()
        state=dict(mean=full,residuals=TabularSample(residual[:,0],residual[:,1],train.z.copy()),training_sha256=ctx['training_sha256'],
            configuration_sha256=ctx['configuration_sha256'],seconds=time.perf_counter()-start,folds_disjoint=True,coverage_exactly_once=True)
        save_model(path,state)
        return dict(fit_key=fitkey,path=str(path),seconds=state['seconds'],reused=False)

def analysis_worker(context_path,m,release,release_seconds,root_hash):
    with threadpool_limits(limits=1):
        ctx=torch.load(context_path,weights_only=False,map_location='cpu')
        spec=next(x for x in ctx['release_specs'] if x['m']==m);start=time.perf_counter()
        beta=k.ordinary_coefficient(release,spec['analysis_seed'],k.PRIMARY_NUISANCE_SETTINGS)
        train_delta=beta-ctx['beta_hat_real'];truth_delta=beta-.25 if ctx['experiment']=='semisynthetic' else None
        assert np.isfinite(beta)
        return dict(experiment=ctx['experiment'],generator='conditional_ar',method='remedy1',n=ctx['n'],replication=ctx['replication'],m=m,
            fit_key=ctx['fit_key'],fit_seed=ctx['fit_seed'],beta_hat_real=ctx['beta_hat_real'],beta_hat_ordinary=beta,
            beta0=.25 if ctx['experiment']=='semisynthetic' else None,delta_ordinary=truth_delta if truth_delta is not None else train_delta,
            delta_train_ordinary=train_delta,delta_truth=truth_delta,ordinary_analysis_seed=spec['analysis_seed'],ordinary_release_seed=spec['release_seed'],
            ordinary_seconds=time.perf_counter()-start,generation_seconds=release_seconds,configuration_sha256=root_hash)

def metric_payload(generator,ctx):
    """Only model draws here; transport and reference work run in CPU workers."""
    n,rep=ctx['n'],ctx['replication'];exp_i=0 if ctx['experiment']=='observed' else 1
    z=ctx['real'].z[np.random.default_rng(c.seed(exp_i,rep,1)).integers(n,size=128)]
    count=128 if ctx['experiment']=='observed' else 512
    conditional=[]
    for draw in range(2):
        zz=np.repeat(z,count,axis=0);sample=generator.given_z(zz,c.seed(exp_i,rep,draw,3))
        assert np.array_equal(sample.z,zz)
        conditional.append(np.column_stack((sample.x,sample.y)).reshape(128,count,2))
    small=[];large=[]
    for draw in range(1 if ctx['experiment']=='observed' else 3):
        draw_seed=ctx['w1_seeds']['small_synthetic'] if ctx['experiment']=='observed' else s.seed(n,rep,draw,41)
        small.append(generator.generate(500,draw_seed))
    for draw in range(3):
        draw_seed=k._seed(2026103101,rep,draw,4) if ctx['experiment']=='observed' else s.seed(rep,draw,12)
        large.append(generator.generate(2000,draw_seed))
    assert all(np.isfinite(sample.matrix_xy_z()).all() for sample in small+large)
    return dict(z=z,conditional=conditional,small=small,large=large)

def metrics_worker(context_path,payload):
    with threadpool_limits(limits=1):
        ctx=torch.load(context_path,weights_only=False,map_location='cpu');start=time.perf_counter()
        exp,n,rep=ctx['experiment'],ctx['n'],ctx['replication'];z=payload['z'];conditional=payload['conditional'];exp_i=0 if exp=='observed' else 1
        neighborhoods=(64,128,256) if exp=='observed' else (0,);conditional_values={str(v):[] for v in neighborhoods};real_values={str(v):[] for v in neighborhoods}
        if exp=='observed':
            held=ctx['heldout'];from scipy.spatial.distance import cdist
            order=np.argsort(cdist(z,held.z),axis=1)[:,:256];pairs=np.column_stack((held.x,held.y))
        else:pop=s.population()
        for neighborhood in neighborhoods:
            for draw in range(2):
                rng=np.random.default_rng(c.seed(exp_i,rep,neighborhood,draw,2));count=conditional[draw].shape[1]
                if exp=='observed':
                    a=rng.integers(neighborhood,size=(128,count));bb=rng.integers(neighborhood,size=(128,count))
                    reference=pairs[np.take_along_axis(order,a,axis=1)];other=pairs[np.take_along_axis(order,bb,axis=1)]
                else:reference=c.truth(pop,z,rng,count);other=c.truth(pop,z,rng,count)
                conditional_values[str(neighborhood)].extend(c.w1(a,bb) for a,bb in zip(reference,conditional[draw]))
                real_values[str(neighborhood)].extend(c.w1(a,bb) for a,bb in zip(reference,other))
        train500=[];hold500=[];real500=[];hold2000=[];real2000=[]
        for draw,sample in enumerate(payload['small']):
            if exp=='observed':
                train=k._w1_real_subsample(ctx['real'],ctx['w1_seeds']['small_real'])
                order=np.random.default_rng(k._seed(2026103101,rep,2)).permutation(5000)
                reference=subset(ctx['heldout'],order[:500]);other=subset(ctx['heldout'],order[500:1000])
            else:
                picked=np.random.default_rng(s.seed(n,rep,draw,40)).choice(n,500,replace=False)
                train=subset(ctx['real'],picked);reference=subset(pop.generate(2000,s.seed(rep,draw,10)),np.arange(500));other=subset(pop.generate(2000,s.seed(rep,draw,11)),np.arange(500))
            train500.append(k.exact_equal_weight_empirical_w1(train,sample));hold500.append(k.exact_equal_weight_empirical_w1(reference,sample));real500.append(k.exact_equal_weight_empirical_w1(reference,other))
        for draw,sample in enumerate(payload['large']):
            if exp=='observed':
                order=np.random.default_rng(k._seed(2026103101,rep,draw,3)).permutation(5000)
                reference=subset(ctx['heldout'],order[:2000]);other=subset(ctx['heldout'],order[2000:4000])
            else:reference=pop.generate(2000,s.seed(rep,draw,10));other=pop.generate(2000,s.seed(rep,draw,11))
            hold2000.append(k.exact_equal_weight_empirical_w1(reference,sample));real2000.append(k.exact_equal_weight_empirical_w1(reference,other))
        scale=ctx['real'].matrix_xy_z().std(0)
        distances=cKDTree(ctx['real'].matrix_xy_z()/scale).query(payload['small'][0].matrix_xy_z()/scale)[0]
        result=dict(fit_key=ctx['fit_key'],experiment=exp,n=n,replication=rep,
            conditional_w1=float(np.mean(conditional_values['128' if exp=='observed' else '0'])),
            conditional_w1_by_neighborhood={a:float(np.mean(v)) for a,v in conditional_values.items()},
            conditional_reference_w1={a:float(np.mean(v)) for a,v in real_values.items()},
            w1_train_500=float(np.mean(train500)),w1_holdout_500=float(np.mean(hold500)),w1_holdout_2000=float(np.mean(hold2000)),
            w1_real_real_500=float(np.mean(real500)),w1_real_real_2000=float(np.mean(real2000)),
            exact_training_record_matches=int((distances==0).sum()),near_exact_training_record_matches=int((distances<=1e-6).sum()),memorization_check_records=500,
            metrics_seconds=time.perf_counter()-start,configuration_sha256=ctx['configuration_sha256'])
        assert all(np.isfinite(result[field]) for field in ('conditional_w1','w1_train_500','w1_holdout_500','w1_holdout_2000'))
        return result

class Progress:
    def __init__(self,started,cases):
        self.started=started;self.cases=cases;self.lock=RLock();self.errors=[];self.phase='running';self.current={}
        self.rows={};self.metrics={};self.means=set();self.fits=set();self.fit_times=[];self.mean_times=[];self.generation_times=[];self.analysis_times={};self.metric_times=[]
        for file in (ROOT/'cells').glob('*.json'):
            row=json.loads(file.read_text());assert row['configuration_sha256']==CONFIG_HASH;identity=(row['fit_key'],row['m']);assert identity not in self.rows;self.rows[identity]=row
        for file in (ROOT/'fidelity').glob('*.json'):
            value=json.loads(file.read_text());assert value['configuration_sha256']==CONFIG_HASH;self.metrics[value['fit_key']]=value
        for ctx in cases:
            if (ROOT/'means'/f"{ctx['fit_key']}.pt").exists():self.means.add(ctx['fit_key'])
            if (ROOT/'models'/f"{ctx['fit_key']}.pt").exists():self.fits.add(ctx['fit_key'])
        with (ROOT/'checkpoint.jsonl').open('w') as f:
            f.write(json.dumps(dict(record_type='metadata',configuration_sha256=CONFIG_HASH))+'\n')
            for row in self.rows.values():f.write(json.dumps(dict(record_type='result',row=row))+'\n')
            f.flush();os.fsync(f.fileno())
    def update(self,event=None,**current):
        with self.lock:
            self.current=current or self.current
            fit_hint=float(np.median(self.fit_times)) if self.fit_times else 21.
            mean_hint=float(np.median(self.mean_times)) if self.mean_times else 20.
            generation=float(np.median(self.generation_times)) if self.generation_times else 4.
            analysis=sum((self.analysis_times.get(spec['m'],[max(1.,spec['m']/8000.)*1.5])[-1]) for ctx in self.cases for spec in ctx['release_specs'] if (ctx['fit_key'],spec['m']) not in self.rows)/ANALYSIS_WORKERS
            remaining=max((180-len(self.fits))*(fit_hint+generation),(180-len(self.means))*mean_hint/MEAN_WORKERS,
                analysis+(180-len(self.metrics))*(float(np.median(self.metric_times)) if self.metric_times else 4.)/ANALYSIS_WORKERS)+20.
            percent=100*(.15*len(self.means)/180+.45*len(self.fits)/180+.1*len(self.metrics)/180+.3*len(self.rows)/540)
            if self.phase=='complete':remaining=0.;percent=100.
            payload=dict(status=self.phase,started_unix=self.started,updated_unix=time.time(),elapsed_seconds=time.time()-self.started,
                percent_complete=percent,estimated_remaining_seconds=remaining,estimated_finish_unix=time.time()+remaining,
                completed_means=len(self.means),expected_means=180,completed_fits=len(self.fits),expected_fits=180,completed_metrics=len(self.metrics),expected_metrics=180,
                completed_rows=len(self.rows),expected_rows=540,mean_workers=MEAN_WORKERS,analysis_workers=ANALYSIS_WORKERS,current=self.current,errors=self.errors)
            k._write_json_atomic(ROOT/'progress.json',payload)
            if event:print(json.dumps(dict(event=event,percent=round(percent,2),fits=len(self.fits),rows=len(self.rows),elapsed_minutes=round(payload['elapsed_seconds']/60,1),eta_minutes=round(remaining/60,1),**current)),flush=True)
    def complete_future(self,future,kind,semaphore):
        try:
            result=future.result()
            with self.lock:
                if kind=='metric':
                    identity=result['fit_key'];assert identity not in self.metrics
                    k._write_json_atomic(ROOT/'fidelity'/f'{identity}.json',result);self.metrics[identity]=result;self.metric_times.append(result['metrics_seconds'])
                else:
                    identity=(result['fit_key'],result['m']);assert identity not in self.rows
                    k._write_json_atomic(ROOT/'cells'/f"{result['fit_key']}_m{result['m']}.json",result)
                    with (ROOT/'checkpoint.jsonl').open('ab') as f:k._append_checkpoint_row(f,result)
                    self.rows[identity]=result;self.analysis_times.setdefault(result['m'],[]).append(result['ordinary_seconds'])
                self.update(kind+'_complete',fit_key=result['fit_key'])
        except BaseException:
            with self.lock:self.errors.append(traceback.format_exc());self.phase='error';self.update('error')
        finally:semaphore.release()
    def check(self):
        if self.errors:raise RuntimeError(self.errors[0])

def reuse(cases,selection_hash):
    reused=[];source=k.RESULTS_DIRECTORY/'remedy1_tuned_gb_only'
    for ctx in cases:
        if ctx['n']!=8000 or ctx['replication'] not in (2,3):continue
        oldkey=f"{ctx['experiment']}_gb_ar_rep{ctx['replication']}"
        model=source/'models'/f'{oldkey}.pt';mean=source/'means'/f"{ctx['experiment']}_gb_rep{ctx['replication']}.pt"
        if model.exists() and mean.exists():
            state=torch.load(model,weights_only=False,map_location='cpu')
            assert state['training_sha256']==ctx['training_sha256'] and state['regression_selection_sha256']==selection_hash
            assert len(state['generator'].residual_model.losses)==8000
            atomic_copy(model,ROOT/'models'/f"{ctx['fit_key']}.pt")
            saved=torch.load(mean,weights_only=False,map_location='cpu');assert saved['training_sha256']==ctx['training_sha256']
            saved.update(configuration_sha256=CONFIG_HASH,folds_disjoint=True,coverage_exactly_once=True)
            target=ROOT/'means'/f"{ctx['fit_key']}.pt"
            if not target.exists():save_model(target,saved)
            reused.append(ctx['fit_key'])
    k._write_json_atomic(ROOT/'reuse_manifest.json',dict(source=str(source),fits=reused,statistical_rows_reused=False,
        reason='Compatible fits reused; full-design release sizes and seed conventions regenerated'))

def export(progress,cases,started,config):
    assert len(progress.rows)==540 and len(progress.metrics)==180 and len(progress.fits)==180
    expected={(ctx['fit_key'],spec['m']) for ctx in cases for spec in ctx['release_specs']}
    assert set(progress.rows)==expected
    owners={ctx['fit_key']:ctx['beta_hat_real'] for ctx in cases};output=[]
    for identity,row in sorted(progress.rows.items()):
        assert row['beta_hat_real']==owners[row['fit_key']]
        metric=progress.metrics[row['fit_key']];row=dict(row,**{field:value for field,value in metric.items() if field not in row})
        row['w1']=row['w1_train_500'] if row['experiment']=='observed' else row['w1_holdout_2000']
        assert np.isfinite(row['beta_hat_ordinary']) and abs(row['delta_train_ordinary']-(row['beta_hat_ordinary']-row['beta_hat_real']))<1e-14
        output.append(row)
    k._write_csv_atomic(ROOT/'raw.csv',output);k._write_csv_atomic(ROOT/'fidelity_raw.csv',list(progress.metrics.values()))
    summary=[]
    for exp in ('observed','semisynthetic'):
        for n in NS:
            for m in sorted({x['m'] for x in output if x['experiment']==exp and x['n']==n}):
                group=[x for x in output if x['experiment']==exp and x['n']==n and x['m']==m];assert len(group)==30
                delta=np.array([x['delta_ordinary'] for x in group]);train=np.array([x['delta_train_ordinary'] for x in group])
                summary.append(dict(experiment=exp,n=n,m=m,method='remedy1',replications=30,mean_delta=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta**2))),
                    mean_delta_train=float(train.mean()),rmse_delta_train=float(np.sqrt(np.mean(train**2))),mean_beta=float(np.mean([x['beta_hat_ordinary'] for x in group])),
                    mean_beta_hat_real=float(np.mean([x['beta_hat_real'] for x in group])),
                    **{field:float(np.mean([x[field] for x in group])) for field in ('conditional_w1','w1_train_500','w1_holdout_500','w1_holdout_2000')}))
    k._write_csv_atomic(ROOT/'summary.csv',summary)
    combined=[]
    for exp,path in (('observed',k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv'),('semisynthetic',k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/m20000_extension/combined_raw.csv')):
        for row in rows(path):
            for method in ('ordinary','constrained','calibrated'):
                beta=float(row[f'beta_hat_{method}']);owner=float(row['beta_hat_real'])
                combined.append(dict(experiment=exp,generator=row.get('generator','ddpm'),method=method,n=int(row['n']),replication=int(row['replication']),m=int(row['m']),
                    beta_hat=beta,beta_hat_real=owner,beta0=.25 if exp=='semisynthetic' else None,delta=beta-.25 if exp=='semisynthetic' else beta-owner,delta_train=beta-owner,
                    source=str(path)))
    for row in output:
        combined.append(dict(experiment=row['experiment'],generator='conditional_ar',method='remedy1',n=row['n'],replication=row['replication'],m=row['m'],
            beta_hat=row['beta_hat_ordinary'],beta_hat_real=row['beta_hat_real'],beta0=row['beta0'],delta=row['delta_ordinary'],delta_train=row['delta_train_ordinary'],source=str(ROOT/'raw.csv')))
    assert len(combined)==2970 and len({(x['experiment'],x['generator'],x['method'],x['n'],x['replication'],x['m']) for x in combined})==2970
    k._write_csv_atomic(ROOT/'combined_analysis_ready.csv',combined)
    k._write_json_atomic(ROOT/'validation.json',dict(unique_rows=540,unique_fits=180,all_finite=True,training_estimates_match_existing=True,
        configuration_sha256=CONFIG_HASH,folds_training_only=True,existing_experiments_modified=False,
        exact_record_match_flags=sum(x['exact_training_record_matches'] for x in progress.metrics.values()),
        near_exact_record_match_flags=sum(x['near_exact_training_record_matches'] for x in progress.metrics.values()),
        source_regression_selection_unchanged=sha(r.ROOT/'selection.json')==config['regression_selection_sha256']))
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',wall_seconds=time.time()-started,total_fits=180,total_rows=540,failures=0,
        conditional_generator='Autoregressive residual pair only',summary=summary,
        caveat='Observed conditional W1 uses a held-out-neighbor proxy; semisynthetic conditionals are exact. Small copying checks do not prove absence of memorization. No hyperparameter tuning or beta-based model selection.'))
    progress.phase='complete';progress.update('complete')

def main(preflight=False):
    global CONFIG_HASH
    assert torch.cuda.is_available();torch.set_float32_matmul_precision('high');torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    for name in ('contexts','means','folds','models','cells','fidelity'):(ROOT/name).mkdir(exist_ok=True)
    lock=ROOT/'run.lock';descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(descriptor,'w') as f:json.dump(dict(pid=os.getpid(),started=time.time()),f)
    progress=None
    try:
        selection=json.loads((r.ROOT/'selection.json').read_text());booster=selection['configurations']['gb']
        config=dict(schema=1,experiments=['observed','semisynthetic'],n=list(NS),replications=30,
            observed_m='n,5n,20n',semisynthetic_m=[2000,10000,20000],generator='Gradient-boosting means + conditional autoregressive residual pair; no DDPM or neural mean fits',
            boosting=booster,regression_selection_sha256=sha(r.ROOT/'selection.json'),
            autoregressive=dict(updates=8000,layers=2,width=128,components=10,activation='SiLU',rank_transform=False,lr=.001,weight_decay=.0001,batch=512,gradient_clip=5,minimum_scale=.025),
            cuda=dict(device='cuda',dtype='float32',amp=False,compile=False,matmul_precision='high'),
            mean_workers=MEAN_WORKERS,mean_threads=2,analysis_workers=ANALYSIS_WORKERS,analysis_threads=1,
            seeds='Original real samples and original per-cell ordinary release/analysis seeds; saved conditional benchmark fit/OOF seeds; no tuning',
            nuisance=k.PRIMARY_NUISANCE_SETTINGS.as_json(),population_sha256=sha(s.ROOT/'population.pt'),
            source_files={str(path):sha(path) for path in (k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv',k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/m20000_extension/combined_raw.csv')},
            conditional_w1='128 learned-law Z draws; two conditional comparisons at each Z; 128 observed/512 semisynthetic records per conditional; observed sensitivity64/128/256 neighbors',
            checks='Disjoint OOF indices, paired training fingerprint/estimates, fit-excluded observed references, finite draws, matched500 train/test W1,500-record exact/near-copy screen per fit')
        CONFIG_HASH=k._configuration_digest(config);cf=ROOT/'config.json'
        if cf.exists():saved=json.loads(cf.read_text());assert saved['experiment_configuration']==config;started=saved['started_unix']
        else:started=time.time();k._write_json_atomic(cf,dict(experiment_configuration=config,configuration_sha256=CONFIG_HASH,started_unix=started))
        cases=prepare_contexts();reuse(cases,config['regression_selection_sha256']);progress=Progress(started,cases);progress.update('start',cuda=torch.cuda.get_device_name(0))
        selected=[ctx for ctx in cases if not preflight or (ctx['experiment']=='observed' and ctx['n']==500 and ctx['replication']==0)]
        semaphore=BoundedSemaphore(24);analysis_futures=[]
        with ProcessPoolExecutor(max_workers=MEAN_WORKERS) as mean_pool,ProcessPoolExecutor(max_workers=ANALYSIS_WORKERS) as analysis_pool:
            futures={mean_pool.submit(mean_worker,str(ROOT/'contexts'/f"{ctx['fit_key']}.pt"),booster,str(ROOT)):ctx for ctx in selected}
            for future in as_completed(futures):
                progress.check();ctx=futures[future];answer=future.result();fitkey=ctx['fit_key'];context_path=str(ROOT/'contexts'/f'{fitkey}.pt')
                with progress.lock:
                    progress.means.add(fitkey)
                    if not answer['reused']:progress.mean_times.append(answer['seconds'])
                    progress.update('means_ready',fit_key=fitkey)
                model_file=ROOT/'models'/f'{fitkey}.pt'
                needed=[spec for spec in ctx['release_specs'] if (fitkey,spec['m']) not in progress.rows]
                if not needed and fitkey in progress.metrics:continue
                if model_file.exists():state=torch.load(model_file,weights_only=False,map_location='cuda');generator=state['generator']
                else:
                    means=torch.load(answer['path'],weights_only=False,map_location='cpu');assert means['training_sha256']==ctx['training_sha256']
                    progress.update('gpu_fit_started',fit_key=fitkey);start=time.perf_counter()
                    residual=b.fit_conditional_ar(means['residuals'],ctx['fit_seed'],False)
                    torch.cuda.synchronize();fit_seconds=time.perf_counter()-start
                    generator=p.ResidualPairGenerator(means['mean'],residual,ctx['real'].z.copy())
                    state=dict(generator=generator,training_sha256=ctx['training_sha256'],fit_seed=ctx['fit_seed'],fit_seconds=fit_seconds,
                        regression_selection_sha256=config['regression_selection_sha256'],configuration_sha256=CONFIG_HASH)
                    save_model(model_file,state);del means
                    with progress.lock:progress.fit_times.append(fit_seconds)
                assert state['training_sha256']==ctx['training_sha256'] and len(generator.residual_model.losses)==8000
                assert np.array_equal(generator.training_z,ctx['real'].z)
                with progress.lock:progress.fits.add(fitkey);progress.update('gpu_fit_complete',fit_key=fitkey)
                start=time.perf_counter()
                if fitkey not in progress.metrics:
                    payload=metric_payload(generator,ctx);semaphore.acquire();job=analysis_pool.submit(metrics_worker,context_path,payload)
                    job.add_done_callback(lambda f:progress.complete_future(f,'metric',semaphore));analysis_futures.append(job);del payload
                for spec in needed:
                    if preflight and spec['m']!=min(x['m'] for x in ctx['release_specs']):continue
                    t0=time.perf_counter();release=generator.generate(spec['m'],spec['release_seed']);seconds=time.perf_counter()-t0
                    assert np.isfinite(release.matrix_xy_z()).all()
                    semaphore.acquire();job=analysis_pool.submit(analysis_worker,context_path,spec['m'],release,seconds,CONFIG_HASH)
                    job.add_done_callback(lambda f:progress.complete_future(f,'row',semaphore));analysis_futures.append(job);del release
                with progress.lock:progress.generation_times.append(time.perf_counter()-start)
                del generator,state
            progress.phase='finishing';progress.update('waiting_for_cpu_results')
            for future in as_completed(analysis_futures):future.result()
        progress.check()
        if preflight:
            k._write_json_atomic(ROOT/'preflight.json',dict(status='passed',cuda=torch.cuda.get_device_name(0),n=500,fit_and_generation_finite=True,
                completed_rows=len(progress.rows),conditional_metrics=len(progress.metrics),no_refit_needed_for_full_run=True))
            progress.phase='preflight_passed';progress.update('preflight_passed');return
        export(progress,cases,started,config)
    except BaseException:
        if progress:
            progress.phase='error';progress.errors.append(traceback.format_exc());progress.update('error')
        raise
    finally:lock.unlink(missing_ok=True)
