"""Tune conventional residual mean learners on conditional W1, never beta.

Rep0 development -> immutable selection -> rep1 evaluation -> downstream beta.
Each setting is shared across observed and semisynthetic experiments. Prior
models/results are immutable. Population functions are used only by references.
"""
from dataclasses import dataclass
from pathlib import Path
import copy,csv,hashlib,json,time
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import conditional_accuracy_benchmark as c
from . import conditional_rough_benchmark as b
from . import conditional_improvement_benchmark as previous
from . import semisynthetic_housing_pilot as s
from .data import TabularSample,load_california_housing_split
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'conditional_mean_tuning'
BASE=2026102810
MEANS=(
    dict(name='gb_regularized',family='gb',max_iter=300,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1.,learning_rate=.05),
    dict(name='gb_flexible',family='gb',max_iter=500,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=.1,learning_rate=.05),
    dict(name='nn_small',family='nn',width=64,layers=2,weight_decay=.001,max_updates=3000),
    dict(name='nn_large',family='nn',width=128,layers=3,weight_decay=.01,max_updates=5000),
)
BACKENDS=('ddpm','ar')
STAGES=dict(development=dict(replication=0,anchors=64,draws=1,observed_count=128,semisynthetic_count=256),
            evaluation=dict(replication=1,anchors=128,draws=2,observed_count=128,semisynthetic_count=512))
def seed(*parts):return k._seed(BASE,*parts)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@dataclass
class BoostedMeans:
    models:list
    def predict(self,z):return np.column_stack([model.predict(z) for model in self.models])

@dataclass
class NeuralMeans:
    model:object
    z_location:np.ndarray
    z_scale:np.ndarray
    y_location:np.ndarray
    y_scale:np.ndarray
    selected_updates:int
    validation_mse:float
    @torch.no_grad()
    def predict(self,z):
        data=torch.as_tensor((z-self.z_location)/self.z_scale,dtype=torch.float32,device='cuda')
        return self.model(data).cpu().numpy()*self.y_scale+self.y_location

def network(config,fit_seed):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(fit_seed)
        layers=[];width=3
        for _ in range(config['layers']):layers.extend((nn.Linear(width,config['width']),nn.SiLU()));width=config['width']
        layers.append(nn.Linear(width,2));model=nn.Sequential(*layers).cuda()
    return model

def fit_nn(z,y,config,fit_seed):
    # Ordinary regression early stopping within training only. Pipeline
    # hyperparameters are subsequently selected by conditional W1, not this loss.
    order=np.random.default_rng(fit_seed).permutation(len(z));cut=int(.8*len(z))
    a,v=order[:cut],order[cut:]
    def tensors(indices,locz,sdz,locy,sdy):
        return (torch.tensor((z[indices]-locz)/sdz,dtype=torch.float32,device='cuda'),
                torch.tensor((y[indices]-locy)/sdy,dtype=torch.float32,device='cuda'))
    locz=z[a].mean(0);sdz=z[a].std(0);locy=y[a].mean(0);sdy=y[a].std(0)
    x,t=tensors(a,locz,sdz,locy,sdy);vx,vt=tensors(v,locz,sdz,locy,sdy)
    model=network(config,fit_seed);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=config['weight_decay'])
    rng=torch.Generator(device='cuda').manual_seed(fit_seed)
    best=float('inf');best_step=100;stale=0
    for update in range(1,config['max_updates']+1):
        chosen=torch.randint(len(a),(512,),generator=rng,device='cuda')
        optimizer.zero_grad(set_to_none=True);loss=((model(x[chosen])-t[chosen])**2).mean();loss.backward();optimizer.step()
        if update%100==0:
            with torch.no_grad():value=float(((model(vx)-vt)**2).mean())
            assert np.isfinite(value)
            if value<best-1e-5:best=value;best_step=update;stale=0
            else:stale+=1
            if update>=500 and stale>=5:break
    # Refit for the selected number of updates on all available regression rows.
    locz=z.mean(0);sdz=z.std(0);locy=y.mean(0);sdy=y.std(0)
    x,t=tensors(np.arange(len(z)),locz,sdz,locy,sdy)
    model=network(config,fit_seed);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=config['weight_decay'])
    rng=torch.Generator(device='cuda').manual_seed(fit_seed)
    for update in range(best_step):
        chosen=torch.randint(len(z),(512,),generator=rng,device='cuda')
        optimizer.zero_grad(set_to_none=True);loss=((model(x[chosen])-t[chosen])**2).mean();loss.backward();optimizer.step()
    return NeuralMeans(model.eval(),locz,sdz,locy,sdy,best_step,best)

def fit_mean(z,y,config,fit_seed):
    if config['family']=='nn':return fit_nn(z,y,config,fit_seed)
    params={key:value for key,value in config.items() if key not in ('name','family')}
    models=[HistGradientBoostingRegressor(**params,early_stopping=False,random_state=fit_seed+i).fit(z,y[:,i]) for i in range(2)]
    return BoostedMeans(models)

def fit_crossfitted_means(train,config,fit_seed):
    target=np.column_stack((train.x,train.y));pred=np.empty_like(target);updates=[]
    for fold,(a,v) in enumerate(KFold(5,shuffle=True,random_state=fit_seed).split(train.z)):
        fitted=fit_mean(train.z[a],target[a],config,k._seed(fit_seed,fold))
        pred[v]=fitted.predict(train.z[v])
        if isinstance(fitted,NeuralMeans):updates.append(fitted.selected_updates)
        del fitted
    final=fit_mean(train.z,target,config,k._seed(fit_seed,9))
    residual=target-pred
    assert np.isfinite(residual).all()
    return final,TabularSample(residual[:,0],residual[:,1],train.z.copy()),updates

def training_case(experiment,rep,full,indices):
    if experiment=='observed':return b.subset(full,indices[f'train_n8000_rep{rep}'])
    # The saved context is used only for its training records during tuning.
    return torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/contexts'/f'n8000_rep{rep}.pt',weights_only=False).real

def references(experiment,stage,train,full,indices,pop):
    spec=STAGES[stage];rep=spec['replication'];exp_i=0 if experiment=='observed' else 1;stage_i=0 if stage=='development' else 1
    count=spec[f'{experiment}_count'];anchors=spec['anchors']
    chosen=np.random.default_rng(seed(exp_i,stage_i,1)).integers(8000,size=anchors)
    z=train.z[chosen];neighbors=(64,128,256) if experiment=='observed' else (0,)
    if experiment=='observed':
        pool=indices[f'heldout_rep{rep}']
        assert not set(pool)&set(indices[f'train_n8000_rep{rep}'])
        order=np.argsort(cdist(z,full.z[pool]),axis=1)[:,:256]
        pairs=np.column_stack((full.x[pool],full.y[pool]))
    refs={};baselines={}
    for neighborhood in neighbors:
        for draw in range(spec['draws']):
            rng=np.random.default_rng(seed(exp_i,stage_i,neighborhood,draw,2))
            if experiment=='semisynthetic':a=c.truth(pop,z,rng,count);bb=c.truth(pop,z,rng,count)
            else:
                ra=rng.integers(neighborhood,size=(anchors,count));rb=rng.integers(neighborhood,size=(anchors,count))
                a=pairs[np.take_along_axis(order,ra,axis=1)];bb=pairs[np.take_along_axis(order,rb,axis=1)]
            refs[neighborhood,draw]=a;baselines[neighborhood,draw]=np.array([c.w1(x,y) for x,y in zip(a,bb)])
    np.savez_compressed(ROOT/f'{stage}_{experiment}_z.npz',training_indices=chosen,z=z)
    return z,refs,baselines

def conditional_score(model,experiment,stage,z,refs,baselines):
    spec=STAGES[stage];count=spec[f'{experiment}_count'];exp_i=0 if experiment=='observed' else 1;stage_i=0 if stage=='development' else 1
    values={key:[] for key in {key[0] for key in refs}};draws=[]
    for draw in range(spec['draws']):
        zz=np.repeat(z,count,axis=0);sample=model.given_z(zz,seed(exp_i,stage_i,draw,3))
        assert np.array_equal(sample.z,zz)
        xy=np.column_stack((sample.x,sample.y)).reshape(len(z),count,2);assert np.isfinite(xy).all();draws.append(xy)
        for neighborhood in values:
            values[neighborhood].extend(c.w1(a,bb) for a,bb in zip(refs[neighborhood,draw],xy))
    scores={str(neighborhood):dict(w1=float(np.mean(v)),reference_pair_w1=float(np.mean([baselines[neighborhood,d] for d in range(spec['draws'])]))) for neighborhood,v in values.items()}
    return scores,draws

def get_pipeline(experiment,rep,mean_config,backend,train):
    exp_i=0 if experiment=='observed' else 1;name=mean_config['name']+'_'+backend
    target=ROOT/'models'/f'{experiment}_{name}_rep{rep}.pt'
    if target.exists():
        state=torch.load(target,weights_only=False);assert state['training_sha256']==b.fingerprint(train);return state
    mf=ROOT/'means'/f'{experiment}_{mean_config["name"]}_rep{rep}.pt'
    if mf.exists():mean_state=torch.load(mf,weights_only=False)
    else:
        t=time.perf_counter();mean_model,residuals,updates=fit_crossfitted_means(train,mean_config,seed(exp_i,rep,9))
        mean_state=dict(mean_model=mean_model,residuals=residuals,mean_seconds=time.perf_counter()-t,training_sha256=b.fingerprint(train),fold_selected_updates=updates)
        save_model(mf,mean_state)
    assert mean_state['training_sha256']==b.fingerprint(train)
    t=time.perf_counter();fit_seed=b.seed(exp_i,rep,1 if backend=='ddpm' else 2,1)
    residual_model=b.fit_conditional_ddpm(mean_state['residuals'],fit_seed,20000) if backend=='ddpm' else b.fit_conditional_ar(mean_state['residuals'],fit_seed,False)
    torch.cuda.synchronize();density_seconds=time.perf_counter()-t
    model=previous.ResidualPairGenerator(mean_state['mean_model'],residual_model,train.z.copy())
    state=dict(generator=model,training_sha256=b.fingerprint(train),mean_config=mean_config,backend=backend,mean_seconds=mean_state['mean_seconds'],density_seconds=density_seconds)
    save_model(target,state);return state

def score_cell(experiment,stage,name,model,z,refs,baselines):
    path=ROOT/stage/f'{experiment}_{name}.json'
    if path.exists():return json.loads(path.read_text())
    t=time.perf_counter();scores,draws=conditional_score(model,experiment,stage,z,refs,baselines)
    result=dict(experiment=experiment,stage=stage,name=name,scores=scores,seconds=time.perf_counter()-t)
    # Development artifacts contain conditional W1 only. Population coefficient
    # diagnostics and downstream analysis are deferred until after selection.
    k._write_json_atomic(path,result)
    print(json.dumps(dict(event='conditional_score',**result)),flush=True)
    return result

def choose(development,raw_scores):
    # Same common normalization for every pipeline, equal experiment weight.
    scores={}
    for config in MEANS:
        for backend in BACKENDS:
            name=config['name']+'_'+backend
            scores[name]=float(np.mean([development[e,name]['scores'][str(128 if e=='observed' else 0)]['w1']/raw_scores[e]['scores'][str(128 if e=='observed' else 0)]['w1'] for e in ('observed','semisynthetic')]))
    selected={}
    for family in ('gb','nn'):
        for backend in BACKENDS:
            names=[config['name']+'_'+backend for config in MEANS if config['family']==family]
            selected[family+'_'+backend]=min(names,key=scores.get)
    return dict(criterion='Equal mean relative conditional W1 across both experiments, normalized by original conditional AR; development replication0 only; observed primary neighborhood128',
        scores=scores,selected=selected,overall_selected=min(scores,key=scores.get),beta_used=False,
        selected_before_coefficient_analysis=True,freeze_unix=time.time())

def main():
    assert torch.cuda.is_available();torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
    ROOT.mkdir(exist_ok=True)
    for directory in ('models','means','development','evaluation','downstream'):(ROOT/directory).mkdir(exist_ok=True)
    config=dict(base_seed=BASE,n=8000,m=20000,mean_grid=MEANS,backends=BACKENDS,stages=STAGES,
        density_budgets='DDPM20000 / AR8000; identical configuration across both experiments',
        nn='Plain SiLU MLP, AdamW lr .001 batch512; training-only 20% validation, check100, patience5 after500, then refit all regression rows for selected update count',
        residuals='Five-fold out-of-fold residual pairs; full-training mean models for generation; no calibration, no beta0/population functions in fits',
        selection='Only development conditional W1; one setting shared across experiments; mean-regression early stopping uses ordinary validation MSE only',
        observed='Held-out-neighborhood approximation, 64/128/256 sensitivity; only128 used for selection',
        status='Exploratory tuning with one development and one evaluation training replication; not a confirmatory experiment')
    if (ROOT/'config.json').exists():assert json.loads((ROOT/'config.json').read_text())==json.loads(json.dumps(config))
    else:k._write_json_atomic(ROOT/'config.json',config)
    started=time.time();full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz');pop=s.population()
    print(json.dumps(dict(event='start',config=config)),flush=True)
    development={};raw_scores={}
    for experiment in ('observed','semisynthetic'):
        train=training_case(experiment,0,full,indices);z,refs,baselines=references(experiment,'development',train,full,indices,pop)
        original=torch.load(b.ROOT/'models'/f'{experiment}_conditional_ar_rep0.pt',weights_only=False)['generator']
        raw_scores[experiment]=score_cell(experiment,'development','raw_ar',original,z,refs,baselines);del original
        for mean_config in MEANS:
            for backend in BACKENDS:
                name=mean_config['name']+'_'+backend
                state=get_pipeline(experiment,0,mean_config,backend,train)
                development[experiment,name]=score_cell(experiment,'development',name,state['generator'],z,refs,baselines)
                del state
    selection_file=ROOT/'selection.json'
    chosen=choose(development,raw_scores)
    if selection_file.exists():
        saved=json.loads(selection_file.read_text());assert saved['scores']==chosen['scores'] and saved['selected']==chosen['selected'];chosen=saved
    else:k._write_json_atomic(selection_file,chosen)
    selection_hash=digest(selection_file)
    print(json.dumps(dict(event='selection_frozen',**chosen)),flush=True)
    # No downstream coefficient computations or beta-based selection above here.
    outputs=[]
    for experiment in ('observed','semisynthetic'):
        train=training_case(experiment,1,full,indices);z,refs,baselines=references(experiment,'evaluation',train,full,indices,pop)
        models=[]
        for label,name in chosen['selected'].items():
            backend=label.split('_')[-1];cfg=next(v for v in MEANS if v['name']+'_'+backend==name)
            models.append((name,lambda cfg=cfg,backend=backend:get_pipeline(experiment,1,cfg,backend,train)))
        for old in ('conditional_ddpm','conditional_ar'):
            models.append((old,lambda old=old:torch.load(b.ROOT/'models'/f'{experiment}_{old}_rep1.pt',weights_only=False)))
        for name,loader in models:
            state=loader();model=state['generator']
            scored=score_cell(experiment,'evaluation',name,model,z,refs,baselines)
            df=ROOT/'downstream'/f'{experiment}_{name}.json'
            if df.exists():downstream=json.loads(df.read_text())
            else:
                assert digest(selection_file)==selection_hash
                t=time.perf_counter();exp_i=0 if experiment=='observed' else 1
                release=model.generate(20000,b.seed(exp_i,1,3))
                beta=k.ordinary_coefficient(release,b.seed(exp_i,1,5),k.PRIMARY_NUISANCE_SETTINGS)
                if experiment=='semisynthetic':real_beta=torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/contexts/n8000_rep1.pt',weights_only=False).beta_hat_real
                else:
                    rr=[r for r in csv.DictReader((k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv').open()) if int(r['n'])==8000 and int(r['replication'])==1][0]
                    real_beta=float(rr['beta_hat_real'])
                downstream=dict(experiment=experiment,name=name,replication=1,m=20000,beta_hat_synthetic=beta,beta_hat_real=real_beta,
                    delta_train=beta-real_beta,delta_truth=beta-.25 if experiment=='semisynthetic' else None,
                    selection_sha256=selection_hash,computed_unix=time.time(),seconds=time.perf_counter()-t)
                assert downstream['computed_unix']>chosen['freeze_unix'] and np.isfinite(beta)
                k._write_json_atomic(df,downstream)
            for neighborhood,value in scored['scores'].items():
                outputs.append(dict(experiment=experiment,name=name,neighbors=int(neighborhood),conditional_w1=value['w1'],reference_pair_w1=value['reference_pair_w1'],
                    beta_hat_synthetic=downstream['beta_hat_synthetic'],beta_hat_real=downstream['beta_hat_real'],delta_train=downstream['delta_train'],delta_truth=downstream['delta_truth'],
                    development_score=chosen['scores'].get(name),globally_selected=name==chosen['overall_selected']))
            del state,model
    assert digest(selection_file)==selection_hash and len(outputs)==24
    k._write_csv_atomic(ROOT/'evaluation_summary.csv',outputs)
    k._write_csv_atomic(ROOT/'development_summary.csv',[dict(experiment=e,name=n,conditional_w1=v['scores'][str(128 if e=='observed' else 0)]['w1'],combined_selection_score=chosen['scores'][n]) for (e,n),v in development.items()])
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',wall_seconds=time.time()-started,new_density_fits=len(list((ROOT/'models').glob('*.pt'))),
        failures=0,selection=chosen,selection_sha256=selection_hash,coefficient_error_not_used_for_selection=True,
        evaluation_training_replications=1,summary=outputs,caveat='Exploratory development/evaluation split across saved replications0/1; not a new confirmatory dataset. Observed conditional reference is approximate.'))
    print(json.dumps(dict(event='complete',wall_seconds=time.time()-started,selection=chosen)),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
