"""Regression-only tuning. Selection uses noisy held-out prediction MSE.

No generators, conditional W1, beta estimation, or oracle mean errors in tuning.
Configurations shared across both experiments; known truth opened only after
selection freezes. Two saved n=8000 training replications used for final fits.
"""
from dataclasses import dataclass
import copy,json,time
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor,GradientBoostingRegressor
from threadpoolctl import threadpool_limits
from . import conditional_mean_tuning as t
from . import conditional_rough_benchmark as b
from . import conditional_improvement_benchmark as old
from . import semisynthetic_housing_pilot as s
from . import within_sample_kernel as k
from .data import load_california_housing_split
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'regression_performance_tuning'
BASE=2026102812
GB=[]
for i,(leaves,leaf,l2,lr,updates) in enumerate(((7,100,10,.03,2000),(15,50,10,.03,2000),(31,50,10,.03,2000),
        (31,20,1,.03,3000),(63,20,10,.03,2000),(15,20,1,.01,4000),(7,20,.1,.05,3000),(31,100,100,.05,2000))):
    GB.append(dict(name=f'hgb_{i}',family='gb',kind='hist',max_leaf_nodes=leaves,min_samples_leaf=leaf,l2_regularization=l2,learning_rate=lr,max_iter=updates))
for i,(depth,trees,lr,leaf) in enumerate(((2,1500,.03,20),(3,1500,.03,20),(4,1500,.03,20),(3,2500,.01,40))):
    GB.append(dict(name=f'gbr_{i}',family='gb',kind='classic',max_depth=depth,n_estimators=trees,learning_rate=lr,min_samples_leaf=leaf,subsample=.8))
NN=[]
for i,(width,layers,activation,wd,lr) in enumerate(((64,2,'tanh',.0001,.001),(128,2,'tanh',.001,.001),
        (128,2,'silu',.0001,.001),(128,3,'silu',.001,.001),(128,3,'relu',.001,.001),
        (256,2,'silu',.001,.003),(256,3,'silu',.01,.001),(128,3,'tanh',.01,.001))):
    NN.append(dict(name=f'mlp_{i}',family='nn',width=width,layers=layers,activation=activation,weight_decay=wd,lr=lr,max_updates=12000,batch_size=512,ema=.995))

def seed(*parts):return k._seed(BASE,*parts)
def mse(pred,target):return np.mean((pred-target)**2,axis=0)
def build_network(config,fit_seed):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(fit_seed);layers=[];width=3
        activation={'silu':nn.SiLU,'tanh':nn.Tanh,'relu':nn.ReLU}[config['activation']]
        for _ in range(config['layers']):layers.extend((nn.Linear(width,config['width']),activation()));width=config['width']
        layers.append(nn.Linear(width,2));return nn.Sequential(*layers).cuda()

@dataclass
class NeuralEnsemble:
    models:list
    def predict(self,z):return np.mean([model.predict(z) for model in self.models],axis=0)

def fit_neural(z,y,config,fit_seed,validation=None,steps=None,schedule_steps=None):
    locz=z.mean(0);sdz=z.std(0);locy=y.mean(0);sdy=y.std(0)
    x=torch.tensor((z-locz)/sdz,device='cuda',dtype=torch.float32)
    target=torch.tensor((y-locy)/sdy,device='cuda',dtype=torch.float32)
    if validation is not None:
        vz,vy=validation
        vx=torch.tensor((vz-locz)/sdz,device='cuda',dtype=torch.float32)
        vt=torch.tensor((vy-locy)/sdy,device='cuda',dtype=torch.float32)
    model=build_network(config,fit_seed);averaged=copy.deepcopy(model).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rng=torch.Generator(device='cuda').manual_seed(fit_seed)
    updates=steps or config['max_updates'];schedule=schedule_steps or config['max_updates']
    best=float('inf');best_step=updates;best_state=None;curve=[]
    for update in range(1,updates+1):
        chosen=torch.randint(len(z),(config['batch_size'],),generator=rng,device='cuda')
        multiplier=.01+.99*.5*(1+np.cos(np.pi*min(update,schedule)/schedule))
        for group in opt.param_groups:group['lr']=config['lr']*multiplier
        opt.zero_grad(set_to_none=True);loss=((model(x[chosen])-target[chosen])**2).mean();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        with torch.no_grad():
            decay=min(config['ema'],(1+update)/(10+update))
            torch._foreach_mul_(list(averaged.parameters()),decay)
            torch._foreach_add_(list(averaged.parameters()),list(model.parameters()),alpha=1-decay)
        if validation is not None and (update%500==0 or update==updates):
            with torch.no_grad():per_target=((averaged(vx)-vt)**2).mean(0).cpu().numpy()
            score=float(per_target.mean());assert np.isfinite(score)
            curve.append(dict(update=update,standardized_mse_x=float(per_target[0]),standardized_mse_y=float(per_target[1])))
            if score<best:
                best=score;best_step=update;best_state={key:value.detach().cpu().clone() for key,value in averaged.state_dict().items()}
    if validation is not None:averaged.load_state_dict(best_state)
    fitted=t.NeuralMeans(averaged.eval(),locz,sdz,locy,sdy,best_step,best if validation is not None else 0.)
    return fitted,curve

def fit_boost(z,y,config,fit_seed):
    params={key:value for key,value in config.items() if key not in ('name','family','kind')}
    cls=HistGradientBoostingRegressor if config['kind']=='hist' else GradientBoostingRegressor
    if config['kind']=='hist':params['early_stopping']=False
    return t.BoostedMeans([cls(**params,random_state=fit_seed+j).fit(z,y[:,j]) for j in range(2)])

def validate_case(train,config,experiment,split):
    exp_i=0 if experiment=='observed' else 1
    path=ROOT/'validation'/f'{experiment}_{config["name"]}_split{split}.json'
    if path.exists():return json.loads(path.read_text())
    order=np.random.default_rng(seed(exp_i,split,1)).permutation(8000);a,v=order[:6400],order[6400:]
    targets=np.column_stack((train.x,train.y));fit_seed=seed(exp_i,split,2);start=time.perf_counter()
    if config['family']=='nn':fitted,curve=fit_neural(train.z[a],targets[a],config,fit_seed,(train.z[v],targets[v]))
    else:fitted=fit_boost(train.z[a],targets[a],config,fit_seed);curve=[]
    errors=mse(fitted.predict(train.z[v]),targets[v]);variance=targets[a].var(0)
    row=dict(experiment=experiment,name=config['name'],family=config['family'],split=split,
        mse_x=float(errors[0]),mse_y=float(errors[1]),standardized_mse_x=float(errors[0]/variance[0]),
        standardized_mse_y=float(errors[1]/variance[1]),selected_updates=fitted.selected_updates if config['family']=='nn' else None,
        seconds=time.perf_counter()-start,curve=curve)
    k._write_json_atomic(path,row)
    print(json.dumps(dict(event='validation_complete',**{key:value for key,value in row.items() if key!='curve'})),flush=True)
    del fitted
    return row

def score(rows,name):
    rr=[r for r in rows if r['name']==name]
    return float(np.mean([r['standardized_mse_x']+r['standardized_mse_y'] for r in rr])/2)

def main():
    assert torch.cuda.is_available();torch.set_float32_matmul_precision('high');torch.set_default_dtype(torch.float32)
    ROOT.mkdir(exist_ok=True)
    for directory in ('validation','models'):(ROOT/directory).mkdir(exist_ok=True)
    configs=GB+NN
    configuration=dict(base_seed=BASE,n=8000,gradient_boosting_grid=GB,neural_grid=NN,
        selection='Standardized held-out regression MSE for X and Y, equal weight across both experiments; no conditional W1, oracle functions, or downstream beta',
        protocol='Rep0: one 80/20 screen; top two settings per family get second independent 80/20 split; select by average of both splits',
        neural='Plain input-standardized MLP, cosine AdamW, EMA parameters; validation chooses training checkpoint; final full-training single network and predeclared 3-seed ensemble',
        final='Same chosen configurations across experiments; refit on n8000 replications0 and1; evaluate known means only after selection freezes',
        budget='20 screened configurations; two shortlisted per family; no new generative fits')
    if (ROOT/'config.json').exists():assert json.loads((ROOT/'config.json').read_text())==json.loads(json.dumps(configuration))
    else:k._write_json_atomic(ROOT/'config.json',configuration)
    start=time.perf_counter();full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz')
    rows=[]
    print(json.dumps(dict(event='start',configuration=configuration)),flush=True)
    for experiment in ('observed','semisynthetic'):
        train=t.training_case(experiment,0,full,indices)
        for cfg in configs:rows.append(validate_case(train,cfg,experiment,0))
    shortlist={family:sorted([cfg['name'] for cfg in configs if cfg['family']==family],key=lambda name:score(rows,name))[:2] for family in ('gb','nn')}
    k._write_json_atomic(ROOT/'shortlist.json',shortlist)
    for experiment in ('observed','semisynthetic'):
        train=t.training_case(experiment,0,full,indices)
        for family,names in shortlist.items():
            for name in names:rows.append(validate_case(train,next(cfg for cfg in configs if cfg['name']==name),experiment,1))
    chosen={family:min(names,key=lambda name:score(rows,name)) for family,names in shortlist.items()}
    selection=dict(configurations={family:next(cfg for cfg in configs if cfg['name']==name) for family,name in chosen.items()},
        scores={name:score(rows,name) for names in shortlist.values() for name in names},oracle_used=False,beta_used=False,conditional_w1_used=False,
        freeze_unix=time.time(),shortlist=shortlist)
    neural_steps=[r['selected_updates'] for r in rows if r['name']==chosen['nn']]
    selection['neural_refit_updates']=int(np.median(neural_steps)*1.25)
    selection['neural_refit_schedule_updates']=15000
    selection_file=ROOT/'selection.json'
    if selection_file.exists():
        saved=json.loads(selection_file.read_text());assert saved['configurations']==selection['configurations'] and saved['scores']==selection['scores'];selection=saved
    else:k._write_json_atomic(selection_file,selection)
    frozen=t.digest(selection_file)
    print(json.dumps(dict(event='regression_selection_frozen',**selection)),flush=True)
    # Opening population functions is deliberately deferred until after selection.
    pop=s.population();f,g=pop.functions(pop.z_support);truth=np.column_stack((f,.25*f+g))
    results=[]
    for experiment in ('observed','semisynthetic'):
        exp_i=0 if experiment=='observed' else 1
        for rep in (0,1):
            train=t.training_case(experiment,rep,full,indices);targets=np.column_stack((train.x,train.y))
            fitted={}
            for family in ('gb','nn'):
                cfg=selection['configurations'][family];model_file=ROOT/'models'/f'{experiment}_{family}_rep{rep}.pt'
                if model_file.exists():state=torch.load(model_file,weights_only=False);assert state['training_sha256']==b.fingerprint(train)
                else:
                    stamp=time.time();fit_start=time.perf_counter()
                    if family=='gb':models=[fit_boost(train.z,targets,cfg,seed(exp_i,rep,9))]
                    else:
                        models=[fit_neural(train.z,targets,cfg,seed(exp_i,rep,member,9),steps=selection['neural_refit_updates'],schedule_steps=selection['neural_refit_schedule_updates'])[0] for member in range(3)]
                    state=dict(models=models,training_sha256=b.fingerprint(train),selection_sha256=frozen,fit_seconds=time.perf_counter()-fit_start,fit_started_unix=stamp)
                    save_model(model_file,state)
                assert state['selection_sha256']==frozen
                fitted[family]=state['models'][0]
                if family=='nn':fitted['nn_ensemble']=NeuralEnsemble(state['models'])
            source=torch.load(old.ROOT/'models'/f'{experiment}_residual_ar_rep{rep}.pt',weights_only=False)['generator']
            fitted['rbf']=source.means
            for family,model in fitted.items():
                if experiment=='semisynthetic':
                    prediction=model.predict(pop.z_support);error=prediction-truth
                    # Unseen covariates: report separately, without using them for selection.
                    seen={tuple(row) for row in train.z};unseen=np.array([tuple(row) not in seen for row in pop.z_support])
                    row=dict(experiment=experiment,replication=rep,family=family,rmse_x=float(np.sqrt(np.mean(error[:,0]**2))),rmse_y=float(np.sqrt(np.mean(error[:,1]**2))),
                        unseen_z_rmse_x=float(np.sqrt(np.mean(error[unseen,0]**2))),unseen_z_rmse_y=float(np.sqrt(np.mean(error[unseen,1]**2))),
                        criterion='True conditional-mean RMSE; full empirical population Z support')
                else:
                    pool=indices[f'heldout_rep{rep}'];prediction=model.predict(full.z[pool]);error=prediction-np.column_stack((full.x[pool],full.y[pool]))
                    row=dict(experiment=experiment,replication=rep,family=family,rmse_x=float(np.sqrt(np.mean(error[:,0]**2))),rmse_y=float(np.sqrt(np.mean(error[:,1]**2))),
                        unseen_z_rmse_x=None,unseen_z_rmse_y=None,criterion='Held-out outcome prediction RMSE; includes irreducible noise, not true mean error')
                results.append(row)
            print(json.dumps(dict(event='final_regression_evaluation',experiment=experiment,replication=rep)),flush=True)
    summary=[]
    for experiment in ('observed','semisynthetic'):
        for family in ('rbf','gb','nn','nn_ensemble'):
            rr=[r for r in results if r['experiment']==experiment and r['family']==family]
            row=dict(experiment=experiment,family=family,rmse_x=float(np.sqrt(np.mean([r['rmse_x']**2 for r in rr]))),rmse_y=float(np.sqrt(np.mean([r['rmse_y']**2 for r in rr]))),replications=2)
            if experiment=='semisynthetic':
                row['unseen_z_rmse_x']=float(np.sqrt(np.mean([r['unseen_z_rmse_x']**2 for r in rr])))
                row['unseen_z_rmse_y']=float(np.sqrt(np.mean([r['unseen_z_rmse_y']**2 for r in rr])))
            else:row['unseen_z_rmse_x']=None;row['unseen_z_rmse_y']=None
            summary.append(row)
    assert t.digest(selection_file)==frozen and len(results)==16
    validation_fields=sorted({key for row in rows for key in row if key!='curve'})
    k._write_csv_atomic(ROOT/'validation_raw.csv',[{key:row.get(key) for key in validation_fields} for row in rows])
    k._write_csv_atomic(ROOT/'evaluation_raw.csv',results);k._write_csv_atomic(ROOT/'summary.csv',summary)
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',wall_seconds=time.perf_counter()-start,selection=selection,selection_sha256=frozen,
        validation_fits=len(rows),new_generative_fits=0,coefficient_estimates_computed=0,all_finite=all(np.isfinite(r['rmse_x']) and np.isfinite(r['rmse_y']) for r in results),summary=summary,
        caveat='Exploratory regression study. Selection uses two repeated validation splits of replication0 across both experiments. Replication1 and oracle-mean evaluations do not enter selection. Neural ensemble is predeclared.'))
    print(json.dumps(dict(event='complete',wall_seconds=time.perf_counter()-start,summary=summary)),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
