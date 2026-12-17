"""Exploratory alternatives to the fixed DDPM on existing held-out pilot splits.

Uses development W1 alone to select one configuration per model family.
Reuses the prior exploratory test benchmark; no claim of a new confirmatory test.
"""
from __future__ import annotations
import csv,json,os,time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from .heldout_ddpm_pilot import DIRECTORY as PILOT,NS,REPS,subset,save_model,seed as pilot_seed
from .data import TabularSample,load_california_housing_split
from .generators import KernelGenerator,GmmGenerator

ROOT=k.RESULTS_DIRECTORY/'generator_comparison_pilot'
BASE=2026102901
CANDIDATES=[dict(name=f'gmm_{c}',family='gmm',components=c) for c in (8,32,64)]+[
 dict(name=f'rank_gmm_{c}',family='rank_gmm',components=c) for c in (32,64)]+[
 dict(name='armdn_standard',family='armdn',components=10,width=128,updates=8000,rank=False),
 dict(name='armdn_rank',family='armdn',components=20,width=128,updates=8000,rank=True),
 dict(name='kernel_001',family='kernel',sigma=.01),dict(name='kernel_010',family='kernel',sigma=.1)]

def seed(*parts):return k._seed(BASE,*parts)

@dataclass
class TransformedGenerator:
 generator:object
 transformer:object
 def generate(self,size,seed):
  matrix=self.generator.generate(size,seed).matrix_xy_z()
  return TabularSample.from_matrix_xy_z(self.transformer.inverse_transform(matrix))

class MixtureNet(nn.Module):
 def __init__(self,inputs,width,components):
  super().__init__();self.inputs=inputs;self.components=components
  self.net=nn.Sequential(nn.Linear(max(inputs,1),width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3*components))
 def forward(self,x):
  if self.inputs==0:x=torch.ones((x.shape[0],1),device=x.device)
  logits,means,raw=self.net(x).chunk(3,-1)
  scales=.025+torch.nn.functional.softplus(raw)
  return logits,means,scales

@dataclass
class AutoregressiveMixture:
 networks:object
 location:np.ndarray
 scale:np.ndarray
 transformer:object
 losses:list
 order:tuple=(2,3,4,0,1)
 @torch.no_grad()
 def generate(self,size,seed):
  rng=torch.Generator(device='cuda').manual_seed(seed)
  vals=torch.empty((size,5),device='cuda')
  for d,net in enumerate(self.networks):
   logits,means,scales=net(vals[:,:d])
   component=torch.multinomial(torch.softmax(logits,-1),1,generator=rng)
   mu=means.gather(1,component).squeeze(1);sd=scales.gather(1,component).squeeze(1)
   vals[:,d]=mu+sd*torch.randn((size,),generator=rng,device='cuda')
  reordered=vals.cpu().numpy()*self.scale+self.location
  matrix=np.empty_like(reordered);matrix[:,self.order]=reordered
  if self.transformer is not None:matrix=self.transformer.inverse_transform(matrix)
  assert np.isfinite(matrix).all()
  return TabularSample.from_matrix_xy_z(matrix)

def transformer_for(matrix):
 return QuantileTransformer(n_quantiles=min(1000,len(matrix)),output_distribution='normal',subsample=None,random_state=0).fit(matrix)

def fit_armdn(sample,config,fit_seed):
 matrix=sample.matrix_xy_z();transformer=transformer_for(matrix) if config['rank'] else None
 transformed=transformer.transform(matrix) if transformer is not None else matrix
 transformed=transformed[:,(2,3,4,0,1)];location=transformed.mean(0);scale=transformed.std(0)
 data=torch.tensor((transformed-location)/scale,dtype=torch.float32,device='cuda')
 with torch.random.fork_rng(devices=[0]):
  torch.manual_seed(fit_seed)
  networks=nn.ModuleList([MixtureNet(d,config['width'],config['components']) for d in range(5)]).cuda()
 optimizer=torch.optim.AdamW(networks.parameters(),lr=.001,weight_decay=1e-4)
 rng=torch.Generator(device='cuda').manual_seed(fit_seed);losses=[]
 for step in range(config['updates']):
  batch=data[torch.randint(len(data),(512,),device='cuda',generator=rng)]
  loss=0
  for d,net in enumerate(networks):
   logits,means,scales=net(batch[:,:d]);target=batch[:,d,None]
   log_density=-.5*((target-means)/scales)**2-torch.log(scales)-.5*np.log(2*np.pi)
   loss=loss-torch.logsumexp(torch.log_softmax(logits,-1)+log_density,-1).mean()
  optimizer.zero_grad(set_to_none=True);loss.backward()
  torch.nn.utils.clip_grad_norm_(networks.parameters(),5.)
  for group in optimizer.param_groups:group['lr']=.001*.5*(1+np.cos(np.pi*step/(config['updates']-1)))
  optimizer.step();losses.append(loss.detach())
 assert torch.isfinite(torch.stack(losses)).all()
 networks.eval()
 return AutoregressiveMixture(networks,location,scale,transformer,torch.stack(losses).cpu().tolist())

def fit_model(sample,config,fit_seed):
 if config['family']=='armdn':return fit_armdn(sample,config,fit_seed)
 if config['family']=='kernel':return KernelGenerator(sample.matrix_xy_z(),config['sigma'],sample.matrix_xy_z().std(0))
 matrix=sample.matrix_xy_z();transformer=transformer_for(matrix) if config['family']=='rank_gmm' else None
 transformed=transformer.transform(matrix) if transformer is not None else matrix
 location=transformed.mean(0);scale=transformed.std(0)
 model=GaussianMixture(n_components=config['components'],covariance_type='full',n_init=2,max_iter=300,
                       reg_covar=1e-3,random_state=fit_seed).fit((transformed-location)/scale)
 generator=GmmGenerator(model,location,scale)
 return TransformedGenerator(generator,transformer) if transformer is not None else generator

def metric(generator,reference,rep,stage,size,draws):
 result=[]
 for draw in range(draws):
  indices=np.random.default_rng(seed(rep,stage,draw)).permutation(len(reference.x))
  real=subset(reference,indices[:size]);syn=generator.generate(size,seed(rep,stage,draw,1))
  result.append(k.exact_equal_weight_empirical_w1(real,syn))
 return dict(w1=float(np.mean(result)),values=result)

def expected_fit_seed(config,n,rep):
 idx=next(i for i,c in enumerate(CANDIDATES) if c['name']==config['name'])
 return seed(n,rep,idx,4)

def model_path(name,n,rep):return ROOT/f'model_{name}_n{n}_rep{rep}.pt'

def load_generator(name,n,rep):
 if name=='ddpm_longer':file=PILOT/f'model_longer_n{n}_rep{rep}.pt'
 else:file=model_path(name,n,rep)
 return torch.load(file,weights_only=False,map_location='cuda')['generator']

def main():
 assert torch.cuda.is_available();torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
 ROOT.mkdir(exist_ok=True)
 configuration=json.loads(json.dumps(dict(base_seed=BASE,candidates=CANDIDATES,n=list(NS),replications=REPS,
  split_source=str(PILOT/'split_indices.npz'),selection='minimum average development W1 within each family across all n and replications; no test selection',
  development_metric=dict(records=1000,draws=2),test_metric=dict(records=2000,draws=3),m=10000,
  test_status='reused exploratory benchmark, not a fresh confirmatory test',
  armdn=dict(factorization='latitude,longitude,houseage,income,value',layers=2,activation='SiLU',optimizer='AdamW',lr=.001,weight_decay=.0001,batch=512,minimum_scale=.025,gradient_clip=5),
  rank_transform='training-only empirical Gaussian quantiles, up to 1000 knots',
  gmm=dict(covariance='full',n_init=2,max_iter=300,reg_covar=.001),
  numerical_versions=dict(torch=torch.__version__))))
 cf=ROOT/'config.json'
 if cf.exists():
  config=json.loads(cf.read_text());assert config['experiment_configuration']==configuration;started=config['started_unix']
 else:
  started=time.time();k._write_json_atomic(cf,dict(experiment_configuration=configuration,started_unix=started,status='running'))
 split=np.load(PILOT/'split_indices.npz');full=load_california_housing_split(save_artifacts=False).full
 development=subset(full,split['development']);test=subset(full,split['test'])
 contexts={(n,r):torch.load(PILOT/f'context_n{n}_rep{r}.pt',weights_only=False) for n in NS for r in range(REPS)}
 for context in contexts.values():
  assert not set(context.real.row_indices)&set(split['test'])
  assert not set(context.real.row_indices)&set(split['development'])
 development_rows=[]
 for config in CANDIDATES:
  for n in NS:
   for rep in range(REPS):
    file=model_path(config['name'],n,rep)
    if file.exists():state=torch.load(file,weights_only=False,map_location='cuda')
    else:
     t=time.perf_counter();fit_seed=expected_fit_seed(config,n,rep)
     generator=fit_model(contexts[n,rep].real,config,fit_seed)
     torch.cuda.synchronize();fit_seconds=time.perf_counter()-t
     state=dict(generator=generator,fit_seed=fit_seed,fit_seconds=fit_seconds,configuration=config,
                development=metric(generator,development,rep,10,1000,2))
     save_model(file,state)
    development_rows.append(dict(candidate=config['name'],family=config['family'],n=n,replication=rep,
                                  w1=state['development']['w1'],fit_seconds=state['fit_seconds']))
    print(json.dumps(dict(event='development_complete',candidate=config['name'],n=n,replication=rep,w1=state['development']['w1'])),flush=True)
    del state
 for n in NS:
  for rep in range(REPS):
   file=ROOT/f'development_ddpm_n{n}_rep{rep}.json'
   if file.exists():ddpm_metrics=json.loads(file.read_text())
   else:
    generator=load_generator('ddpm_longer',n,rep)
    ddpm_metrics=metric(generator,development,rep,10,1000,2)
    k._write_json_atomic(file,ddpm_metrics)
   development_rows.append(dict(candidate='ddpm_longer',family='ddpm',n=n,replication=rep,w1=ddpm_metrics['w1'],fit_seconds=0))
 k._write_csv_atomic(ROOT/'development_raw.csv',development_rows)
 families=('gmm','rank_gmm','armdn','kernel','ddpm');selected={};scores={}
 for family in families:
  names=sorted({r['candidate'] for r in development_rows if r['family']==family})
  scores[family]={name:float(np.mean([r['w1'] for r in development_rows if r['candidate']==name])) for name in names}
  selected[family]=min(scores[family],key=scores[family].get)
 selection=dict(selected=selected,development_scores=scores)
 sf=ROOT/'selection.json'
 if sf.exists():assert json.loads(sf.read_text())==selection
 else:k._write_json_atomic(sf,selection)
 print(json.dumps(dict(event='selected',**selection)),flush=True)
 reference=json.loads((PILOT/'test_reference.json').read_text())
 test_rows=[];rows=[]
 for family,name in selected.items():
  for n in NS:
   for rep in range(REPS):
    generator=load_generator(name,n,rep)
    mf=ROOT/f'test_{name}_n{n}_rep{rep}.json'
    if mf.exists():metrics=json.loads(mf.read_text())
    else:
     metrics=metric(generator,test,rep,11,2000,3)
     k._write_json_atomic(mf,metrics)
    test_rows.append(dict(family=family,candidate=name,n=n,replication=rep,w1=metrics['w1']))
    rf=ROOT/f'result_{name}_n{n}_rep{rep}.json'
    if rf.exists():row=json.loads(rf.read_text())
    else:
     from .heldout_ddpm_pilot import fixed_release
     context=contexts[n,rep]
     # All families use identical release and analysis seeds for paired comparisons.
     if 10000%n==0:row=k._run_sigma_context(context,0.,(10000//n,),fitted_generator=generator,cached_w1=metrics['w1'])[0]
     else:row=fixed_release(context,generator,10000,metrics['w1'])
     row.pop('sigma');row.pop('generator_seed');row.pop('kernel_fit_seconds');row['generation_seconds']=row.pop('kernel_generation_seconds')
     row['family']=family;row['candidate']=name;row['beta_hat_test_reference']=reference['beta']
     for method in ('ordinary','constrained','calibrated'):row[f'delta_test_{method}']=row[f'beta_hat_{method}']-reference['beta']
     assert all(np.isfinite(float(v)) for a,v in row.items() if a.startswith(('beta_hat_','delta_')))
     k._write_json_atomic(rf,row)
    rows.append(row)
    print(json.dumps(dict(event='evaluation_complete',candidate=name,n=n,replication=rep)),flush=True)
    del generator
 # A real-real floor using the identical test draws and sample size.
 baselines=[]
 for rep in range(REPS):
  for draw in range(3):
   indices=np.random.default_rng(seed(rep,11,draw)).permutation(len(test.x))
   baselines.append(k.exact_equal_weight_empirical_w1(subset(test,indices[:2000]),subset(test,indices[2000:4000])))
 k._write_csv_atomic(ROOT/'raw.csv',rows);k._write_csv_atomic(ROOT/'test_fidelity_raw.csv',test_rows)
 summary=[]
 for family,name in selected.items():
  for n in NS:
   rr=[r for r in rows if r['family']==family and r['n']==n]
   fidelity_rows=[r['w1'] for r in test_rows if r['family']==family and r['n']==n]
   for method in ('ordinary','constrained','calibrated'):
    delta=np.array([r[f'delta_test_{method}'] for r in rr])
    summary.append(dict(family=family,candidate=name,n=n,m=10000,method=method,replications=3,
      mean_w1=float(np.mean(fidelity_rows)),real_real_w1=float(np.mean(baselines)),mean_delta_test=float(delta.mean()),rmse_delta_test=float(np.sqrt(np.mean(delta**2)))))
 assert len(rows)==45 and len({(r['family'],r['n'],r['replication']) for r in rows})==45
 k._write_csv_atomic(ROOT/'summary.csv',summary)
 report=dict(status='complete',wall_seconds=time.time()-started,development_new_fits=len(CANDIDATES)*9,
             evaluated_fits=45,rows=len(rows),real_real_w1=float(np.mean(baselines)),test_reference=reference,
             selection=selection,all_finite=True,constrained_nonconvergence_rows=sum(not r['constrained_all_converged'] for r in rows),
             caveat='Exploratory three-replication comparison on previously examined test benchmark. Selection uses development W1 only; no claims of significance.')
 k._write_json_atomic(ROOT/'report.json',report)
 k._write_json_atomic(cf,dict(experiment_configuration=configuration,started_unix=started,status='complete',wall_seconds=report['wall_seconds']))
 print(json.dumps(report),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
