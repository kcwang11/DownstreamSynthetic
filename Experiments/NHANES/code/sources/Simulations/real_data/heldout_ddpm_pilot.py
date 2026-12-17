"""Exploratory held-out DDPM pilot, isolated from publication results.

Three nested training replications; development-only configuration selection;
independent fixed test reference; no selection for a monotone trend in n.
Run using run_heldout_ddpm_pilot to retain the kernel numerical environment.
"""
from __future__ import annotations
import csv
import json
import os
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from .generators import DdpmSettings, _FiveDimensionalDenoiser, fit_ddpm_generator
from .data import TabularSample, load_california_housing_split

BASE=2026102801
NS=(500,2000,8000)
REPS=3
CANDIDATES=(('original',128,5000),('longer',128,20000),('wider_longer',256,20000))
DIRECTORY=k.RESULTS_DIRECTORY/'heldout_ddpm_pilot'

def seed(*parts): return k._seed(BASE,*parts)

def subset(sample,indices):
 return TabularSample(sample.x[indices],sample.y[indices],sample.z[indices],np.asarray(indices))

class PilotDenoiser(_FiveDimensionalDenoiser):
 def __init__(self,settings,width):
  super().__init__(settings)
  layers=[];input_width=5+settings.time_embedding_dimension
  for _ in range(3):
   layers.extend((nn.Linear(input_width,width),nn.SiLU()));input_width=width
  layers.append(nn.Linear(width,5));self.network=nn.Sequential(*layers)

def save_model(file,state):
 tmp=file.with_suffix(file.suffix+'.tmp')
 with tmp.open('wb') as f:
  torch.save(state,f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,file)

def reference_draw(sample,rep,draw,stage,offset=0):
 # Same records for every candidate and n; paired across comparisons.
 indices=np.random.default_rng(seed(rep,draw,stage)).permutation(sample.x.size)
 return subset(sample,indices[offset:offset+500])

def fidelity(generator,reference,rep,stage,draws):
 values=[];baselines=[]
 for draw in range(draws):
  real=reference_draw(reference,rep,draw,stage)
  second=reference_draw(reference,rep,draw,stage,500)
  synthetic=generator.generate(500,seed(rep,draw,stage,1))
  values.append(k.exact_equal_weight_empirical_w1(real,synthetic))
  baselines.append(k.exact_equal_weight_empirical_w1(real,second))
 return dict(w1=float(np.mean(values)),real_real_w1=float(np.mean(baselines)),
             w1_excess=float(np.mean(np.array(values)-baselines)),draws=draws,w1_values=values)

def load_rows(file,configuration):
 if not file.exists():k._initialize_checkpoint(file,configuration)
 data=file.read_bytes();lines=data.splitlines(keepends=True);valid=0;records=[]
 for i,line in enumerate(lines):
  if not line.endswith(b'\n'):
   assert i==len(lines)-1;break
  try:record=json.loads(line)
  except json.JSONDecodeError:
   assert i==len(lines)-1;break
  records.append(record);valid+=len(line)
 if valid!=len(data):
  with file.open('r+b') as f:f.truncate(valid);f.flush();os.fsync(f.fileno())
 assert records[0]['experiment_configuration']==configuration
 rows=[r['row'] for r in records[1:]]
 keys=[(r['n'],r['replication'],r['m']) for r in rows]
 assert len(keys)==len(set(keys))
 return rows

def main():
 assert torch.cuda.is_available()
 torch.set_float32_matmul_precision('high');torch.set_default_dtype(torch.float32)
 DIRECTORY.mkdir(exist_ok=True)
 config=dict(base_seed=BASE,n=list(NS),replications=REPS,test_size=5000,development_size=2000,
             nested_training=True,candidates=[dict(name=a,width=b,updates=c) for a,b,c in CANDIDATES],
             selection='minimum mean development empirical W1 across all n and replications; no trend selection',
             development_w1_draws=3,test_w1_draws=5,w1_records=500,
             releases='n,5n,20n plus fixed m=10000, deduplicated',
             target='ordinary five-fold HGB coefficient on fixed test sample; not population truth',
             calibration='anchor is ordinary coefficient on training sample, never test coefficient',
             nuisance=k.PRIMARY_NUISANCE_SETTINGS.as_json(),constrained=k.constrained_configuration_json(),
             device='cuda',dtype='float32',amp=False,compile=False,matmul_precision='high',
             architecture='3 hidden layers; SiLU; 200 diffusion steps',optimizer='Adam lr .002 cosine; batch 512',
             versions=dict(torch=torch.__version__))
 config=json.loads(json.dumps(config))
 cf=DIRECTORY/'config.json'
 if cf.exists():
  saved=json.loads(cf.read_text());assert saved['experiment_configuration']==config
  started=saved['started_unix']
 else:
  started=time.time();k._write_json_atomic(cf,dict(experiment_configuration=config,started_unix=started,status='running'))
 full=load_california_housing_split(save_artifacts=False).full
 splitfile=DIRECTORY/'split_indices.npz'
 ordering=np.random.default_rng(seed(1)).permutation(full.x.size)
 test_indices=ordering[:5000];dev_indices=ordering[5000:7000];pool=ordering[7000:]
 if splitfile.exists():
  saved=np.load(splitfile);assert np.array_equal(saved['test'],test_indices)
 else:np.savez_compressed(splitfile,test=test_indices,development=dev_indices,training_pool=pool)
 test=subset(full,test_indices);development=subset(full,dev_indices)
 assert not set(test_indices)&set(pool) and not set(dev_indices)&set(pool)
 referencefile=DIRECTORY/'test_reference.json'
 if referencefile.exists():reference=json.loads(referencefile.read_text())
 else:
  reference=dict(beta=k.ordinary_coefficient(test,seed(2),k.PRIMARY_NUISANCE_SETTINGS),size=5000,analysis_seed=seed(2))
  k._write_json_atomic(referencefile,reference)
 contexts={}
 for rep in range(REPS):
  nested=np.random.default_rng(seed(rep,3)).permutation(pool)
  for n in NS:
   file=DIRECTORY/f'context_n{n}_rep{rep}.pt'
   if file.exists():context=torch.load(file,weights_only=False)
   else:
    real=subset(full,nested[:n]);t=time.perf_counter()
    beta=k.ordinary_coefficient(real,seed(n,rep,4),k.PRIMARY_NUISANCE_SETTINGS)
    beta_seconds=time.perf_counter()-t;t=time.perf_counter()
    bounds=k.estimate_owner_smoothness_bounds(real,k.PRIMARY_NUISANCE_SETTINGS,seed(n,rep,5))
    context=k.RealContext(n,rep,real,beta,bounds,real.matrix_xy_z().std(0),seed(rep,3),seed(n,rep,4),seed(n,rep,5),beta_seconds,time.perf_counter()-t)
    save_model(file,context)
   assert np.array_equal(context.real.row_indices,nested[:n])
   contexts[n,rep]=context
 screen=[]
 for name,width,updates in CANDIDATES:
  for n in NS:
   for rep in range(REPS):
    file=DIRECTORY/f'model_{name}_n{n}_rep{rep}.pt'
    if file.exists():state=torch.load(file,weights_only=False,map_location='cuda')
    else:
     settings=DdpmSettings(device='cuda',optimization_updates=updates,float32_matmul_precision='high')
     t=time.perf_counter()
     # Baseline uses the exact original constructor and initialization.
     factory=None if width==128 else partial(PilotDenoiser,width=width)
     generator=fit_ddpm_generator(contexts[n,rep].real,seed(n,rep,6),settings,denoiser_factory=factory)
     torch.cuda.synchronize()
     state=dict(generator=generator,fit_seconds=time.perf_counter()-t,n=n,replication=rep,name=name,width=width,updates=updates)
     state['development']=fidelity(generator,development,rep,10,3)
     save_model(file,state)
    screen.append(dict(candidate=name,n=n,replication=rep,width=width,updates=updates,fit_seconds=state['fit_seconds'],
                       **{a:b for a,b in state['development'].items() if a!='w1_values'}))
    print(json.dumps(dict(event='development_complete',candidate=name,n=n,replication=rep,w1=state['development']['w1'])),flush=True)
    del state
 k._write_csv_atomic(DIRECTORY/'development_raw.csv',screen)
 scores={name:float(np.mean([r['w1'] for r in screen if r['candidate']==name])) for name,_,_ in CANDIDATES}
 selected=min(scores,key=scores.get)
 selectionfile=DIRECTORY/'selection.json'
 selection=dict(selected=selected,scores=scores,criterion=config['selection'])
 if selectionfile.exists():assert json.loads(selectionfile.read_text())==selection
 else:k._write_json_atomic(selectionfile,selection)
 print(json.dumps(dict(event='configuration_selected',**selection)),flush=True)
 checkpoint=DIRECTORY/'checkpoint.jsonl';rows=load_rows(checkpoint,config)
 completed={(r['n'],r['replication'],r['m']) for r in rows};test_rows=[]
 with checkpoint.open('ab') as handle:
  for n in NS:
   for rep in range(REPS):
    state=torch.load(DIRECTORY/f'model_{selected}_n{n}_rep{rep}.pt',weights_only=False,map_location='cuda')
    generator=state['generator'];metricfile=DIRECTORY/f'test_n{n}_rep{rep}.json'
    if metricfile.exists():metrics=json.loads(metricfile.read_text())
    else:
     metrics=dict(candidate=selected,n=n,replication=rep,**fidelity(generator,test,rep,11,5))
     k._write_json_atomic(metricfile,metrics)
    test_rows.append({a:b for a,b in metrics.items() if a!='w1_values'})
    context=contexts[n,rep]
    for m in sorted({n,5*n,20*n,10000}):
     if (n,rep,m) in completed:continue
     assert m%n==0 or m==10000
     # The shared routine needs only multiplier*n to be integral; n=8000,
     # fixed m=10000 uses exact binary 1.25. SeedSequence needs integer parts,
     # so the shared routine is called with a proxy size for that extra cell.
     if m%n==0:
      row=k._run_sigma_context(context,0.,(m//n,),fitted_generator=generator,cached_w1=metrics['w1'])[0]
     else:
      row=fixed_release(context,generator,m,metrics['w1'])
     del row['sigma'];row['candidate']=selected;row['beta_hat_test_reference']=reference['beta']
     row['generator_seed']=seed(n,rep,6)
     for method in ('ordinary','constrained','calibrated'):
      row[f'delta_test_{method}']=row[f'beta_hat_{method}']-reference['beta']
     row['ddpm_fit_seconds']=state['fit_seconds'];row.pop('kernel_fit_seconds')
     row['ddpm_generation_seconds']=row.pop('kernel_generation_seconds')
     row['w1_excess']=metrics['w1_excess'];row['real_real_w1']=metrics['real_real_w1']
     assert all(np.isfinite(float(v)) for a,v in row.items() if a.startswith(('beta_hat_','delta_')))
     k._append_checkpoint_row(handle,row);rows.append(row);completed.add((n,rep,m))
    print(json.dumps(dict(event='test_and_downstream_complete',n=n,replication=rep,rows=len(rows))),flush=True)
    del state
 for row in rows:
  row['generator_seed']=seed(int(row['n']),int(row['replication']),6)
 rows.sort(key=lambda r:(r['n'],r['replication'],r['m']))
 expected={(n,rep,m) for n in NS for rep in range(REPS) for m in {n,5*n,20*n,10000}}
 assert completed==expected and len(rows)==len(expected)==30
 k._write_csv_atomic(DIRECTORY/'raw.csv',rows)
 k._write_csv_atomic(DIRECTORY/'test_fidelity_raw.csv',test_rows)
 summary=[]
 for n in NS:
  for m in sorted({n,5*n,20*n,10000}):
   rr=[r for r in rows if r['n']==n and r['m']==m]
   for method in ('ordinary','constrained','calibrated'):
    d=np.array([r[f'delta_test_{method}'] for r in rr]);dt=np.array([r[f'delta_{method}'] for r in rr])
    summary.append(dict(n=n,m=m,method=method,replications=len(rr),mean_delta_test=float(d.mean()),rmse_delta_test=float(np.sqrt(np.mean(d*d))),
                        mean_delta_train=float(dt.mean()),rmse_delta_train=float(np.sqrt(np.mean(dt*dt)))))
 k._write_csv_atomic(DIRECTORY/'summary.csv',summary)
 report=dict(status='complete',wall_seconds=time.time()-started,rows=len(rows),development_fits=27,selected_test_fits=9,
             candidate_selection=selection,test_reference=reference,all_finite=True,no_duplicates=True,
             constrained_nonconvergence_rows=sum(not r['constrained_all_converged'] for r in rows),
             test_fidelity_by_n={str(n):dict(mean_w1=float(np.mean([r['w1'] for r in test_rows if r['n']==n])),mean_w1_excess=float(np.mean([r['w1_excess'] for r in test_rows if r['n']==n]))) for n in NS},
             caution='Three-replication exploratory pilot. Test coefficient is an estimate, not population truth. Empirical W1 has sampling error. No configurations selected by test results or monotonicity.')
 k._write_json_atomic(DIRECTORY/'report.json',report)
 k._write_json_atomic(cf,dict(experiment_configuration=config,started_unix=started,status='complete',wall_seconds=report['wall_seconds']))
 print(json.dumps(report),flush=True)

def fixed_release(context,generator,m,w1):
 # Reuse every downstream step, varying only the release-size proxy. The
 # training sample, bounds and owner coefficient are unchanged.
 from dataclasses import replace
 proxy=replace(context,n=m)
 row=k._run_sigma_context(proxy,0.,(1,),fitted_generator=generator,cached_w1=w1)[0]
 row['n']=context.n
 return row

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
