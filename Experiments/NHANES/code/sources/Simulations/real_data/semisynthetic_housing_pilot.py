"""Known-truth housing semisynthetic pilot.

X=f(Z)+V; Y=beta0*X+g(Z)+U. Z is drawn iid from a frozen empirical
housing covariate population; V~Uniform[-1.5,1.5], U~Uniform[-.75,.75]
are mutually independent and independent of Z. Hence beta(P)=beta0 exactly.
Functions are smooth RBF/ridge fits learned on a separate construction set,
then frozen before any generator is trained. Remedies never receive beta0.
"""
from __future__ import annotations
import csv,json,time,hashlib
from dataclasses import dataclass,replace
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from .data import TabularSample,load_california_housing_split
from .generators import DdpmSettings,fit_ddpm_generator
from .generator_comparison_pilot import fit_model
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'semisynthetic_housing_pilot'
BASE=2026103201
NS=(500,2000,8000)
MS=(2000,10000)
REPS=3
BETA0=.25
MODELS=(dict(name='ddpm',updates=20000,width=128),
        dict(name='armdn',family='armdn',components=20,width=128,updates=8000,rank=True),
        dict(name='rank_gmm',family='rank_gmm',components=64))

def seed(*parts):return k._seed(BASE,*parts)

def features(z,centers):
 terms=[z]
 terms.append(np.column_stack([z[:,i]*z[:,j] for i in range(3) for j in range(i,3)]))
 distance=np.sum((z[:,None,:]-centers[None,:,:])**2,axis=2)
 for width in (.08,.25):terms.append(np.exp(-distance/(2*width**2)))
 return np.column_stack(terms)

@dataclass
class FrozenPopulation:
 z_support:np.ndarray
 centers:np.ndarray
 coefficients:np.ndarray
 intercept:np.ndarray
 def functions(self,z):
  predictions=features(np.asarray(z),self.centers)@self.coefficients.T+self.intercept
  return predictions[:,0],predictions[:,1]
 def generate(self,size,seed):
  rng=np.random.default_rng(seed)
  z=self.z_support[rng.integers(len(self.z_support),size=size)].copy()
  f,g=self.functions(z)
  x=f+rng.uniform(-1.5,1.5,size)
  y=BETA0*x+g+rng.uniform(-.75,.75,size)
  return TabularSample(x,y,z)

def population():
 file=ROOT/'population.pt'
 if file.exists():return torch.load(file,weights_only=False)
 full=load_california_housing_split(save_artifacts=False).full
 order=np.random.default_rng(seed(1)).permutation(len(full.x))
 construction=order[:4000];support=order[4000:]
 centers=KMeans(n_clusters=24,n_init=10,random_state=seed(2)).fit(full.z[construction]).cluster_centers_
 design=features(full.z[construction],centers)
 fit=Ridge(alpha=1.).fit(design,np.column_stack((full.x[construction],full.y[construction]-BETA0*full.x[construction])))
 pop=FrozenPopulation(full.z[support].copy(),centers,fit.coef_,fit.intercept_)
 save_model(file,pop)
 np.savez_compressed(ROOT/'construction_indices.npz',construction=construction,covariate_support=support)
 f,g=pop.functions(pop.z_support)
 k._write_json_atomic(ROOT/'population_definition.json',dict(beta0=BETA0,
  equations=['X=f(Z)+V','Y=beta0*X+g(Z)+U'],v_distribution='Uniform[-1.5,1.5]',u_distribution='Uniform[-.75,.75]',
  noise_independence='U,V,Z mutually independent',residual_predictor_variance=.75,residual_outcome_noise_variance=.1875,
  construction_records=4000,z_support_records=len(support),
  functions='Frozen ridge(alpha=1) on linear/quadratic terms and 24 RBF centers at widths .08 and .25',
  f_range=[float(f.min()),float(f.max())],g_range=[float(g.min()),float(g.max())],
  no_clipping=True,house_age='Numerical in all generators and analyses',
  repeated_z='Allowed across independent draws from empirical covariate population; X,Y noises are freshly independent',
  coefficient_identity='E[(X-f(Z))*(Y-beta0*f(Z)-g(Z))] / E[(X-f(Z))^2] = beta0 because E[V*U]=0'))
 return pop

def fingerprint(sample):return hashlib.sha256(sample.matrix_xy_z().tobytes()).hexdigest()

def diagnostics(sample,pop):
 f,g=pop.functions(sample.z);v=sample.x-f;u=sample.y-BETA0*sample.x-g
 return dict(oracle_residual_beta=float(BETA0+np.mean(v*u)/np.mean(v*v)),
  v_mean=float(v.mean()),u_mean=float(u.mean()),v_second_moment=float(np.mean(v*v)),
  u_second_moment=float(np.mean(u*u)),vu_moment=float(np.mean(v*u)),
  x_noise_support_violation=float(np.mean(np.abs(v)>1.5+1e-9)),
  y_noise_support_violation=float(np.mean(np.abs(u)>.75+1e-9)))

def evaluate_fidelity(generator,pop,rep):
 values=[];baseline=[]
 for draw in range(3):
  real=pop.generate(2000,seed(rep,draw,10))
  other=pop.generate(2000,seed(rep,draw,11))
  synthetic=generator.generate(2000,seed(rep,draw,12))
  assert np.isfinite(synthetic.matrix_xy_z()).all()
  values.append(k.exact_equal_weight_empirical_w1(real,synthetic))
  baseline.append(k.exact_equal_weight_empirical_w1(real,other))
 audit=generator.generate(10000,seed(rep,13))
 return dict(w1=float(np.mean(values)),real_real_w1=float(np.mean(baseline)),w1_draws=values,
             real_real_w1_draws=baseline,**diagnostics(audit,pop))

def main():
 assert torch.cuda.is_available();torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
 ROOT.mkdir(exist_ok=True)
 config=json.loads(json.dumps(dict(base_seed=BASE,beta0=BETA0,n=list(NS),m=list(MS),replications=REPS,models=list(MODELS),
  construction='Separate 4000 real records for frozen f,g; empirical Z support from remaining records',
  training='Nested iid semisynthetic samples within replication; independent new noise on each record',
  evaluation='Independent exact-population draws; true coefficient beta0 is evaluation target only',
  w1_records=2000,w1_draws=3,conditional_diagnostics_records=10000,
  genuine_controls='Same estimators and calibration procedure on independent true-population draws, with training-sample bounds and calibration anchor',
  calibration_anchor='Ordinary coefficient estimated on the n-record training sample, never beta0',
  constrained_bounds='Existing owner smoothness estimation using n-record training sample only; no oracle bounds',
  nuisance=k.PRIMARY_NUISANCE_SETTINGS.as_json(),constrained=k.constrained_configuration_json(),
  analysis_seeds='Shared kernel routine uses release-size proxy n=m, multiplier=1; same seeds across models and n, preserving matched comparisons',
  device='cuda',dtype='float32',amp=False,compile=False,matmul_precision='high',
  selection='None; configurations locked before generation of experimental samples')))
 cf=ROOT/'config.json'
 if cf.exists():
  saved=json.loads(cf.read_text());assert saved['experiment_configuration']==config;started=saved['started_unix']
 else:
  started=time.time();k._write_json_atomic(cf,dict(experiment_configuration=config,started_unix=started,status='running'))
 pop=population()
 validation_file=ROOT/'population_validation.json'
 if not validation_file.exists():
  check=pop.generate(100000,seed(3));d=diagnostics(check,pop)
  assert abs(d['oracle_residual_beta']-BETA0)<6*np.sqrt(.1875/(100000*.75))
  assert d['x_noise_support_violation']==0 and d['y_noise_support_violation']==0
  k._write_json_atomic(validation_file,dict(exact_beta0=BETA0,monte_carlo_records=100000,**d))
 contexts={};hashes={}
 for rep in range(REPS):
  train=pop.generate(max(NS),seed(rep,20));hashes[f'training_rep{rep}']=fingerprint(train)
  for n in NS:
   real=TabularSample(train.x[:n].copy(),train.y[:n].copy(),train.z[:n].copy())
   file=ROOT/f'context_n{n}_rep{rep}.pt'
   if file.exists():context=torch.load(file,weights_only=False)
   else:
    t=time.perf_counter();beta=k.ordinary_coefficient(real,seed(n,rep,21),k.PRIMARY_NUISANCE_SETTINGS)
    beta_seconds=time.perf_counter()-t;t=time.perf_counter()
    bounds=k.estimate_owner_smoothness_bounds(real,k.PRIMARY_NUISANCE_SETTINGS,seed(n,rep,22))
    context=k.RealContext(n,rep,real,beta,bounds,real.matrix_xy_z().std(0),seed(rep,20),seed(n,rep,21),seed(n,rep,22),beta_seconds,time.perf_counter()-t)
    save_model(file,context)
   assert fingerprint(context.real)==fingerprint(real)
   contexts[n,rep]=context
 k._write_json_atomic(ROOT/'training_sample_hashes.json',hashes)
 rows=[];fidelity_rows=[]
 # Genuine-data controls first: establishes estimator behavior before generator interpretation.
 for model_index,model in enumerate((dict(name='genuine'),)+MODELS):
  name=model['name']
  for n in NS:
   for rep in range(REPS):
    context=contexts[n,rep];fit_seconds=0.
    if name=='genuine':generator=pop;fit_seed=None
    else:
     file=ROOT/f'model_{name}_n{n}_rep{rep}.pt'
     if file.exists():state=torch.load(file,weights_only=False,map_location='cuda')
     else:
      fit_seed=seed(model_index,n,rep,30);t=time.perf_counter()
      if name=='ddpm':
       settings=DdpmSettings(device='cuda',optimization_updates=20000,float32_matmul_precision='high')
       generator=fit_ddpm_generator(context.real,fit_seed,settings)
      else:generator=fit_model(context.real,model,fit_seed)
      torch.cuda.synchronize();fit_seconds=time.perf_counter()-t
      state=dict(generator=generator,fit_seed=fit_seed,fit_seconds=fit_seconds,configuration=model)
      save_model(file,state)
     generator=state['generator'];fit_seed=state['fit_seed'];fit_seconds=state['fit_seconds']
    metric_file=ROOT/f'fidelity_{name}_n{n}_rep{rep}.json'
    if metric_file.exists():metrics=json.loads(metric_file.read_text())
    else:
     metrics=evaluate_fidelity(generator,pop,rep)
     k._write_json_atomic(metric_file,metrics)
    fidelity_rows.append(dict(generator=name,n=n,replication=rep,fit_seconds=fit_seconds,
                             **{a:b for a,b in metrics.items() if not a.endswith('_draws')}))
    for m in MS:
     rowfile=ROOT/f'result_{name}_n{n}_rep{rep}_m{m}.json'
     if rowfile.exists():row=json.loads(rowfile.read_text())
     else:
      proxy=replace(context,n=m)
      row=k._run_sigma_context(proxy,0.,(1,),fitted_generator=generator,cached_w1=metrics['w1'])[0]
      row['n']=n;row.pop('sigma');row.pop('generator_seed');row.pop('kernel_fit_seconds')
      row['generation_seconds']=row.pop('kernel_generation_seconds')
      row['generator']=name;row['fit_seed']=fit_seed;row['fit_seconds']=fit_seconds;row['beta0']=BETA0
      for method in ('ordinary','constrained','calibrated'):
       row[f'delta_train_{method}']=row[f'delta_{method}']
       row[f'delta_{method}']=row[f'beta_hat_{method}']-BETA0
      assert all(np.isfinite(float(v)) for a,v in row.items() if a.startswith(('beta_hat_','delta_')))
      k._write_json_atomic(rowfile,row)
     rows.append(row)
    print(json.dumps(dict(event='cell_block_complete',generator=name,n=n,replication=rep,completed_rows=len(rows))),flush=True)
    if name!='genuine':del state
    del generator
 assert len(rows)==72 and len({(r['generator'],r['n'],r['replication'],r['m']) for r in rows})==72
 assert len(list(ROOT.glob('model_*.pt')))==27
 k._write_csv_atomic(ROOT/'raw.csv',rows);k._write_csv_atomic(ROOT/'fidelity_raw.csv',fidelity_rows)
 summary=[]
 for name in ('genuine','ddpm','armdn','rank_gmm'):
  for n in NS:
   fr=[r for r in fidelity_rows if r['generator']==name and r['n']==n]
   for m in MS:
    rr=[r for r in rows if r['generator']==name and r['n']==n and r['m']==m]
    for method in ('ordinary','constrained','calibrated'):
     d=np.array([r[f'delta_{method}'] for r in rr])
     summary.append(dict(generator=name,n=n,m=m,method=method,replications=len(rr),mean_w1=float(np.mean([r['w1'] for r in fr])),
       real_real_w1=float(np.mean([r['real_real_w1'] for r in fr])),mean_delta=float(d.mean()),rmse_delta=float(np.sqrt(np.mean(d*d))),
       sd_delta=float(d.std(ddof=1))))
 k._write_csv_atomic(ROOT/'summary.csv',summary)
 report=dict(status='complete',wall_seconds=time.time()-started,beta0=BETA0,generator_fits=27,rows=72,all_finite=True,no_duplicates=True,
  constrained_nonconvergence_rows=sum(not r['constrained_all_converged'] for r in rows),
  population_definition='population_definition.json',population_validation='population_validation.json',
  caveat='Three-replication exploratory pilot. W1 is empirical, not exact population transport. Calibration targets a noisy training-sample estimate. Genuine controls reveal estimator approximation error independent of learned generation.')
 k._write_json_atomic(ROOT/'report.json',report)
 k._write_json_atomic(cf,dict(experiment_configuration=config,started_unix=started,status='complete',wall_seconds=report['wall_seconds']))
 print(json.dumps(report),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
