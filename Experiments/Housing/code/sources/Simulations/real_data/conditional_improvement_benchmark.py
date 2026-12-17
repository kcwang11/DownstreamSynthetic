"""Exploratory improvements selected on conditional-pair accuracy, not beta.

Training uses only the exact saved n=8000 samples. All prior models/results
are retained. Evaluation reuses the fixed-Z draws of conditional_accuracy.
"""
from dataclasses import dataclass
from pathlib import Path
import csv,json,time,hashlib
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from . import conditional_accuracy_benchmark as c
from . import conditional_rough_benchmark as b
from .data import TabularSample,load_california_housing_split
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'conditional_improvement_benchmark'
BASE=2026102809
CANDIDATES=('ddpm_longer','ar_longer','residual_ddpm','residual_ar')
def seed(*parts):return k._seed(BASE,*parts)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@dataclass
class SmoothMeans:
    centers:np.ndarray
    model:object
    location:np.ndarray
    scale:np.ndarray
    alpha:float
    validation_scores:list
    def design(self,z):
        dist=cdist(z,self.centers,metric='sqeuclidean')
        polynomial=np.column_stack([z]+[z[:,i]*z[:,j] for i in range(3) for j in range(i,3)])
        return np.column_stack([polynomial]+[np.exp(-dist/(2*width**2)) for width in (.05,.15,.45)])
    def predict(self,z):return self.model.predict(self.design(z))*self.scale+self.location

def fit_means(train,fit_seed):
    # Generic smooth approximation, centers learned from this training sample.
    # The frozen population features/functions/coefficients are never consulted.
    rng=np.random.default_rng(fit_seed);order=rng.permutation(len(train.x))
    fit=order[:6400];valid=order[6400:]
    centers=KMeans(n_clusters=128,n_init=3,random_state=fit_seed).fit(train.z[fit]).cluster_centers_
    targets=np.column_stack((train.x,train.y));loc=targets[fit].mean(0);scale=targets[fit].std(0)
    result=SmoothMeans(centers,None,loc,scale,0.,[])
    design=result.design(train.z);target=(targets-loc)/scale
    for alpha in (.1,1.,10.):
        model=Ridge(alpha=alpha).fit(design[fit],target[fit])
        score=float(np.mean((model.predict(design[valid])-target[valid])**2))
        result.validation_scores.append(dict(alpha=alpha,standardized_mse=score))
    result.alpha=min(result.validation_scores,key=lambda r:r['standardized_mse'])['alpha']
    # Out-of-fold residuals avoid training the density model on overly small
    # in-sample regression residuals. Final conditional means use all n records.
    predictions=np.empty_like(targets)
    for a,v in KFold(5,shuffle=True,random_state=fit_seed).split(design):
        fold=Ridge(alpha=result.alpha).fit(design[a],target[a])
        predictions[v]=fold.predict(design[v])*scale+loc
    result.model=Ridge(alpha=result.alpha).fit(design,target)
    residual=targets-predictions
    return result,TabularSample(residual[:,0],residual[:,1],train.z.copy())

@dataclass
class ResidualPairGenerator:
    means:SmoothMeans
    residual_model:object
    training_z:np.ndarray
    def given_z(self,z,draw_seed):
        sample=self.residual_model.given_z(z,draw_seed)
        unique,inverse=np.unique(z,axis=0,return_inverse=True)
        means=self.means.predict(unique)[inverse]
        return TabularSample(sample.x+means[:,0],sample.y+means[:,1],np.asarray(z).copy())
    def generate(self,size,draw_seed):
        chosen=np.random.default_rng(draw_seed).integers(len(self.training_z),size=size)
        return self.given_z(self.training_z[chosen],draw_seed)

def make_references(experiment,rep,train,full,indices,pop):
    exp_i=0 if experiment=='observed' else 1
    anchor_indices=np.random.default_rng(c.seed(exp_i,rep,1)).integers(8000,size=c.ANCHORS)
    z=train.z[anchor_indices];count=c.SIZES[experiment]
    neighbors=(64,128,256) if experiment=='observed' else (0,)
    if experiment=='observed':
        pool=indices[f'heldout_rep{rep}']
        assert not set(pool)&set(indices[f'train_n8000_rep{rep}'])
        order=np.argsort(cdist(z,full.z[pool]),axis=1)[:,:256]
        pairs=np.column_stack((full.x[pool],full.y[pool]))
    refs={};base={}
    for neighborhood in neighbors:
        for draw in range(c.DRAWS):
            rng=np.random.default_rng(c.seed(exp_i,rep,neighborhood,draw,2))
            if experiment=='semisynthetic':
                real=c.truth(pop,z,rng,count);other=c.truth(pop,z,rng,count)
            else:
                a=rng.integers(neighborhood,size=(c.ANCHORS,count));bb=rng.integers(neighborhood,size=(c.ANCHORS,count))
                real=pairs[np.take_along_axis(order,a,axis=1)];other=pairs[np.take_along_axis(order,bb,axis=1)]
            refs[neighborhood,draw]=real
            base[neighborhood,draw]=np.array([c.w1(a,bb) for a,bb in zip(real,other)])
    return z,refs,base

def evaluate(model,experiment,rep,train,beta_real,fit_seconds,z,refs,baselines,pop):
    exp_i=0 if experiment=='observed' else 1
    count=c.SIZES[experiment];draws=[];scores={};t=time.perf_counter()
    for draw in range(c.DRAWS):
        zz=np.repeat(z,count,axis=0)
        sample=model.given_z(zz,c.seed(exp_i,rep,draw,3))
        assert np.array_equal(sample.z,zz)
        xy=np.column_stack((sample.x,sample.y)).reshape(c.ANCHORS,count,2)
        assert np.isfinite(xy).all();draws.append(xy)
        for (neighborhood,d),ref in refs.items():
            if d!=draw:continue
            scores[neighborhood,draw]=np.array([c.w1(a,bb) for a,bb in zip(ref,xy)])
    combined=np.concatenate(draws,axis=1)
    centered=combined-combined.mean(axis=1,keepdims=True)
    variance=float(np.mean(centered[:,:,0]**2));covariance=float(np.mean(centered[:,:,0]*centered[:,:,1]))
    conditional_beta=covariance/variance
    evaluation_seconds=time.perf_counter()-t
    t=time.perf_counter();release=model.generate(b.M,b.seed(exp_i,rep,3))
    torch.cuda.synchronize();generation_seconds=time.perf_counter()-t
    chosen=np.random.default_rng(b.seed(exp_i,rep,3)).integers(8000,size=b.M)
    assert np.array_equal(release.z,train.z[chosen])
    t=time.perf_counter();beta=k.ordinary_coefficient(release,b.seed(exp_i,rep,5),k.PRIMARY_NUISANCE_SETTINGS)
    results=[]
    for neighborhood in sorted({a for a,d in refs}):
        values=np.stack([scores[neighborhood,d] for d in range(c.DRAWS)])
        row=dict(experiment=experiment,replication=rep,n=8000,m=b.M,neighbors=neighborhood,
            conditional_w1=float(values.mean()),reference_pair_w1=float(np.mean([baselines[neighborhood,d] for d in range(c.DRAWS)])),
            fit_seconds=fit_seconds,conditional_evaluation_seconds=evaluation_seconds,generation_seconds=generation_seconds,
            beta_hat_real=beta_real,beta_hat_synthetic=beta,delta_train=beta-beta_real,
            delta_truth=beta-.25 if experiment=='semisynthetic' else None,
            conditional_population_beta_mc=conditional_beta,conditional_residual_variance_mc=variance,
            downstream_minus_conditional_population_mc=beta-conditional_beta,
            conditional_population_delta_truth_mc=conditional_beta-.25 if experiment=='semisynthetic' else None,
            analysis_seconds=time.perf_counter()-t)
        results.append(row)
    return results

def main():
    assert torch.cuda.is_available();torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
    ROOT.mkdir(exist_ok=True);(ROOT/'models').mkdir(exist_ok=True);(ROOT/'cells').mkdir(exist_ok=True)
    configuration=dict(base_seed=BASE,n=8000,replications=[0,1],candidates=CANDIDATES,
        prior_models='Retained unchanged; original standard conditional DDPM and AR evaluated identically',
        ddpm_longer='20000 observed/40000 semisynthetic updates; same conditional 3x128 SiLU architecture and optimizer',
        ar_longer='16000 updates; same 2x128,10-component autoregressive conditionals; no rank transform',
        residual_pair='Training-only smooth means for X|Z,Y|Z, 5-fold residuals, then same conditional DDPM (20000 updates) or AR (8000 updates); generate residual pair jointly and add means',
        means='128 KMeans centers; Gaussian RBF widths .05,.15,.45, linear/quadratic terms; Ridge alpha .1/1/10 chosen on training-only 20% validation; refit means on all training rows',
        selection='Conditional pair W1, never beta error; observed proxy sensitivity 64/128/256; exact semisynthetic reference conditionals; same evaluation draws as corrected benchmark',
        scope='Exploratory two-replication screen, not full experiment; no known population functions or beta0 used in fitting',
        theory='A1-A3 plus A5a or A5b; no additional Holder assumption for conditional transfer. A3 nuisance rates still required. Gaussian-tailed models do not literally satisfy A1 bounded support.')
    if (ROOT/'config.json').exists():assert json.loads((ROOT/'config.json').read_text())==json.loads(json.dumps(configuration))
    else:k._write_json_atomic(ROOT/'config.json',configuration)
    started=time.time();rows=[]
    full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz')
    original={(int(r['n']),int(r['replication'])):r for r in csv.DictReader((k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv').open()) if int(r['m'])==int(r['n'])}
    pop=s.population()
    print(json.dumps(dict(event='start',**configuration)),flush=True)
    for exp_i,experiment in enumerate(('observed','semisynthetic')):
        for rep in (0,1):
            train,beta_real,_,_,joint,_=b.load_case(experiment,rep,full,indices,original);del joint
            z,refs,baselines=make_references(experiment,rep,train,full,indices,pop)
            means=None;residuals=None
            # Existing-model evaluation provides a paired diagnostic for
            # population coefficient distortion versus downstream fitting error.
            for method_i,method in enumerate(('conditional_ddpm','conditional_ar')+CANDIDATES):
                cell=ROOT/'cells'/f'{experiment}_{method}_rep{rep}.json'
                if cell.exists():rows.extend(json.loads(cell.read_text())['rows']);continue
                model_file=ROOT/'models'/f'{experiment}_{method}_rep{rep}.pt'
                fit_seed=b.seed(exp_i,rep,1 if 'ddpm' in method else 2,1)
                if method.startswith('conditional_'):
                    source=b.ROOT/'models'/f'{experiment}_{method}_rep{rep}.pt';hash_before=sha(source)
                    state=torch.load(source,weights_only=False);model=state['generator'];fit_seconds=state['fit_seconds']
                elif model_file.exists():
                    state=torch.load(model_file,weights_only=False);model=state['generator'];fit_seconds=state['fit_seconds']
                    assert state['training_sha256']==b.fingerprint(train)
                else:
                    t=time.perf_counter()
                    if method.startswith('residual_'):
                        mean_time=0.
                        if means is None:
                            tm=time.perf_counter();means,residuals=fit_means(train,seed(exp_i,rep,9));mean_time=time.perf_counter()-tm
                        residual_model=(b.fit_conditional_ddpm(residuals,fit_seed,20000) if method=='residual_ddpm' else b.fit_conditional_ar(residuals,fit_seed,False))
                        model=ResidualPairGenerator(means,residual_model,train.z.copy())
                    elif method=='ddpm_longer':model=b.fit_conditional_ddpm(train,fit_seed,20000 if experiment=='observed' else 40000)
                    else:model=b.fit_conditional_ar(train,fit_seed,False,updates=16000)
                    torch.cuda.synchronize();fit_seconds=time.perf_counter()-t
                    save_model(model_file,dict(generator=model,fit_seconds=fit_seconds,fit_seed=fit_seed,training_sha256=b.fingerprint(train)))
                assert np.array_equal(model.training_z,train.z)
                results=evaluate(model,experiment,rep,train,beta_real,fit_seconds,z,refs,baselines,pop)
                for r in results:r['method']=method
                if method.startswith('conditional_'):assert sha(source)==hash_before
                k._write_json_atomic(cell,dict(rows=results));rows.extend(results)
                k._write_csv_atomic(ROOT/'raw.csv',rows)
                primary=[r for r in results if r['neighbors']==(128 if experiment=='observed' else 0)][0]
                print(json.dumps(dict(event='cell_complete',completed=len(list((ROOT/'cells').glob('*.json'))),**primary)),flush=True)
                del model
    summary=[]
    for experiment in ('observed','semisynthetic'):
        for neighborhood in ((64,128,256) if experiment=='observed' else (0,)):
            for method in ('conditional_ddpm','conditional_ar')+CANDIDATES:
                rr=[r for r in rows if r['experiment']==experiment and r['neighbors']==neighborhood and r['method']==method]
                assert len(rr)==2
                delta=np.array([r['delta_truth'] if experiment=='semisynthetic' else r['delta_train'] for r in rr])
                summary.append(dict(experiment=experiment,neighbors=neighborhood,method=method,mean_conditional_w1=float(np.mean([r['conditional_w1'] for r in rr])),
                    reference_pair_w1=float(np.mean([r['reference_pair_w1'] for r in rr])),mean_beta=float(np.mean([r['beta_hat_synthetic'] for r in rr])),
                    mean_delta=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta**2))),mean_fit_seconds=float(np.mean([r['fit_seconds'] for r in rr])),
                    conditional_population_beta_mc=float(np.mean([r['conditional_population_beta_mc'] for r in rr])),
                    conditional_residual_variance_mc=float(np.mean([r['conditional_residual_variance_mc'] for r in rr])),
                    downstream_minus_conditional_population_mc=float(np.mean([r['downstream_minus_conditional_population_mc'] for r in rr]))))
    assert len(rows)==48 and len({(r['experiment'],r['method'],r['replication'],r['neighbors']) for r in rows})==48
    k._write_csv_atomic(ROOT/'summary.csv',summary)
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',new_fits=16,model_evaluations=24,rows=len(rows),failures=0,wall_seconds=time.time()-started,
        all_finite=all(np.isfinite(r['conditional_w1']) and np.isfinite(r['beta_hat_synthetic']) for r in rows),summary=summary,
        caveat='Exploratory two-replication tuning. Observed conditionals approximated by heldout neighborhoods; conditional population coefficient is a finite Monte Carlo diagnostic, not exact or a bound. No theorem assumptions certified.'))
    print(json.dumps(dict(event='complete',wall_seconds=time.time()-started)),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
