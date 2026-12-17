"""Small exploratory Remedy 1 screen on saved n=8000 samples only.

No population functions or coefficients enter fitting. All conditional releases
resample Z from training and generate X|Z, Y|X,Z (or the conditional pair).
Existing joint fits are evaluated without retraining. Never merges into main runs.
"""
from __future__ import annotations
import csv, hashlib, json, time
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from .data import TabularSample, load_california_housing_split
from .generators import _TimeEmbedding, DdpmSettings, DIFFUSION_STEPS, VARIANCE_START, VARIANCE_END
from .generator_comparison_pilot import MixtureNet, transformer_for
from .heldout_ddpm_pilot import save_model

ROOT=k.RESULTS_DIRECTORY/'conditional_rough_benchmark'
BASE=2026102807
N=8000
M=20000
REPS=(0,1)
METHODS=('joint_ddpm','conditional_ddpm','conditional_ar','conditional_ar_rank')
def seed(*parts): return k._seed(BASE,*parts)
def subset(sample,indices):
    return TabularSample(sample.x[indices],sample.y[indices],sample.z[indices])
def fingerprint(sample): return hashlib.sha256(sample.matrix_xy_z().tobytes()).hexdigest()

class ConditionalDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=_TimeEmbedding(32,1000.)
        layers=[]; width=37
        for _ in range(3):
            layers.extend([nn.Linear(width,128),nn.SiLU()]);width=128
        layers.append(nn.Linear(width,2));self.network=nn.Sequential(*layers)
    def forward(self,xy,z,t):
        return self.network(torch.cat((xy,z,self.embedding(t)),dim=1))

@dataclass
class ConditionalDdpm:
    model:object
    location:np.ndarray
    scale:np.ndarray
    training_z:np.ndarray
    betas:object
    bars:object
    losses:list
    @torch.no_grad()
    def given_z(self,z,draw_seed):
        rng=torch.Generator(device='cuda').manual_seed(draw_seed)
        zdata=torch.as_tensor((z-self.location[2:])/self.scale[2:],dtype=torch.float32,device='cuda')
        current=torch.randn((len(z),2),device='cuda',generator=rng)
        for step in range(DIFFUSION_STEPS-1,-1,-1):
            t=torch.full((len(z),),step,dtype=torch.long,device='cuda')
            epsilon=self.model(current,zdata,t)
            bar=self.bars[step];beta=self.betas[step]
            x0=(current-torch.sqrt(1-bar)*epsilon)/torch.sqrt(bar)
            prev=self.bars[step-1] if step else torch.ones((),device='cuda')
            mean=torch.sqrt(prev)*beta/(1-bar)*x0+torch.sqrt(1-beta)*(1-prev)/(1-bar)*current
            current=mean+torch.sqrt(beta*(1-prev)/(1-bar))*torch.randn(current.shape,device='cuda',generator=rng) if step else mean
        xy=current.cpu().numpy()*self.scale[:2]+self.location[:2]
        result=TabularSample(xy[:,0],xy[:,1],np.asarray(z).copy())
        assert np.isfinite(result.matrix_xy_z()).all()
        return result
    def generate(self,size,draw_seed):
        indices=np.random.default_rng(draw_seed).integers(len(self.training_z),size=size)
        return self.given_z(self.training_z[indices],draw_seed)

def fit_conditional_ddpm(sample,fit_seed,updates):
    matrix=sample.matrix_xy_z();location=matrix.mean(0);scale=matrix.std(0)
    data=torch.as_tensor((matrix-location)/scale,dtype=torch.float32,device='cuda')
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(fit_seed);model=ConditionalDenoiser().cuda()
        for layer in model.modules():
            if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    betas=torch.linspace(VARIANCE_START,VARIANCE_END,DIFFUSION_STEPS,device='cuda')
    bars=torch.cumprod(1-betas,dim=0)
    rng=torch.Generator(device='cuda').manual_seed(fit_seed);losses=[]
    for step in range(updates):
        batch=data[torch.randint(len(data),(512,),device='cuda',generator=rng)]
        t=torch.randint(DIFFUSION_STEPS,(512,),device='cuda',generator=rng)
        noise=torch.randn((512,2),device='cuda',generator=rng);bar=bars[t,None]
        noisy=bar.sqrt()*batch[:,:2]+(1-bar).sqrt()*noise
        for group in opt.param_groups:group['lr']=.002*.5*(1+np.cos(np.pi*step/(updates-1)))
        opt.zero_grad(set_to_none=True)
        loss=((model(noisy,batch[:,2:],t)-noise)**2).mean()
        loss.backward();opt.step();losses.append(loss.detach())
    losses=torch.stack(losses).cpu().numpy()
    assert np.isfinite(losses).all()
    return ConditionalDdpm(model.eval(),location,scale,sample.z.copy(),betas,bars,losses.tolist())

@dataclass
class ConditionalAr:
    networks:object
    location:np.ndarray
    scale:np.ndarray
    transformer:object
    training_z:np.ndarray
    losses:list
    @torch.no_grad()
    def given_z(self,z,draw_seed):
        # Transform Z with training-only marginal transforms. Dummy X,Y values
        # do not affect coordinatewise Z transformations.
        matrix=np.column_stack((np.zeros((len(z),2)),z))
        if self.transformer is not None:matrix=self.transformer.transform(matrix)
        vals=torch.zeros((len(z),5),device='cuda')
        vals[:,:3]=torch.as_tensor((matrix[:,2:]-self.location[:3])/self.scale[:3],dtype=torch.float32,device='cuda')
        rng=torch.Generator(device='cuda').manual_seed(draw_seed)
        for d,net in zip((3,4),self.networks):
            logits,means,scales=net(vals[:,:d])
            comp=torch.multinomial(torch.softmax(logits,-1),1,generator=rng)
            vals[:,d]=means.gather(1,comp).squeeze(1)+scales.gather(1,comp).squeeze(1)*torch.randn(len(z),device='cuda',generator=rng)
        reordered=vals.cpu().numpy()*self.scale+self.location
        result=np.empty_like(reordered);result[:,(2,3,4,0,1)]=reordered
        if self.transformer is not None:result=self.transformer.inverse_transform(result)
        # Keep conditioning values exactly, including after marginal transforms.
        result[:,2:]=z
        assert np.isfinite(result).all()
        return TabularSample.from_matrix_xy_z(result)
    def generate(self,size,draw_seed):
        indices=np.random.default_rng(draw_seed).integers(len(self.training_z),size=size)
        return self.given_z(self.training_z[indices],draw_seed)

def fit_conditional_ar(sample,fit_seed,rank,updates=8000):
    matrix=sample.matrix_xy_z();transform=transformer_for(matrix) if rank else None
    data=transform.transform(matrix) if rank else matrix
    data=data[:,(2,3,4,0,1)];loc=data.mean(0);scale=data.std(0)
    data=torch.as_tensor((data-loc)/scale,dtype=torch.float32,device='cuda')
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(fit_seed)
        nets=nn.ModuleList([MixtureNet(d,128,20 if rank else 10) for d in (3,4)]).cuda()
    opt=torch.optim.AdamW(nets.parameters(),lr=.001,weight_decay=1e-4)
    rng=torch.Generator(device='cuda').manual_seed(fit_seed);losses=[]
    for step in range(updates):
        batch=data[torch.randint(len(data),(512,),device='cuda',generator=rng)];loss=0
        for d,net in zip((3,4),nets):
            logits,means,scales=net(batch[:,:d]);target=batch[:,d,None]
            density=-.5*((target-means)/scales)**2-torch.log(scales)-.5*np.log(2*np.pi)
            loss-=torch.logsumexp(torch.log_softmax(logits,-1)+density,-1).mean()
        for group in opt.param_groups:group['lr']=.001*.5*(1+np.cos(np.pi*step/(updates-1)))
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(nets.parameters(),5.);opt.step();losses.append(loss.detach())
    losses=torch.stack(losses).cpu().numpy();assert np.isfinite(losses).all()
    return ConditionalAr(nets.eval(),loc,scale,transform,sample.z.copy(),losses.tolist())

def load_case(experiment,rep,full,indices,original):
    if experiment=='observed':
        row=original[(N,rep)]
        train=subset(full,indices[f'train_n{N}_rep{rep}'])
        # Reproduce saved owner estimate using exactly its original analysis seed.
        beta=k.ordinary_coefficient(train,int(row['real_analysis_seed']),k.PRIMARY_NUISANCE_SETTINGS)
        assert abs(beta-float(row['beta_hat_real']))<1e-12
        pool=indices[f'heldout_rep{rep}']
        order=np.random.default_rng(k._seed(2026103101,rep,0,3)).permutation(pool)
        ref=subset(full,order[:2000]);other=subset(full,order[2000:4000])
        path=k.RESULTS_DIRECTORY/'within_sample_ddpm_models'/f'n{N}_rep{rep}.pt'
        model=torch.load(path,weights_only=False,map_location='cuda')['generator']
        assert np.allclose(model.location,train.matrix_xy_z().mean(0),atol=1e-12,rtol=0)
        return train,beta,ref,other,model,5000
    context=torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/contexts'/f'n{N}_rep{rep}.pt',weights_only=False)
    model=torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/models'/f'n{N}_rep{rep}.pt',weights_only=False)['generator']
    pop=s.population()
    return context.real,context.beta_hat_real,pop.generate(2000,s.seed(rep,0,10)),pop.generate(2000,s.seed(rep,0,11)),model,20000

def main():
    assert torch.cuda.is_available()
    torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
    ROOT.mkdir(exist_ok=True);(ROOT/'models').mkdir(exist_ok=True);(ROOT/'cells').mkdir(exist_ok=True)
    config=dict(n=N,m=M,replications=list(REPS),methods=METHODS,device=torch.cuda.get_device_name(0),base_seed=BASE,
      evaluation='Exploratory paired screen; one 2000-record W1 draw, one 20000-record ordinary release per fit',
      z='Resample unmodified training Z with replacement; identical Z indices for conditional candidates',
      ddpm='3x128 SiLU, 200 steps, Adam lr .002 cosine batch512; XY diffused, Z clean; 5000 observed/20000 semisynthetic updates',
      ar='Two existing MixtureNet 2x128 SiLU networks; X|Z then Y|X,Z; 8000 AdamW updates lr .001 cosine batch512, weight_decay .0001, clip5; 10 standard/20 rank components',
      rank='Existing training-only QuantileTransformer; outputs inverse transformed; original Z retained',
      selection='Rough benchmark only; do not use known beta0, heldout records or population functions for fitting',amp=False,compile=False)
    file=ROOT/'config.json'
    if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(config))
    else:k._write_json_atomic(file,config)
    started=time.time();rows=[]
    full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz')
    original={(int(r['n']),int(r['replication'])):r for r in csv.DictReader((k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv').open()) if int(r['m'])==int(r['n'])}
    print(json.dumps(dict(event='start',**config)),flush=True)
    for exp_i,experiment in enumerate(('observed','semisynthetic')):
        for rep in REPS:
            train,beta,ref,other,joint,updates=load_case(experiment,rep,full,indices,original)
            baseline=k.exact_equal_weight_empirical_w1(ref,other)
            for method_i,method in enumerate(METHODS):
                target=ROOT/'cells'/f'{experiment}_{method}_rep{rep}.json'
                if target.exists():rows.append(json.loads(target.read_text()));continue
                t=time.perf_counter();fit_seed=seed(exp_i,rep,method_i,1)
                model_file=ROOT/'models'/f'{experiment}_{method}_rep{rep}.pt'
                if method=='joint_ddpm':model=joint;fit_seconds=0.
                elif model_file.exists():
                    saved=torch.load(model_file,weights_only=False);model=saved['generator'];fit_seconds=saved['fit_seconds']
                    assert saved['training_sha256']==fingerprint(train)
                else:
                    model=fit_conditional_ddpm(train,fit_seed,updates) if method=='conditional_ddpm' else fit_conditional_ar(train,fit_seed,method.endswith('_rank'))
                    torch.cuda.synchronize();fit_seconds=time.perf_counter()-t
                    save_model(model_file,dict(generator=model,fit_seconds=fit_seconds,fit_seed=fit_seed,training_sha256=fingerprint(train)))
                t=time.perf_counter();syn=model.generate(2000,seed(exp_i,rep,2))
                w1=k.exact_equal_weight_empirical_w1(ref,syn)
                w1_seconds=time.perf_counter()-t
                t=time.perf_counter();release=model.generate(M,seed(exp_i,rep,3));torch.cuda.synchronize()
                generation_seconds=time.perf_counter()-t
                if method!='joint_ddpm':
                    chosen=np.random.default_rng(seed(exp_i,rep,3)).integers(N,size=M)
                    assert np.array_equal(release.z,train.z[chosen])
                    assert np.array_equal(model.given_z(ref.z[:10],seed(exp_i,rep,4)).z,ref.z[:10])
                t=time.perf_counter();estimate=k.ordinary_coefficient(release,seed(exp_i,rep,5),k.PRIMARY_NUISANCE_SETTINGS)
                row=dict(experiment=experiment,method=method,n=N,m=M,replication=rep,fit_seed=fit_seed,
                    beta_hat_real=beta,beta_hat_synthetic=estimate,delta_train=estimate-beta,
                    beta0=.25 if experiment=='semisynthetic' else None,delta_truth=estimate-.25 if experiment=='semisynthetic' else None,
                    w1=w1,real_real_w1=baseline,fit_seconds=fit_seconds,generation_seconds=generation_seconds,
                    w1_seconds=w1_seconds,analysis_seconds=time.perf_counter()-t,training_sha256=fingerprint(train),finite=True,
                    parameters=sum(p.numel() for p in (model.model if method=='conditional_ddpm' else model.networks).parameters()) if method!='joint_ddpm' else sum(p.numel() for p in model.model.parameters()))
                assert np.isfinite([estimate,w1,beta]).all()
                k._write_json_atomic(target,row);rows.append(row)
                k._write_csv_atomic(ROOT/'raw.csv',rows)
                print(json.dumps(dict(event='cell_complete',**row)),flush=True)
                if method!='joint_ddpm':del model
            del joint
    summary=[]
    for experiment in ('observed','semisynthetic'):
        for method in METHODS:
            rr=[r for r in rows if r['experiment']==experiment and r['method']==method]
            target='delta_truth' if experiment=='semisynthetic' else 'delta_train'
            delta=np.array([r[target] for r in rr])
            summary.append(dict(experiment=experiment,method=method,replications=len(rr),mean_w1=float(np.mean([r['w1'] for r in rr])),real_real_w1=float(np.mean([r['real_real_w1'] for r in rr])),mean_beta=float(np.mean([r['beta_hat_synthetic'] for r in rr])),mean_beta_real=float(np.mean([r['beta_hat_real'] for r in rr])),mean_delta=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta**2))),mean_fit_seconds=float(np.mean([r['fit_seconds'] for r in rr])),mean_generation_seconds=float(np.mean([r['generation_seconds'] for r in rr]))))
    assert len(rows)==16 and len({(r['experiment'],r['method'],r['replication']) for r in rows})==16
    k._write_csv_atomic(ROOT/'summary.csv',summary)
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',wall_seconds=time.time()-started,new_fits=12,rows=len(rows),failures=0,caveat='Only two replications and one fidelity draw; selection is exploratory. Observed experiment target is the training estimate, not known population truth.',summary=summary))
    print(json.dumps(dict(event='complete',wall_seconds=time.time()-started,rows=len(rows))),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
