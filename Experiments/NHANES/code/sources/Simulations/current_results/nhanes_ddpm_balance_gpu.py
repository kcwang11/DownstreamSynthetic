"""Intermediate checkpoint fits and fixed-small/fixed-large conditional sampling."""
import argparse
import numpy as np
import torch
from . import nhanes_ddpm_balance as b
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import fit_diffusion,betas
from .conditional_diffusion_gpu import initialize,save_loss,conditional_energy


@torch.no_grad()
def generate(model,condition,seed,mode):
    if mode=='small':return model.generate(condition,seed)
    device=model.device;rng=torch.Generator(device=device).manual_seed(int(seed));model.net.eval()
    beta=torch.tensor(betas(model.config['steps']),dtype=torch.float32,device=device);alpha=1-beta;bars=torch.cumprod(alpha,0)
    loc=torch.tensor(model.location,dtype=torch.float32,device=device);sd=torch.tensor(model.scale,dtype=torch.float32,device=device);out=[]
    for start in range(0,len(condition),8192):
        z=torch.tensor((condition[start:start+8192]-model.condition_location)/model.condition_scale,dtype=torch.float32,device=device)
        x=torch.randn((len(z),len(loc)),generator=rng,device=device)
        for j in range(len(beta)-1,-1,-1):
            t=torch.full((len(x),),j,dtype=torch.long,device=device);eps=model.net(x,t,z);x0=(x-torch.sqrt(1-bars[j])*eps)/torch.sqrt(bars[j]);prev=bars[j-1] if j else torch.ones((),device=device)
            x=torch.sqrt(prev)*beta[j]/(1-bars[j])*x0+torch.sqrt(alpha[j])*(1-prev)/(1-bars[j])*x
            if j:x+=torch.sqrt(beta[j])*torch.randn(x.shape,generator=rng,device=device)
        out.append((x*sd+loc).double().cpu().numpy())
    return np.vstack(out)


def run(case):
    k=b.a.p.key(*case);done=b.ROOT/'gpu'/f'{k}.json'
    if done.exists():return
    with np.load(b.a.RUN/'inputs'/f'{k}.npz') as data:a={name:data[name] for name in data.files}
    config=c.read(b.a.p.RUN/'selections_frozen.json')['conditional'][f'g{case[0]}_n{case[1]}_boosted_residual']['config'];spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k]
    ids=np.random.default_rng(c.seed(2026112498,*case)).choice(len(a['held']),512,replace=False);ez=np.tile(a['held'][ids,3:],(4,1));offset=np.tile(a['mean_held'][ids],(4,1))
    ref=a['train_target'];refcov=np.cov(ref,rowvar=False,bias=True);refscale=np.sqrt(np.diag(refcov));target=np.array(spec['target_beta'])
    for family in b.families(case[1]):
        white=family=='white';loc=a['residual_location'] if white else np.zeros(3);factor=a['residual_factor'] if white else np.eye(3)
        train=a['whitened_target'] if white else a['train_target'];held=np.linalg.solve(factor,(a['held_target']-loc).T).T
        def callback(u,model):
            base=b.folder(case,family,u,'small');base.mkdir(parents=True,exist_ok=True);model.save(base/'model.npz')
            native=save_loss(base/'native_losses.npz',model,train,held,a['train'][:,3:],a['held'][:,3:],c.seed(15,*case))
            for mode in b.modes(case[1]):
                folder=b.folder(case,family,u,mode);folder.mkdir(parents=True,exist_ok=True)
                r=generate(model,a['diagnostic_z'],spec['diagnostic_xy_seed'],mode)@factor.T+loc;q=np.column_stack((r+a['diagnostic_mean'],a['diagnostic_z']))
                cov=np.cov(r,rowvar=False,bias=True);error=float(np.linalg.norm((cov-refcov)/np.outer(refscale,refscale)))
                beta=np.linalg.lstsq(r[:,:2],r[:,2],rcond=None)[0]
                er=generate(model,ez,c.seed(2026112499,*case),mode)@factor.T+loc+offset;energy,_=conditional_energy(er,a['held'][ids,:3],a['response_scale'])
                np.savez_compressed(folder/'screening.npz',matrix=q)
                c.atomic(folder/'fit.json',dict(case=case,family=family,updates=u,variance=mode,config=config,native=native,energy=energy,covariance_error=error,
                    raw_coefficient_MSE=float(np.mean((beta-target)**2)),raw_beta=beta.tolist(),model_path=str(base/'model.npz')))
        cp=b.checkpoints(case[1])
        if 0 in cp:callback(0,fit_diffusion(train,a['train'][:,3:],config,c.seed(14,*case),[0],lambda u,m:None))
        fit_diffusion(train,a['train'][:,3:],config,c.seed(14,*case),[x for x in cp if x>0],callback)
    c.atomic(done,dict(complete=True,case=case))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('case',nargs=3,type=int);args=parser.parse_args();initialize();run(tuple(args.case))
