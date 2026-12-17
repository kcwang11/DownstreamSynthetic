"""Fitting functions from observed_revision/tune.py for the selected NHANES joint DDPMs."""
import json
import math
import numpy as np
import torch
from Simulations.nhanes_design import context as nc
from Simulations.nhanes_design.models import Denoiser, DDPM
from .networks import RegularizedDenoiser

def seed(*args):return nc.seed(2100,*args)

def new_model(dimension,config,random_seed):
    with torch.random.fork_rng():
        torch.manual_seed(random_seed)
        net=(Denoiser(dimension,config['width']) if config['dropout']==0 else
             RegularizedDenoiser(dimension,config['width'],config['dropout']))
    return net

def fit_checkpoints(train,config,random_seed,checkpoints,callback=None):
    location=train.mean(0);scale=np.where(train.std(0)>1e-8,train.std(0),1.)
    data=torch.tensor((train-location)/scale,dtype=torch.float32)
    net=new_model(train.shape[1],config,random_seed)
    opt=(torch.optim.Adam if config['optimizer']=='Adam' else torch.optim.AdamW)(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    betas=torch.linspace(1e-4,.02,200);bars=torch.cumprod(1-betas,0)
    rng=torch.Generator().manual_seed(random_seed)
    groups=json.loads((nc.ROOT/'cohort_manifest.json').read_text())['categorical_z_groups']
    # Dropout has its own deterministic global stream, isolated from callers.
    with torch.random.fork_rng():
        torch.manual_seed(seed(random_seed,90))
        for update in range(1,max(checkpoints)+1):
            net.train();batch=data[torch.randint(len(data),(512,),generator=rng)]
            t=torch.randint(200,(512,),generator=rng);noise=torch.randn(batch.shape,generator=rng)
            noisy=bars[t,None].sqrt()*batch+(1-bars[t,None]).sqrt()*noise
            opt.zero_grad(set_to_none=True);loss=(net(noisy,t)-noise).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.param_groups[0]['lr']=config['lr']*.5*(1+math.cos(math.pi*(update-1)/max(config['horizon']-1,1)))
            opt.step()
            if update in checkpoints:
                generator=DDPM(net.eval(),location,scale,betas,bars,groups)
                if callback is not None:callback(update,generator)
    return DDPM(net.eval(),location,scale,betas,bars,groups)
