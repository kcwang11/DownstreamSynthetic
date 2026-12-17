"""Portable marginal/conditional DDPMs and neural conditional means.

Only the target vector is diffused. Conditioning Z is never noised in the
conditional model. Numeric NPZ weights bridge the CPU and CUDA environments.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def betas(steps=200):
    t=np.arange(steps+1,dtype=float)/steps
    a=np.cos((t+.008)/1.008*np.pi/2)**2
    return np.minimum(1-a[1:]/a[:-1],.999)


class NoiseNetwork(nn.Module):
    def __init__(self,dimension,conditioning,width,dropout,steps=200):
        super().__init__();self.steps=steps
        self.register_buffer('frequencies',torch.exp(torch.linspace(0,np.log(1000),16)))
        self.register_buffer('bars',torch.tensor(np.cumprod(1-betas(steps)),dtype=torch.float32))
        layers=[];inputs=dimension+conditioning+32
        for _ in range(3):layers.extend([nn.Linear(inputs,width),nn.SiLU(),nn.Dropout(dropout)]);inputs=width
        layers.append(nn.Linear(inputs,dimension));self.layers=nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self,x,t,z):
        angle=2*torch.pi*t[:,None].float()/max(1,self.steps-1)*self.frequencies[None,:]
        correction=self.layers(torch.cat((x,z,torch.sin(angle),torch.cos(angle)),dim=1))
        return torch.sqrt(1-self.bars[t,None])*x+correction


@dataclass
class Diffusion:
    net: object
    location: np.ndarray
    scale: np.ndarray
    condition_location: np.ndarray
    condition_scale: np.ndarray
    config: dict
    groups: list

    @property
    def device(self):return next(self.net.parameters()).device

    def decode(self,x):
        if not self.config.get('marginal',False):return x
        x=np.clip(x,0.,1.)
        for group in self.groups:
            vertices=np.vstack((np.zeros(len(group)),np.eye(len(group))));distance=((x[:,None,group]-vertices[None,:,:])**2).sum(2);x[:,group]=vertices[distance.argmin(1)]
        return x

    @torch.no_grad()
    def generate(self,condition,seed,size=None,batch_size=8192):
        if condition is None:
            assert size is not None;condition=np.empty((size,0))
        size=len(condition);device=self.device;rng=torch.Generator(device=device).manual_seed(int(seed));self.net.eval()
        b=torch.tensor(betas(self.config['steps']),dtype=torch.float32,device=device);a=1-b;bars=torch.cumprod(a,0);out=[]
        loc=torch.tensor(self.location,dtype=torch.float32,device=device);sd=torch.tensor(self.scale,dtype=torch.float32,device=device)
        lower=(0-loc)/sd;upper=(1-loc)/sd
        for start in range(0,size,batch_size):
            z=torch.tensor((condition[start:start+batch_size]-self.condition_location)/self.condition_scale,dtype=torch.float32,device=device)
            x=torch.randn((len(z),len(loc)),generator=rng,device=device)
            for step in range(len(b)-1,-1,-1):
                t=torch.full((len(x),),step,dtype=torch.long,device=device);eps=self.net(x,t,z);x0=(x-torch.sqrt(1-bars[step])*eps)/torch.sqrt(bars[step])
                if self.config.get('marginal',False):x0=torch.maximum(torch.minimum(x0,upper),lower)
                previous=bars[step-1] if step else torch.ones((),device=device)
                x=torch.sqrt(previous)*b[step]/(1-bars[step])*x0+torch.sqrt(a[step])*(1-previous)/(1-bars[step])*x
                if step:x+=torch.sqrt(b[step]*(1-previous)/(1-bars[step]))*torch.randn(x.shape,generator=rng,device=device)
            out.append((x*sd+loc).double().cpu().numpy())
        result=self.decode(np.vstack(out));assert np.isfinite(result).all();return result

    @torch.no_grad()
    def losses(self,values,condition,seed,draws=2,steps=None,batch_size=4096):
        if condition is None:condition=np.empty((len(values),0))
        device=self.device;self.net.eval();x=torch.tensor((values-self.location)/self.scale,dtype=torch.float32,device=device);z=torch.tensor((condition-self.condition_location)/self.condition_scale,dtype=torch.float32,device=device)
        bars=torch.tensor(np.cumprod(1-betas(self.config['steps'])),dtype=torch.float32,device=device);indices=np.arange(len(bars)) if steps is None else np.asarray(steps);rng=torch.Generator(device=device).manual_seed(int(seed));out=np.empty((draws,len(indices),len(x)),dtype=np.float32)
        for d in range(draws):
            flat=out[d].reshape(-1)
            for start in range(0,len(flat),batch_size):
                at=torch.arange(start,min(start+batch_size,len(flat)),device=device);t=torch.tensor(indices,device=device)[at//len(x)];row=at%len(x);noise=torch.randn((len(at),x.shape[1]),generator=rng,device=device);alpha=bars[t,None]
                noisy=torch.sqrt(alpha)*x[row]+torch.sqrt(1-alpha)*noise;flat[start:start+len(at)]=((self.net(noisy,t,z[row])-noise)**2).mean(1).cpu().numpy()
        assert np.isfinite(out).all();return out

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,location=self.location,scale=self.scale,condition_location=self.condition_location,condition_scale=self.condition_scale,
            metadata=np.array(json.dumps(dict(config=self.config,groups=self.groups))),**{k:v.detach().cpu().numpy() for k,v in self.net.state_dict().items()})

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path) as d:
            meta=json.loads(str(d['metadata']));c=meta['config'];net=NoiseNetwork(len(d['location']),len(d['condition_location']),c['width'],c['dropout'],c['steps']);net.load_state_dict({k:torch.from_numpy(d[k].copy()) for k in net.state_dict()})
            return cls(net.to(device).eval(),d['location'].copy(),d['scale'].copy(),d['condition_location'].copy(),d['condition_scale'].copy(),c,meta['groups'])


def fit_diffusion(values,condition,config,seed,checkpoints,callback,groups=None,device='cuda'):
    if condition is None:condition=np.empty((len(values),0))
    location=values.mean(0);scale=np.where(values.std(0)>1e-8,values.std(0),1.);zloc=condition.mean(0);zscale=np.where(condition.std(0)>1e-8,condition.std(0),1.)
    x=torch.tensor((values-location)/scale,dtype=torch.float32,device=device);z=torch.tensor((condition-zloc)/zscale,dtype=torch.float32,device=device);bars=torch.tensor(np.cumprod(1-betas(config['steps'])),dtype=torch.float32,device=device)
    with torch.random.fork_rng(devices=[0] if str(device).startswith('cuda') else []):
        torch.manual_seed(int(seed));net=NoiseNetwork(values.shape[1],condition.shape[1],config['width'],config['dropout'],config['steps']).to(device);model=Diffusion(net,location,scale,zloc,zscale,dict(config),groups or [])
        opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);rng=torch.Generator(device=device).manual_seed(int(seed)+1)
        for u in range(1,max(checkpoints)+1):
            net.train();ix=torch.randint(len(x),(512,),generator=rng,device=device);t=torch.randint(config['steps'],(len(ix),),generator=rng,device=device);noise=torch.randn((len(ix),x.shape[1]),generator=rng,device=device);alpha=bars[t,None]
            loss=((net(torch.sqrt(alpha)*x[ix]+torch.sqrt(1-alpha)*noise,t,z[ix])-noise)**2).mean();assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.param_groups[0]['lr']=config['lr']*.5*(1+np.cos(np.pi*(u-1)/max(1,config['horizon']-1)));opt.step()
            if u in checkpoints:net.eval();callback(u,model)
        return model


class MeanNetwork(nn.Module):
    def __init__(self,inputs,outputs,width,dropout):
        super().__init__();self.linear=nn.Linear(inputs,outputs);self.net=nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,outputs))
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)
    def forward(self,z):return self.linear(z)+self.net(z)


@dataclass
class NeuralMeans:
    net: object
    z_location: np.ndarray
    z_scale: np.ndarray
    location: np.ndarray
    scale: np.ndarray
    config: dict

    @torch.no_grad()
    def predict(self,z,batch_size=8192):
        self.net.eval();device=next(self.net.parameters()).device;out=[]
        for start in range(0,len(z),batch_size):
            x=torch.tensor(mean_features(z[start:start+batch_size],self.z_location,self.z_scale,self.config),dtype=torch.float32,device=device);out.append(self.net(x).double().cpu().numpy()*self.scale+self.location)
        return np.vstack(out)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,z_location=self.z_location,z_scale=self.z_scale,location=self.location,scale=self.scale,metadata=np.array(json.dumps(self.config)),**{k:v.detach().cpu().numpy() for k,v in self.net.state_dict().items()})

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path) as d:
            c=json.loads(str(d['metadata']));inputs=len(d['z_location'])+2*c.get('continuous',0)*c.get('frequencies',0);net=MeanNetwork(inputs,len(d['location']),c['width'],c['dropout']);net.load_state_dict({k:torch.from_numpy(d[k].copy()) for k in net.state_dict()})
            return cls(net.to(device).eval(),d['z_location'].copy(),d['z_scale'].copy(),d['location'].copy(),d['scale'].copy(),c)


def mean_features(z,location,scale,config):
    result=(z-location)/scale;k=config.get('frequencies',0)
    if k:
        angle=2*np.pi*z[:,:config['continuous'],None]*(2.**np.arange(k))[None,None,:]
        result=np.column_stack((result,np.sin(angle).reshape(len(z),-1),np.cos(angle).reshape(len(z),-1)))
    return result


def fit_mean_nn(z,targets,config,seed,checkpoints,callback,device='cuda'):
    zloc,zscale=z.mean(0),np.where(z.std(0)>1e-8,z.std(0),1.);loc,scale=targets.mean(0),np.where(targets.std(0)>1e-8,targets.std(0),1.);x=torch.tensor(mean_features(z,zloc,zscale,config),dtype=torch.float32,device=device);y=torch.tensor((targets-loc)/scale,dtype=torch.float32,device=device)
    with torch.random.fork_rng(devices=[0] if str(device).startswith('cuda') else []):
        torch.manual_seed(int(seed));net=MeanNetwork(x.shape[1],y.shape[1],config['width'],config['dropout']).to(device);model=NeuralMeans(net,zloc,zscale,loc,scale,dict(config));opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);rng=torch.Generator(device=device).manual_seed(seed+1)
        for u in range(1,max(checkpoints)+1):
            net.train();ix=torch.randint(len(x),(256,),generator=rng,device=device);loss=(net(x[ix])-y[ix]).square().mean();assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.param_groups[0]['lr']=config['lr']*.5*(1+np.cos(np.pi*(u-1)/max(1,config['horizon']-1)));opt.step()
            if u in checkpoints:net.eval();callback(u,model)
        return model
