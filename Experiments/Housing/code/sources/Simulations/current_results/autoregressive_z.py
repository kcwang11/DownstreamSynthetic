"""Learn a marginal Z law, then draw every coordinate from fitted factors.

Housing retains the earlier sequential continuous-mixture factorization.
NHANES uses categorical softmax factors for its legal indicator groups, followed
by continuous-mixture factors. No training Z records are stored in this model.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


class FactorNetwork(nn.Module):
    def __init__(self,inputs,outputs,width,dropout):
        super().__init__()
        self.inputs = inputs
        self.net = nn.Sequential(nn.Linear(max(1,inputs),width),nn.SiLU(),nn.Dropout(dropout),
                                 nn.Linear(width,width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,outputs))

    def forward(self,x):
        if self.inputs==0:x=torch.ones((len(x),1),device=x.device)
        return self.net(x)


def schema(dimension,groups):
    if dimension==3:return [dict(kind='continuous',columns=[j]) for j in range(3)]
    assert dimension==18 and sorted(j for group in groups for j in group)==list(range(4,18))
    return [dict(kind='categorical',columns=g) for g in groups]+[dict(kind='continuous',columns=[j]) for j in range(4)]


@dataclass
class AutoregressiveZ:
    networks: object
    location: np.ndarray
    scale: np.ndarray
    factors: list
    config: dict

    @property
    def device(self):return next(self.networks.parameters()).device

    @torch.no_grad()
    def generate(self,size,seed):
        self.networks.eval()
        device=self.device
        rng=torch.Generator(device=device).manual_seed(int(seed))
        location=torch.tensor(self.location,dtype=torch.float32,device=device)
        scale=torch.tensor(self.scale,dtype=torch.float32,device=device)
        result=torch.zeros((size,len(self.location)),device=device)
        prior=[]
        for net,factor in zip(self.networks,self.factors):
            inputs=(result[:,prior]-location[prior])/scale[prior]
            output=net(inputs)
            columns=factor['columns']
            if factor['kind']=='categorical':
                label=torch.multinomial(torch.softmax(output,-1),1,generator=rng).squeeze(1)
                for j,column in enumerate(columns):result[:,column]=(label==j+1).float()
            else:
                logits,means,raw=output.chunk(3,-1)
                widths=torch.nn.functional.softplus(raw)+self.config['minimum_scale']
                component=torch.multinomial(torch.softmax(logits,-1),1,generator=rng)
                y=means.gather(1,component).squeeze(1)+widths.gather(1,component).squeeze(1)*torch.randn(size,device=device,generator=rng)
                column=columns[0]
                result[:,column]=(y*scale[column]+location[column]).clamp(0.,1.)
            prior+=columns
        q=result.double().cpu().numpy()
        assert np.isfinite(q).all()
        return q

    @torch.no_grad()
    def score(self,data):
        """Mixed-law NLL and numeric-factor MSE on observed preceding coordinates."""
        self.networks.eval()
        device=self.device
        x=torch.tensor(data,dtype=torch.float32,device=device)
        loc=torch.tensor(self.location,dtype=torch.float32,device=device)
        scale=torch.tensor(self.scale,dtype=torch.float32,device=device)
        prior=[]; losses=[]; mse=[]
        for net,factor in zip(self.networks,self.factors):
            output=net((x[:,prior]-loc[prior])/scale[prior])
            columns=factor['columns']
            if factor['kind']=='categorical':
                block=x[:,columns]
                label=torch.where(block.sum(1)==0,torch.zeros(len(x),device=device,dtype=torch.long),block.argmax(1)+1)
                loss=torch.nn.functional.cross_entropy(output,label,reduction='none')
            else:
                target=(x[:,columns[0]]-loc[columns[0]])/scale[columns[0]]
                logits,means,raw=output.chunk(3,-1)
                widths=torch.nn.functional.softplus(raw)+self.config['minimum_scale']
                density=-.5*((target[:,None]-means)/widths)**2-torch.log(widths)-.5*np.log(2*np.pi)
                loss=-torch.logsumexp(torch.log_softmax(logits,-1)+density,-1)+torch.log(scale[columns[0]])
                prediction=(torch.softmax(logits,-1)*means).sum(1)
                mse.append((prediction-target).square().double().cpu().numpy())
            losses.append(loss.double().cpu().numpy())
            prior+=columns
        return dict(nll=np.column_stack(losses),numeric_mse=np.column_stack(mse))

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,location=self.location,scale=self.scale,
            metadata=np.array(json.dumps(dict(config=self.config,factors=self.factors))),
            **{key:value.detach().cpu().numpy() for key,value in self.networks.state_dict().items()})

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path) as saved:
            meta=json.loads(str(saved['metadata']));config=meta['config'];prior=[];nets=[]
            for factor in meta['factors']:
                outputs=len(factor['columns'])+1 if factor['kind']=='categorical' else 3*config['components']
                nets.append(FactorNetwork(len(prior),outputs,config['width'],config['dropout']))
                prior+=factor['columns']
            networks=nn.ModuleList(nets)
            networks.load_state_dict({key:torch.from_numpy(saved[key].copy()) for key in networks.state_dict()})
            return cls(networks.to(device).eval(),saved['location'].copy(),saved['scale'].copy(),meta['factors'],config)


def fit(train,groups,config,seed,updates,callback=None,device='cuda'):
    location,scale=train.mean(0),train.std(0)
    scale=np.where(scale>1e-8,scale,1.)
    factors=schema(train.shape[1],groups)
    nets=[];prior=[]
    with torch.random.fork_rng(devices=[0] if str(device).startswith('cuda') else []):
        torch.manual_seed(int(seed))
        for factor in factors:
            outputs=len(factor['columns'])+1 if factor['kind']=='categorical' else 3*config['components']
            nets.append(FactorNetwork(len(prior),outputs,config['width'],config['dropout']))
            prior+=factor['columns']
        networks=nn.ModuleList(nets).to(device)
        model=AutoregressiveZ(networks,location,scale,factors,config)
        optimizer=torch.optim.AdamW(networks.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        rng=torch.Generator(device=device).manual_seed(int(seed))
        x=torch.tensor(train,dtype=torch.float32,device=device)
        loc=torch.tensor(location,dtype=torch.float32,device=device)
        sd=torch.tensor(scale,dtype=torch.float32,device=device)
        for update in range(1,max(updates)+1):
            networks.train()
            rows=torch.randint(len(x),(512,),generator=rng,device=device)
            batch=x[rows];prior=[];loss=0.
            for net,factor in zip(networks,factors):
                output=net((batch[:,prior]-loc[prior])/sd[prior]);columns=factor['columns']
                if factor['kind']=='categorical':
                    block=batch[:,columns]
                    label=torch.where(block.sum(1)==0,torch.zeros(len(batch),device=device,dtype=torch.long),block.argmax(1)+1)
                    loss=loss+torch.nn.functional.cross_entropy(output,label)
                else:
                    y=(batch[:,columns[0]]-loc[columns[0]])/sd[columns[0]]
                    logits,means,raw=output.chunk(3,-1)
                    widths=torch.nn.functional.softplus(raw)+config['minimum_scale']
                    density=-.5*((y[:,None]-means)/widths)**2-torch.log(widths)-.5*np.log(2*np.pi)
                    loss=loss-torch.logsumexp(torch.log_softmax(logits,-1)+density,-1).mean()
                prior+=columns
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(networks.parameters(),5.,foreach=True)
            optimizer.param_groups[0]['lr']=config['lr']*.5*(1+np.cos(np.pi*(update-1)/max(config['horizon']-1,1)))
            optimizer.step()
            if update%100==0:assert torch.isfinite(loss)
            if update in updates:
                networks.eval()
                if callback:callback(update,model)
        return model
