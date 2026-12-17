"""Fully learned autoregressive mixed-data generator for observed Remedy 1.

No empirical row sampler and no boosted-mean residual preprocessing. Numeric
factors are Gaussian mixtures; categorical groups use legal softmax outcomes.
Optional training-only rank transforms retain the earlier AR comparison family.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .autoregressive_z import FactorNetwork


def make_schema(dimension,groups):
    k=2 if dimension==5 else 3
    assert dimension in [5,21]
    categories=[dict(kind='categorical',columns=[j+k for j in group],role='z') for group in groups]
    continuous_z=list(range(k,k+(3 if k==2 else 4)))
    return categories+[dict(kind='continuous',columns=[j],role='z') for j in continuous_z]+[dict(kind='continuous',columns=[j],role='response') for j in range(k)]


@dataclass
class FullAutoregressive:
    networks: object
    location: np.ndarray
    scale: np.ndarray
    factors: list
    config: dict
    numeric_columns: list
    quantiles: np.ndarray
    references: np.ndarray

    @property
    def device(self):return next(self.networks.parameters()).device

    def transform(self,matrix):
        x=np.array(matrix,dtype=float,copy=True)
        if self.config['rank']:
            x[:,self.numeric_columns]=self.transformer().transform(x[:,self.numeric_columns])
        return x

    def transformer(self):
        from sklearn.preprocessing import QuantileTransformer
        fitted=QuantileTransformer(n_quantiles=len(self.references),output_distribution='normal',subsample=None,random_state=0)
        fitted.quantiles_=self.quantiles
        fitted.references_=self.references
        fitted.n_quantiles_=len(self.references)
        fitted.n_features_in_=len(self.numeric_columns)
        return fitted

    def inverse(self,matrix):
        x=np.array(matrix,dtype=float,copy=True)
        if self.config['rank']:
            x[:,self.numeric_columns]=self.transformer().inverse_transform(x[:,self.numeric_columns])
        k=2 if x.shape[1]==5 else 3
        x[:,k:k+(3 if k==2 else 4)]=np.clip(x[:,k:k+(3 if k==2 else 4)],0.,1.)
        return x

    @torch.no_grad()
    def generate(self,size,seed):
        self.networks.eval();device=self.device
        rng=torch.Generator(device=device).manual_seed(int(seed))
        loc=torch.tensor(self.location,dtype=torch.float32,device=device)
        sd=torch.tensor(self.scale,dtype=torch.float32,device=device)
        x=torch.zeros((size,len(loc)),device=device);prior=[]
        for net,factor in zip(self.networks,self.factors):
            out=net((x[:,prior]-loc[prior])/sd[prior]);cols=factor['columns']
            if factor['kind']=='categorical':
                label=torch.multinomial(torch.softmax(out,-1),1,generator=rng).squeeze(1)
                for i,j in enumerate(cols):x[:,j]=(label==i+1).float()
            else:
                logits,means,raw=out.chunk(3,-1);widths=torch.nn.functional.softplus(raw)+self.config['minimum_scale']
                component=torch.multinomial(torch.softmax(logits,-1),1,generator=rng)
                y=means.gather(1,component).squeeze(1)+widths.gather(1,component).squeeze(1)*torch.randn(size,device=device,generator=rng)
                j=cols[0];x[:,j]=y*sd[j]+loc[j]
                if factor['role']=='z' and not self.config['rank']:x[:,j].clamp_(0.,1.)
            prior+=cols
        result=self.inverse(x.double().cpu().numpy())
        assert np.isfinite(result).all()
        return result

    @torch.no_grad()
    def score(self,matrix):
        """Teacher-forced MSE/NLL in fitted standardized numeric coordinates.

        Native NLL is in rank coordinates when rank=True, so candidate likelihoods
        and MSE levels are compared only within a transform family.
        """
        self.networks.eval();device=self.device
        x=torch.tensor(self.transform(matrix),dtype=torch.float32,device=device)
        loc=torch.tensor(self.location,dtype=torch.float32,device=device);sd=torch.tensor(self.scale,dtype=torch.float32,device=device)
        prior=[];mse=[];zmse=[];nll=[];roles=[]
        for net,factor in zip(self.networks,self.factors):
            out=net((x[:,prior]-loc[prior])/sd[prior]);cols=factor['columns']
            if factor['kind']=='categorical':
                block=x[:,cols];label=torch.where(block.sum(1)==0,torch.zeros(len(x),device=device,dtype=torch.long),block.argmax(1)+1)
                loss=torch.nn.functional.cross_entropy(out,label,reduction='none')
            else:
                j=cols[0];target=(x[:,j]-loc[j])/sd[j]
                logits,means,raw=out.chunk(3,-1);widths=torch.nn.functional.softplus(raw)+self.config['minimum_scale']
                density=-.5*((target[:,None]-means)/widths)**2-torch.log(widths)-.5*np.log(2*np.pi)
                loss=-torch.logsumexp(torch.log_softmax(logits,-1)+density,-1)
                error=((torch.softmax(logits,-1)*means).sum(1)-target).square().double().cpu().numpy()
                (mse if factor['role']=='response' else zmse).append(error)
            nll.append(loss.double().cpu().numpy());roles.append(factor['role'])
            prior+=cols
        return dict(mse=np.column_stack(mse),z_mse=np.column_stack(zmse),native_nll=np.column_stack(nll),nll_roles=roles)

    def save(self,path):
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p,location=self.location,scale=self.scale,quantiles=self.quantiles,references=self.references,
            metadata=np.array(json.dumps(dict(config=self.config,factors=self.factors,numeric_columns=self.numeric_columns))),
            **{key:value.detach().cpu().numpy() for key,value in self.networks.state_dict().items()})

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path) as saved:
            meta=json.loads(str(saved['metadata']));c=meta['config'];prior=[];nets=[]
            for f in meta['factors']:
                nets.append(FactorNetwork(len(prior),len(f['columns'])+1 if f['kind']=='categorical' else 3*c['components'],c['width'],c['dropout']))
                prior+=f['columns']
            nets=nn.ModuleList(nets);nets.load_state_dict({key:torch.from_numpy(saved[key].copy()) for key in nets.state_dict()})
            return cls(nets.to(device).eval(),saved['location'].copy(),saved['scale'].copy(),meta['factors'],c,meta['numeric_columns'],saved['quantiles'].copy(),saved['references'].copy())


def fit(matrix,groups,config,seed,updates,callback=None,device='cpu'):
    numeric=list(range(5)) if matrix.shape[1]==5 else list(range(7))
    if config['rank']:
        # This fitted transformer is used for training only; numeric arrays are
        # sufficient for portable sampling and scoring in either torch runtime.
        from sklearn.preprocessing import QuantileTransformer
        transform=QuantileTransformer(n_quantiles=min(1000,len(matrix)),output_distribution='normal',subsample=None,random_state=0).fit(matrix[:,numeric])
        quantiles,references=transform.quantiles_.copy(),transform.references_.copy()
    else:quantiles,references=np.empty((0,len(numeric))),np.empty(0)
    factors=make_schema(matrix.shape[1],groups)
    placeholder=FullAutoregressive(None,np.zeros(matrix.shape[1]),np.ones(matrix.shape[1]),factors,config,numeric,quantiles,references)
    transformed=placeholder.transform(matrix);loc,sd=transformed.mean(0),transformed.std(0);sd=np.where(sd>1e-8,sd,1.)
    with torch.random.fork_rng(devices=[0] if str(device).startswith('cuda') else []):
        torch.manual_seed(int(seed));prior=[];nets=[]
        for f in factors:
            nets.append(FactorNetwork(len(prior),len(f['columns'])+1 if f['kind']=='categorical' else 3*config['components'],config['width'],config['dropout']))
            prior+=f['columns']
        networks=nn.ModuleList(nets).to(device)
        model=FullAutoregressive(networks,loc,sd,factors,config,numeric,quantiles,references)
        opt=torch.optim.AdamW(networks.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        rng=torch.Generator(device=device).manual_seed(int(seed))
        x=torch.tensor(transformed,dtype=torch.float32,device=device)
        location=torch.tensor(loc,dtype=torch.float32,device=device);scale=torch.tensor(sd,dtype=torch.float32,device=device)
        for update in range(1,max(updates)+1):
            networks.train();batch=x[torch.randint(len(x),(512,),generator=rng,device=device)];prior=[];loss=0.
            for net,f in zip(networks,factors):
                out=net((batch[:,prior]-location[prior])/scale[prior]);cols=f['columns']
                if f['kind']=='categorical':
                    block=batch[:,cols];label=torch.where(block.sum(1)==0,torch.zeros(len(batch),device=device,dtype=torch.long),block.argmax(1)+1)
                    loss=loss+torch.nn.functional.cross_entropy(out,label)
                else:
                    y=(batch[:,cols[0]]-location[cols[0]])/scale[cols[0]]
                    logits,means,raw=out.chunk(3,-1);widths=torch.nn.functional.softplus(raw)+config['minimum_scale']
                    density=-.5*((y[:,None]-means)/widths)**2-torch.log(widths)-.5*np.log(2*np.pi)
                    loss=loss-torch.logsumexp(torch.log_softmax(logits,-1)+density,-1).mean()
                prior+=cols
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(networks.parameters(),5.)
            opt.param_groups[0]['lr']=config['lr']*.5*(1+np.cos(np.pi*(update-1)/max(config['horizon']-1,1)));opt.step()
            if update%100==0:assert torch.isfinite(loss)
            if update in updates:
                networks.eval()
                if callback:callback(update,model)
        return model
