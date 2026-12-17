"""Learned-Z, conditional means and joint residual autoregressive responses.

Response objects contain fitted regressions and density parameters, never an
empirical array of conditioning rows. Gaussian/GMM residuals are independent
of Z with zero joint mean; MDNs also allow Z-dependent residual distributions.
"""
from dataclasses import dataclass
import copy
import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from .full_autoregressive import FullAutoregressive
from .conditional_networks import RegularizedMixture


def fit_means(matrix,config,seed):
    k=2 if matrix.shape[1]==5 else 3;z=matrix[:,k:];pred=np.empty((len(matrix),k))
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=seed).split(z)):
        for j in range(k):
            model=HistGradientBoostingRegressor(**config,early_stopping=False,random_state=(seed+17*fold+j)%2147483647)
            pred[b,j]=model.fit(z[a],matrix[a,j]).predict(z[b])
    means=[HistGradientBoostingRegressor(**config,early_stopping=False,random_state=(seed+171+j)%2147483647).fit(z,matrix[:,j]) for j in range(k)]
    return means,matrix[:,:k]-pred


def extract_marginal(source):
    """Keep the fitted Z law and discard unused response parameters/quantiles."""
    model=FullAutoregressive.load(source);k=2 if len(model.location)==5 else 3
    factors=[f for f in model.factors if f['role']=='z'];nets=torch.nn.ModuleList([copy.deepcopy(net) for net,f in zip(model.networks,model.factors) if f['role']=='z']).eval()
    columns=[j for j in model.numeric_columns if j>=k]
    ids=[model.numeric_columns.index(j) for j in columns]
    loc=model.location.copy();sd=model.scale.copy();loc[:k]=0.;sd[:k]=1.
    return FullAutoregressive(nets,loc,sd,factors,dict(model.config),columns,model.quantiles[:,ids].copy(),model.references.copy())


def draw_z(marginal,size,seed):
    k=2 if len(marginal.location)==5 else 3
    return marginal.generate(size,seed)[:,k:]


@dataclass
class Responses:
    means: list
    family: str
    response_scale: np.ndarray
    weights: object=None
    centers: object=None
    covariances: object=None
    networks: object=None
    input_locations: object=None
    input_scales: object=None
    residual_location: object=None
    residual_scale: object=None
    config: object=None

    @property
    def k(self):return len(self.means)

    def base_mean(self,z):return np.column_stack([m.predict(z) for m in self.means])

    def _gaussian_parameters(self,previous,j):
        n=len(previous);count=len(self.weights);means=np.empty((n,count));sd=np.empty((n,count));logw=np.tile(np.log(self.weights),(n,1))
        for c in range(count):
            cov=self.covariances[c];center=self.centers[c]
            if j:
                block=cov[:j,:j];reg=np.linalg.solve(block,cov[:j,j]);delta=previous-center[:j]
                means[:,c]=center[j]+delta@reg
                variance=cov[j,j]-cov[j,:j]@reg
                logw[:,c]+=-.5*(j*np.log(2*np.pi)+np.linalg.slogdet(block)[1]+np.einsum('ni,ij,nj->n',delta,np.linalg.inv(block),delta))
            else:means[:,c]=center[j];variance=cov[j,j]
            sd[:,c]=np.sqrt(max(float(variance),1e-12))
        logw-=logsumexp(logw,axis=1,keepdims=True)
        return logw,means,sd

    @torch.no_grad()
    def _neural_parameters(self,z,previous,j):
        x=np.column_stack((z,previous));x=(x-self.input_locations[j])/self.input_scales[j]
        net=self.networks[j].cpu().eval();logits,mu,sd=net(torch.tensor(x,dtype=torch.float32))
        logw=torch.log_softmax(logits,-1).double().numpy()
        return logw,mu.double().numpy()*self.residual_scale[j]+self.residual_location[j],sd.double().numpy()*self.residual_scale[j]

    def parameters(self,z,previous,j):
        return self._neural_parameters(z,previous,j) if self.family=='mdn' else self._gaussian_parameters(previous,j)

    def score(self,matrix):
        z=matrix[:,self.k:];mean=self.base_mean(z);residual=matrix[:,:self.k]-mean;loss=[];pred=[]
        for j in range(self.k):
            logw,mu,sd=self.parameters(z,residual[:,:j],j)
            logpdf=-.5*((residual[:,j,None]-mu)/sd)**2-np.log(sd)-.5*np.log(2*np.pi)
            loss.append(-logsumexp(logw+logpdf,axis=1))
            pred.append(mean[:,j]+(np.exp(logw)*mu).sum(1))
        pred=np.column_stack(pred)
        return dict(mse=((pred-matrix[:,:self.k])/self.response_scale)**2,nll=np.column_stack(loss),prediction=pred)

    def given_z(self,z,seed):
        mean=self.base_mean(z);r=np.empty((len(z),self.k));rng=np.random.default_rng(seed)
        for j in range(self.k):
            logw,mu,sd=self.parameters(z,r[:,:j],j)
            cumulative=np.cumsum(np.exp(logw),axis=1);component=(rng.random(len(z))[:,None]>cumulative).sum(1);component=np.minimum(component,len(self.weights)-1 if self.family!='mdn' else mu.shape[1]-1)
            ix=np.arange(len(z));r[:,j]=mu[ix,component]+sd[ix,component]*rng.standard_normal(len(z))
        return np.column_stack((mean+r,z))


def fit_global(means,residual,response_scale,components,seed):
    k=residual.shape[1];location=residual.mean(0);scale=residual.std(0);scale=np.where(scale>1e-8,scale,1.)
    normalized=(residual-location)/scale
    if components==1:
        weights=np.ones(1);centers=np.zeros((1,k));cov=np.cov(normalized,rowvar=False,bias=True)[None,:,:]+np.eye(k)[None,:,:]*1e-6
    else:
        model=GaussianMixture(components,covariance_type='full',reg_covar=1e-4,n_init=2,max_iter=300,random_state=seed).fit(normalized)
        weights,centers,cov=model.weights_.copy(),model.means_.copy(),model.covariances_.copy()
        centers-=weights@centers
    return Responses(means,'gaussian' if components==1 else 'gmm',response_scale,weights,centers*scale,cov*scale[None,:,None]*scale[None,None,:],config=dict(components=components,zero_residual_mean=True,residual_independent_of_Z=True))


def fit_neural(means,residual,train,response_scale,config,seed,checkpoints):
    k=residual.shape[1];z=train[:,k:];snapshots={u:[] for u in checkpoints};locations=[];scales=[]
    rloc=residual.mean(0);rsd=np.maximum(residual.std(0),1e-6)
    for j in range(k):
        x=np.column_stack((z,residual[:,:j]));loc=x.mean(0);sd=np.where(x.std(0)>1e-8,x.std(0),1.);locations.append(loc);scales.append(sd)
        x=torch.tensor((x-loc)/sd,dtype=torch.float32);y=torch.tensor((residual[:,j]-rloc[j])/rsd[j],dtype=torch.float32)
        with torch.random.fork_rng():
            torch.manual_seed((seed+1009*j)%2147483647)
            net=RegularizedMixture(x.shape[1],config['width'],config['components'],config['dropout'],config['minimum_scale'])
            opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);rng=torch.Generator().manual_seed((seed+1013*j+1)%2147483647)
            for u in range(1,max(checkpoints)+1):
                net.train();ix=torch.randint(len(x),(512,),generator=rng);logits,mu,sigma=net(x[ix])
                logpdf=-.5*((y[ix,None]-mu)/sigma)**2-torch.log(sigma)-.5*np.log(2*np.pi)
                loss=-torch.logsumexp(torch.log_softmax(logits,-1)+logpdf,-1).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite residual likelihood')
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.param_groups[0]['lr']=config['lr']*.5*(1+np.cos(np.pi*(u-1)/max(1,config['horizon']-1)));opt.step()
                if u in snapshots:snapshots[u].append(copy.deepcopy(net).eval())
    return {u:Responses(means,'mdn',response_scale,networks=torch.nn.ModuleList(nets).eval(),input_locations=locations,input_scales=scales,residual_location=rloc,residual_scale=rsd,config=dict(config)) for u,nets in snapshots.items()}


def from_legacy(generator,g,response_scale):
    if not g:
        ar=generator.residual_model;means=generator.means.models
        locations=[ar.location[:3+j].copy() for j in range(2)];scales=[ar.scale[:3+j].copy() for j in range(2)]
        rloc=ar.location[3:].copy();rsd=ar.scale[3:].copy();nets=ar.networks
    else:
        means=generator.means;locations=[f.location.copy() for f in generator.factors];scales=[f.scale.copy() for f in generator.factors]
        rloc=np.array([f.target_location for f in generator.factors]);rsd=np.array([f.target_scale for f in generator.factors]);nets=torch.nn.ModuleList([f.net for f in generator.factors])
    return Responses(means,'mdn',response_scale,networks=copy.deepcopy(nets).cpu().eval(),input_locations=locations,input_scales=scales,residual_location=rloc,residual_scale=rsd,config=dict(legacy_response_reused=True))


@dataclass
class ConditionalStructureRelease:
    marginal_path: str
    response_path: str

    def generate(self,size,seed):
        import joblib
        marginal=FullAutoregressive.load(self.marginal_path);response=joblib.load(self.response_path)
        return response.given_z(draw_z(marginal,size,seed),seed)
