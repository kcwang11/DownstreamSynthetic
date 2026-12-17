import copy
import numpy as np
import torch
from torch import nn


class Network(nn.Module):
    def __init__(self,inputs,config):
        super().__init__();layers=[]
        for _ in range(config['depth']):
            layers.extend([nn.Linear(inputs,config['width']),nn.ReLU()]);inputs=config['width']
        layers.append(nn.Linear(inputs,1));self.layers=nn.Sequential(*layers)

    def forward(self,x):return self.layers(x).squeeze(-1)


@torch.no_grad()
def project(net,config,target_scale):
    for p in net.parameters():p.clamp_(-config['parameter_bound'],config['parameter_bound'])
    if config['lipschitz_cap'] is None:return
    per_layer=(config['lipschitz_cap']/target_scale)**(1/(config['depth']+1))
    for i,layer in enumerate(x for x in net.layers if isinstance(x,nn.Linear)):
        norm=torch.linalg.vector_norm(layer.weight,ord=2 if i==0 else 1,dim=1,keepdim=True)
        layer.weight.mul_(torch.clamp(per_layer/norm.clamp_min(1e-12),max=1))


def fit(z,y,stop_z,stop_y,config,random_seed,budget=None):
    location=float(y.mean()) if config['standardize_target'] else 0.
    scale=max(float(y.std()),1e-6) if config['standardize_target'] else 1.
    with torch.random.fork_rng():
        torch.manual_seed(random_seed);net=Network(z.shape[1],config)
    project(net,config,scale)
    x=torch.tensor(z,dtype=torch.float32);target=torch.tensor((y-location)/scale,dtype=torch.float32)
    sx=torch.tensor(stop_z,dtype=torch.float32);sy=torch.tensor(stop_y,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rng=torch.Generator().manual_seed(random_seed);history=[];best=None;best_score=float('inf');last_improvement=0
    maximum=min(config['max_updates'],budget or config['max_updates']);interval=200
    for update in range(1,maximum+1):
        ix=torch.randint(len(x),(min(512,len(x)),),generator=rng)
        opt.zero_grad(set_to_none=True)
        prediction=(net(x[ix])*scale+location).clamp(-40,40)
        loss=((prediction-(target[ix]*scale+location))/scale).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite tuning loss')
        loss.backward();opt.step();project(net,config,scale)
        if update%interval==0 or update==maximum:
            with torch.no_grad():
                score=float(((net(sx)*scale+location).clamp(-40,40)-sy).square().mean())
            history.append(dict(update=update,stopping_mse=score))
            if score<best_score:
                if score<best_score-max(1e-10,1e-4*float(np.var(stop_y))):last_improvement=update
                best_score=score;best=copy.deepcopy(net.state_dict());best_update=update
            if config['patience_checks'] is not None and update>=1000 and update-last_improvement>=config['patience_checks']*interval:break
    net.load_state_dict(best);net.eval()
    layers=[x for x in net.layers if isinstance(x,nn.Linear)]
    norms=[float(torch.linalg.vector_norm(layer.weight.detach().double(),ord=2 if i==0 else 1,dim=1).max()) for i,layer in enumerate(layers)]
    bound=scale*float(np.prod(norms))
    assert max(float(p.detach().abs().max()) for p in net.parameters())<=config['parameter_bound']+1e-5
    if config['lipschitz_cap'] is not None:assert bound<=config['lipschitz_cap']*(1+1e-5)
    diagnostics=dict(selected_updates=best_update,executed_updates=update,best_stopping_mse=best_score,
                     target_location=location,target_scale=scale,lipschitz_upper_bound=bound,history=history,
                     global_optimization_gap_certified=False)
    return net,diagnostics


@torch.no_grad()
def predict(net,z,diagnostics):
    x=torch.tensor(z,dtype=torch.float32)
    return (net(x)*diagnostics['target_scale']+diagnostics['target_location']).clamp(-40,40).numpy()
