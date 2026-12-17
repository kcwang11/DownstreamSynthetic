import numpy as np
import torch
from Simulations.nn_component_tuning.model import Network,project,fit,predict


def fit_fold(z,y,config,random_seed):
    # Stopping labels are taken only from the outer fold's training portion.
    order=np.random.default_rng(random_seed).permutation(len(z));cut=max(1,int(.8*len(z)))
    a,b=order[:cut],order[cut:]
    _,stopping=fit(z[a],y[a],z[b],y[b],config,random_seed)
    updates=stopping['selected_updates']
    location=float(y.mean()) if config['standardize_target'] else 0.
    scale=max(float(y.std()),1e-6) if config['standardize_target'] else 1.
    with torch.random.fork_rng():
        torch.manual_seed(random_seed);net=Network(z.shape[1],config)
    project(net,config,scale)
    x=torch.tensor(z,dtype=torch.float32);target=torch.tensor(y,dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rng=torch.Generator().manual_seed(random_seed)
    for _ in range(updates):
        ix=torch.randint(len(x),(min(512,len(x)),),generator=rng)
        opt.zero_grad(set_to_none=True)
        loss=(((net(x[ix])*scale+location).clamp(-40,40)-target[ix])/scale).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite full-fold refit loss')
        loss.backward();opt.step();project(net,config,scale)
    layers=[layer for layer in net.layers if isinstance(layer,torch.nn.Linear)]
    norms=[float(torch.linalg.vector_norm(layer.weight.detach().double(),ord=2 if i==0 else 1,dim=1).max()) for i,layer in enumerate(layers)]
    certificate=scale*float(np.prod(norms))
    if config['lipschitz_cap'] is not None:assert certificate<=config['lipschitz_cap']*(1+1e-5)
    return net.eval(),dict(target_location=location,target_scale=scale,selected_updates=updates,
                           stopping_fit_n=len(a),stopping_validation_n=len(b),refit_n=len(z),
                           lipschitz_upper_bound=certificate,optimization_gap_certified=False)
