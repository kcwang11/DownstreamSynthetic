"""Frozen GroupSort fits, batch1024, with a preflight-tested training-loss stop."""
import copy
import time
import numpy as np
import torch
from Simulations.groupsort_pilot.model import B,Network,certificate,predict

STOP_RULE = dict(min_updates=2000,patience_updates=1500,improvement_variance_fraction=1e-4,check_every=250)


def fit(z,y,config,random_seed,updates,device='cpu',automatic=False,validate=False):
    before = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y))<=B
    net = Network(z.shape[1],config,random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y))/config['L'])
    net.project()
    x = torch.as_tensor(np.asarray(z),dtype=torch.float32,device=device)
    target = torch.as_tensor(np.asarray(y),dtype=torch.float32,device=device)
    scale = max(float(np.std(y)),.1)
    optimizer = torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    rng = torch.Generator(device=device).manual_seed(int(random_seed)+73)
    best_mse,best_update,best_state = float('inf'),0,None
    significant_mse,last_improvement = float('inf'),0
    threshold = max(1e-8,STOP_RULE['improvement_variance_fraction']*float(np.var(y)))
    auto_state,auto_update,auto_executed = None,None,None
    history = []
    for update in range(updates+1):
        if update%STOP_RULE['check_every']==0 or update==updates:
            mse = float(np.mean((predict(net,z)-y)**2))
            history.append(dict(update=update,training_mse=mse))
            if mse<best_mse:
                best_mse,best_update,best_state = mse,update,copy.deepcopy(net.state_dict())
            if mse<significant_mse-threshold:
                significant_mse,last_improvement = mse,update
            stopped = update>=STOP_RULE['min_updates'] and update-last_improvement>=STOP_RULE['patience_updates']
            if stopped and auto_state is None:
                auto_state,auto_update,auto_executed = copy.deepcopy(best_state),best_update,update
            if stopped and automatic:
                break
        if update==updates:
            break
        ix = torch.randint(len(x),(config['batch_size'],),device=device,generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = ((net(x[ix])-target[ix])/scale).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite GroupSort loss')
        loss.backward()
        optimizer.step()
        net.project()
    net.load_state_dict(best_state)
    net.eval()
    diagnostics = certificate(net)
    diagnostics.update(training_mse=best_mse,selected_update=best_update,executed_updates=update,
                       max_updates=updates,automatic_stopping=automatic,history=history,
                       seconds=time.perf_counter()-before,optimizer='AdamW',batch_size=config['batch_size'],
                       gradient_clip_norm=None,linear_then_nn=False)
    if validate:
        diagnostics['_auto_state'] = auto_state if auto_state is not None else best_state
        diagnostics['auto_selected_update'] = auto_update if auto_update is not None else best_update
        diagnostics['auto_executed_updates'] = auto_executed if auto_executed is not None else update
    return net,diagnostics
