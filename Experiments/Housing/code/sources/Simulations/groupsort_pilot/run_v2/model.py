"""Same constrained class and squared loss; explicit AdamW decay is tuned."""
import copy
import time
import numpy as np
import torch
from Simulations.groupsort_pilot.model import B, Network, certificate, predict


def fit(z, y, config, random_seed, updates, device='cpu', stop=None, select_training=False, check_every=250):
    started = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y)) <= B
    net = Network(z.shape[1], config, random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y)) / config['L'])
    net.project()
    x = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    target = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    loss_scale = max(float(np.std(y)), .1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    rng = torch.Generator(device=device).manual_seed(int(random_seed) + 73)
    history, best_state, best_score, selected_update = [], None, float('inf'), 0

    def mse_on(z_eval, y_eval):
        return float(np.mean((predict(net, z_eval) - y_eval) ** 2))

    for update in range(updates + 1):
        if update % check_every == 0 or update == updates:
            if stop is not None or select_training or update in (0, updates):
                train_mse = mse_on(z, y)
                stop_mse = mse_on(*stop) if stop is not None else None
                score = stop_mse if stop is not None else train_mse
                history.append(dict(update=update, training_mse=train_mse, stopping_mse=stop_mse))
                if score < best_score:
                    best_score, selected_update = score, update
                    best_state = copy.deepcopy(net.state_dict())
        if update == updates:
            break
        ix = torch.randint(len(x), (min(config.get('batch_size', 512), len(x)),), device=device, generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = ((net(x[ix]) - target[ix]) / loss_scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite GroupSort loss')
        loss.backward()
        optimizer.step()
        net.project()
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if device == 'cuda':
        torch.cuda.synchronize()
    diagnostics = certificate(net)
    diagnostics.update(training_mse=mse_on(z, y), history=history, selected_update=selected_update,
                       executed_updates=updates, seconds=time.perf_counter() - started,
                       training_n=len(y), loss_scale=loss_scale, loss='squared error',
                       optimizer='AdamW', weight_decay=config['weight_decay'], dropout=False,
                       selection='inner stopping MSE' if stop is not None else 'training MSE',
                       response_B_violations=0)
    return net, diagnostics
