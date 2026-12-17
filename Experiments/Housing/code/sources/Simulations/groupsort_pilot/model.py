"""Pairwise GroupSort, genuine row-norm constraints, and unpenalized squared loss."""
import copy
import time
import numpy as np
import torch
from torch import nn

B = 40.0
MARGIN = 1.0 - 2e-6


class GroupSort(nn.Module):
    def forward(self, x):
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        first, second = pairs[..., 0], pairs[..., 1]
        return torch.stack((torch.minimum(first, second), torch.maximum(first, second)), -1).flatten(-2)


class Network(nn.Module):
    def __init__(self, inputs, config, random_seed):
        super().__init__()
        assert config['width'] % 2 == 0
        self.config = dict(config)
        self.budget = max(config['depth'], config['width'] // 2, 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(random_seed))
            sizes = [inputs] + [config['width']] * config['depth'] + [1]
            self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
            for layer in self.layers:
                nn.init.zeros_(layer.bias)
        self.activation = GroupSort()
        self.project()

    @torch.no_grad()
    def project(self):
        for index, layer in enumerate(self.layers):
            norms = torch.linalg.vector_norm(layer.weight, ord=2 if index == 0 else 1, dim=1, keepdim=True)
            layer.weight.mul_((MARGIN / norms.clamp_min(1e-30)).clamp(max=1))
            layer.bias.clamp_(-self.budget, self.budget)

    def forward(self, z):
        # Fixed nonexpansive extension from the corollary's covariate cube.
        x = z.clamp(0, 1)
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return (self.config['L'] * self.layers[-1](x).squeeze(-1)).clamp(-2 * B, 2 * B)


@torch.no_grad()
def certificate(net):
    norms = [float(torch.linalg.vector_norm(layer.weight.detach().double(), ord=2 if j == 0 else 1, dim=1).max().cpu())
             for j, layer in enumerate(net.layers)]
    bias = max(float(layer.bias.detach().abs().max().cpu()) for layer in net.layers)
    assert all(v <= 1 + 1e-7 for v in norms), norms
    assert bias <= net.budget + 1e-7, (bias, net.budget)
    assert net.config['depth'] <= net.budget and net.config['width'] <= 2 * net.budget
    return dict(row_norms=norms, first_row_norm='euclidean', subsequent_row_norm='absolute_sum',
                certified_lipschitz=net.config['L'] * float(np.prod(norms)), L=net.config['L'],
                bias_max=bias, bias_cap=net.budget, depth=net.config['depth'], width=net.config['width'],
                K=net.budget, prediction_bound=2 * B, input_clipping='coordinatewise [0,1]',
                global_optimization_gap_certified=False)


@torch.no_grad()
def predict(net, z, batch_size=8192):
    device = next(net.parameters()).device
    out = []
    for first in range(0, len(z), batch_size):
        x = torch.as_tensor(np.asarray(z[first:first + batch_size]), dtype=torch.float32, device=device)
        out.append(net(x).cpu().numpy())
    result = np.concatenate(out)
    assert np.isfinite(result).all() and np.max(np.abs(result)) <= 2 * B + 1e-5
    return result


def fit(z, y, config, random_seed, updates, device='cpu', stop=None, select_training=False, check_every=250):
    started = time.perf_counter()
    assert np.isfinite(z).all() and np.isfinite(y).all() and np.max(np.abs(y)) <= B
    net = Network(z.shape[1], config, random_seed).to(device)
    with torch.no_grad():
        net.layers[-1].bias.fill_(float(np.mean(y)) / config['L'])
    net.project()
    x = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    target = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    # Dividing the loss by a positive fixed scale does not change its minimizer.
    loss_scale = max(float(np.std(y)), .1)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.get('lr', .003), weight_decay=0.)
    rng = torch.Generator(device=device).manual_seed(int(random_seed) + 73)
    history, best_state, best_score, selected_update = [], None, float('inf'), 0

    def mse_on(z_eval, y_eval):
        # Chunked evaluation does not feed evaluation outcomes into optimization.
        prediction = predict(net, z_eval)
        return float(np.mean((prediction - y_eval) ** 2))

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
                       training_n=len(y), loss_scale=loss_scale, loss='unpenalized squared error',
                       selection='inner stopping MSE' if stop is not None else 'training MSE',
                       response_B_violations=0)
    return net, diagnostics
