"""Bounded-parameter ReLU regressions; fitting never receives a coefficient target."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import KFold
from .models import coefficient


CANDIDATES = [dict(width=w, depth=d, updates=u, lr=.001,
                   batch_size=512, parameter_bound=1., output_bound=40.)
              for u in [2000, 8000] for w, d in [(32, 2), (64, 2), (64, 3)]]


class BoundedReLU(nn.Module):
    def __init__(self, inputs, config):
        super().__init__()
        layers = []
        for _ in range(config['depth']):
            layers.extend([nn.Linear(inputs, config['width']), nn.ReLU()])
            inputs = config['width']
        layers.append(nn.Linear(inputs, 1))
        self.net = nn.Sequential(*layers)
        self.output_bound = config['output_bound']

    def forward(self, z):
        return self.net(z).squeeze(-1).clamp(-self.output_bound, self.output_bound)


@dataclass
class Regression:
    net: object
    diagnostics: dict

    @torch.no_grad()
    def predict(self, z):
        return np.concatenate([self.net(torch.as_tensor(z[i:i+8192], dtype=torch.float32)).numpy()
                               for i in range(0, len(z), 8192)]).astype(float)


def fit(z, target, config, random_seed):
    if not np.isfinite(z).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite regression input')
    with torch.random.fork_rng():
        torch.manual_seed(int(random_seed))
        net = BoundedReLU(z.shape[1], config)
    bound = float(config['parameter_bound'])
    with torch.no_grad():
        for p in net.parameters(): p.clamp_(-bound, bound)
    x = torch.as_tensor(z, dtype=torch.float32)
    y = torch.as_tensor(target, dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=config['lr'])
    rng = torch.Generator().manual_seed(int(random_seed))
    for _ in range(config['updates']):
        indices = torch.randint(len(x), (min(len(x), config['batch_size']),), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = (net(x[indices])-y[indices]).square().mean()
        if not torch.isfinite(loss): raise ValueError('Nonfinite NN loss')
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p in net.parameters(): p.clamp_(-bound, bound)
    net.eval()
    layers = [layer for layer in net.net if isinstance(layer, nn.Linear)]
    norms = [float(torch.linalg.matrix_norm(layer.weight.detach().double(), ord=2)) for layer in layers]
    largest = max(float(p.detach().abs().max()) for p in net.parameters())
    diagnostics = dict(max_absolute_parameter=largest, parameter_bound=bound,
                       layer_spectral_norms=norms, lipschitz_upper_bound=float(np.prod(norms)),
                       output_bound=config['output_bound'], updates=config['updates'],
                       optimization_gap_certified=False)
    if largest > bound+1e-6: raise ValueError('Parameter constraint violated')
    return Regression(net, diagnostics)


def cross_fitted_coefficient(values, configs, random_seed):
    prediction = np.empty((len(values), 3)); diagnostics = []
    for fold, (train, valid) in enumerate(KFold(5, shuffle=True, random_state=int(random_seed)).split(values)):
        for target in range(3):
            fitted = fit(values[train, 3:], values[train, target], configs[target], random_seed+fold*7+target)
            prediction[valid, target] = fitted.predict(values[valid, 3:])
            diagnostics.append(dict(fold=fold, target=target, **fitted.diagnostics))
    beta, gram = coefficient(values, None, random_seed, prediction=prediction)
    return beta, dict(**gram, regression_fits=diagnostics)
