"""Vector PLM, generic DDPM/conditional densities, and bounded pairwise splines.

All fitting APIs are blind to coefficient targets and population truth.
"""
from dataclasses import dataclass
import itertools
import math
import numpy as np
import torch
from torch import nn
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
import ot


def decode_z(z, groups):
    z = z.copy()
    z[:, :4] = np.clip(z[:, :4], 0, 1)
    for group in groups:
        # Nearest of the reference-coded legal categorical vertices.
        block = z[:, group]
        vertices = np.vstack((np.zeros(len(group)), np.eye(len(group))))
        distance = ((block[:, None, :] - vertices[None, :, :]) ** 2).sum(2)
        z[:, group] = vertices[distance.argmin(1)]
    return z


class Denoiser(nn.Module):
    def __init__(self, dimension, width):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, np.log(1000), 16)))
        self.net = nn.Sequential(nn.Linear(dimension + 32, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dimension))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        a = 2 * torch.pi * t[:, None].float() / 199 * self.frequencies[None, :]
        return self.net(torch.cat((x, torch.sin(a), torch.cos(a)), dim=1))


@dataclass
class DDPM:
    net: object
    location: np.ndarray
    scale: np.ndarray
    betas: object
    bars: object
    groups: list

    @torch.no_grad()
    def generate(self, size, seed):
        result = []
        rng = torch.Generator().manual_seed(int(seed))
        for first in range(0, size, 8192):
            current = torch.randn((min(8192, size - first), len(self.location)), generator=rng)
            for step in reversed(range(len(self.betas))):
                eps = self.net(current, torch.full((len(current),), step, dtype=torch.long))
                bar, beta = self.bars[step], self.betas[step]
                x0 = (current - torch.sqrt(1 - bar) * eps) / torch.sqrt(bar)
                previous = self.bars[step - 1] if step else torch.tensor(1.)
                current = torch.sqrt(previous) * beta / (1 - bar) * x0 + torch.sqrt(1 - beta) * (1 - previous) / (1 - bar) * current
                if step:
                    current += torch.sqrt(beta * (1 - previous) / (1 - bar)) * torch.randn(current.shape, generator=rng)
            result.append(current.numpy().astype(float) * self.scale + self.location)
        values = np.vstack(result)
        values[:, 3:] = decode_z(values[:, 3:], self.groups)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite DDPM release")
        return values


def fit_ddpm(values, config, seed, groups):
    location, scale = values.mean(0), values.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    data = torch.tensor((values - location) / scale, dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        net = Denoiser(values.shape[1], config["width"])
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    betas = torch.linspace(1e-4, .02, 200)
    bars = torch.cumprod(1 - betas, dim=0)
    rng = torch.Generator().manual_seed(int(seed))
    for step in range(config["updates"]):
        batch = data[torch.randint(len(data), (512,), generator=rng)]
        t = torch.randint(200, (len(batch),), generator=rng)
        noise = torch.randn(batch.shape, generator=rng)
        noisy = torch.sqrt(bars[t, None]) * batch + torch.sqrt(1 - bars[t, None]) * noise
        loss = ((net(noisy, t) - noise) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.param_groups[0]["lr"] = config["lr"] * .5 * (1 + math.cos(math.pi * step / max(config["updates"] - 1, 1)))
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite diffusion loss")
    return DDPM(net.eval(), location, scale, betas, bars, groups)


def energy_score(first, second, seed=0):
    # Proper multivariate distribution score, evaluated after categorical decoding.
    # Independent half-pairs estimate E||G-G'|| without a quadratic matrix.
    rng = np.random.default_rng(seed)
    a = first[rng.integers(len(first), size=2048)]
    b = first[rng.integers(len(first), size=2048)]
    y = second[rng.integers(len(second), size=2048)]
    return float(np.linalg.norm(a-y, axis=1).mean() - .5*np.linalg.norm(a-b, axis=1).mean())


def mean_fit(z, target, config, seed):
    return HistGradientBoostingRegressor(**config, early_stopping=False, random_state=int(seed)).fit(z, target)


def oof_means(values, parameters, seed, folds=5, full=False):
    z, targets = values[:, 3:], values[:, :3]
    pred = np.empty_like(targets)
    for fold, (fit, valid) in enumerate(KFold(folds, shuffle=True, random_state=int(seed)).split(z)):
        for j in range(3):
            model = mean_fit(z[fit], targets[fit, j], parameters[j], seed+fold*7+j)
            pred[valid, j] = model.predict(z[valid])
    fitted = [mean_fit(z, targets[:, j], parameters[j], seed+j+97) for j in range(3)] if full else None
    return pred, fitted


def coefficient(values, parameters, seed, prediction=None):
    prediction = oof_means(values, parameters, seed)[0] if prediction is None else prediction
    residual = values[:, :3] - prediction
    gram = residual[:, :2].T @ residual[:, :2] / len(values)
    eigenvalues = np.linalg.eigvalsh(gram)
    condition = float(eigenvalues[-1] / eigenvalues[0])
    if eigenvalues[0] <= 1e-9 or condition > 1e10:
        raise ValueError(f"Ill-conditioned residual covariance: {eigenvalues}")
    beta = np.linalg.solve(gram, residual[:, :2].T @ residual[:, 2] / len(values))
    return beta, {"gram_min_eigenvalue": float(eigenvalues[0]), "gram_condition": condition}


def outcome_oof(values, parameter, seed):
    """Refit only Y after calibration; X/Z/folds/settings are unchanged."""
    result=np.empty(len(values))
    for fold,(fit,valid) in enumerate(KFold(5,shuffle=True,random_state=int(seed)).split(values)):
        model=mean_fit(values[fit,3:],values[fit,2],parameter,seed+fold*7+2)
        result[valid]=model.predict(values[valid,3:])
    return result


class Mixture(nn.Module):
    def __init__(self, inputs, width, components):
        super().__init__()
        self.components = components
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, components*3))

    def forward(self, z):
        logits, means, raw = self.net(z).chunk(3, dim=-1)
        return logits, means, torch.nn.functional.softplus(raw) + .025


def mixture_loss(net, inputs, target):
    logits, means, scales = net(inputs)
    density = -.5*((target[:, None]-means)/scales)**2 - torch.log(scales) - .5*np.log(2*np.pi)
    return -torch.logsumexp(torch.log_softmax(logits, -1)+density, -1).mean()


@dataclass
class Factor:
    net: object
    location: np.ndarray
    scale: np.ndarray
    target_location: float
    target_scale: float

    def nll(self, inputs, target):
        with torch.no_grad():
            x = torch.tensor((inputs-self.location)/self.scale, dtype=torch.float32)
            y = torch.tensor((target-self.target_location)/self.target_scale, dtype=torch.float32)
            return float(mixture_loss(self.net, x, y)) + np.log(self.target_scale)

    def draw(self, inputs, rng):
        chunks = []
        with torch.no_grad():
            for start in range(0, len(inputs), 8192):
                x = torch.tensor((inputs[start:start+8192]-self.location)/self.scale, dtype=torch.float32)
                logits, means, scales = self.net(x)
                comp = torch.multinomial(torch.softmax(logits, -1), 1, generator=rng)
                v = means.gather(1,comp).squeeze(1) + scales.gather(1,comp).squeeze(1)*torch.randn(len(x),generator=rng)
                chunks.append(v.numpy()*self.target_scale+self.target_location)
        return np.concatenate(chunks)


def fit_factor(inputs, target, config, seed):
    loc, scale = inputs.mean(0), inputs.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    yl, ys = float(target.mean()), max(float(target.std()), 1e-6)
    x, y = torch.tensor((inputs-loc)/scale, dtype=torch.float32), torch.tensor((target-yl)/ys, dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(int(seed))
        net = Mixture(inputs.shape[1], config["width"], config["components"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=1e-4)
    rng = torch.Generator().manual_seed(int(seed))
    for step in range(config["updates"]):
        indices = torch.randint(len(x), (512,), generator=rng)
        loss = mixture_loss(net, x[indices], y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        optimizer.param_groups[0]["lr"] = config["lr"]*.5*(1+math.cos(math.pi*step/max(config["updates"]-1,1)))
        optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite conditional density loss")
    return Factor(net.eval(), loc, scale, yl, ys)


@dataclass
class Conditional:
    means: list
    factors: list
    z: np.ndarray

    def generate(self, size, seed):
        indices = np.random.default_rng(seed).integers(len(self.z), size=size)
        z = self.z[indices].copy()
        mean = np.column_stack([m.predict(z) for m in self.means])
        residual = np.empty((size, 3))
        rng = torch.Generator().manual_seed(int(seed))
        for j, factor in enumerate(self.factors):
            residual[:,j] = factor.draw(np.column_stack((z, residual[:,:j])), rng)
        result = np.column_stack((mean+residual,z))
        assert np.isfinite(result).all()
        return result


def fit_conditional(values, mean_parameters, factor_parameters, seed):
    pred, means = oof_means(values, mean_parameters, seed, full=True)
    residual = values[:,:3]-pred
    factors = [fit_factor(np.column_stack((values[:,3:], residual[:,:j])), residual[:,j], factor_parameters[j], seed+j+130) for j in range(3)]
    return Conditional(means, factors, values[:,3:].copy())


def spline_basis(z, intervals):
    """All main effects and pairs of the four continuous covariates; category contrasts.

    Category interactions are not included. This restricted approximation class
    is disclosed, rather than claimed to equal housing's full tensor space.
    """
    n, side = len(z), intervals+1
    blocks, constraints, axes, offset = [], [], [], 0
    terms = [(j,) for j in range(4)] + list(itertools.combinations(range(4),2))
    for term in terms:
        zz = np.clip(z[:,term],0,1)*intervals
        lower = np.minimum(np.floor(zz).astype(int), intervals-1)
        fraction = zz-lower
        bits = np.array(list(itertools.product([0,1],repeat=len(term))))
        coords = lower[:,None,:]+bits[None,:,:]
        weights = np.where(bits[None,:,:], fraction[:,None,:],1-fraction[:,None,:]).prod(2)
        columns = coords[:,:,0] if len(term)==1 else coords[:,:,0]*side+coords[:,:,1]
        dimension = side**len(term)
        block = sparse.csr_matrix((weights.ravel(),(np.repeat(np.arange(n),len(bits)),columns.ravel())),shape=(n,dimension))
        blocks.append(block)
        for local_axis, global_axis in enumerate(term):
            for coord in itertools.product(range(side),repeat=len(term)):
                if coord[local_axis]==intervals:
                    continue
                other = list(coord);other[local_axis]+=1
                a = coord[0] if len(term)==1 else coord[0]*side+coord[1]
                b = other[0] if len(term)==1 else other[0]*side+other[1]
                constraints.append((offset+a,offset+b)); axes.append(global_axis)
        offset += dimension
    blocks.append(sparse.csr_matrix(np.column_stack((np.ones(n),z[:,4:]))))
    dimension = offset+1+z.shape[1]-4
    rr = np.repeat(np.arange(len(constraints)),2)
    cc = np.array(constraints).ravel()
    vv = np.tile([-1.,1.],len(constraints))
    difference = sparse.csr_matrix((vv,(rr,cc)),shape=(len(constraints),dimension))
    return sparse.hstack(blocks,format="csr"), difference, np.array(axes)


def smoothness_bounds(values, parameters, seed):
    z = values[:,3:]
    quantiles = np.quantile(z[:,:4],[.25,.5,.75],axis=0)
    # Use observed rows for the other coordinates, preserving legal category
    # combinations while varying a continuous coordinate along each slice.
    base = z[[int(np.argmin(np.sum((z[:,:4]-q)**2,axis=1))) for q in quantiles]].copy()
    bounds = np.empty((3,4))
    for target in range(3):
        model = mean_fit(z, values[:,target], parameters[target],seed+target)
        for axis in range(4):
            points = np.repeat(base,31,axis=0)
            points[:,axis] = np.tile(np.linspace(0,1,31),3)
            pred = model.predict(points).reshape(3,31)
            bounds[target,axis] = max(1.,2*float(np.abs(np.diff(pred,axis=1)).max())*30)
    ranges = np.maximum(np.max(np.abs(values[:,:3]),axis=0)*2,2.)
    return bounds, ranges


@dataclass
class Spline:
    intervals: int
    coefficients: np.ndarray
    converged: bool
    violation: float

    def predict(self,z):
        return np.asarray(spline_basis(z,self.intervals)[0]@self.coefficients).ravel()


def fit_spline(z,target,config,bounds,amplitude):
    design, difference, axes = spline_basis(z,config["intervals"])
    dim = design.shape[1]
    # Every continuous coordinate belongs to one main effect and three pairs.
    cap = config["inflation"]*bounds[axes]/(4*config["intervals"])
    constraint = sparse.vstack((difference,sparse.eye(dim)),format="csr")
    limit = np.r_[cap,np.full(dim,amplitude)]
    gram = (design.T@design).toarray()/len(z) + config["ridge"]*np.eye(dim)
    rhs = np.asarray(design.T@target).ravel()/len(z)
    rho = .05
    ctc=(constraint.T@constraint).toarray()
    factor = cho_factor(gram+rho*ctc)
    coef = np.zeros(dim);projected = np.zeros(len(limit));dual = projected.copy()
    ctdense = constraint.T.toarray()
    converged = False
    for iteration in range(10000):
        coef = cho_solve(factor,rhs+rho*ctdense@(projected-dual))
        value = constraint@coef
        previous = projected.copy()
        projected = np.clip(value+dual,-limit,limit)
        dual += value-projected
        primal=float(np.max(np.abs(value-projected)))
        dual_residual=float(np.max(np.abs(rho*ctdense@(projected-previous))))
        if primal<1e-5 and dual_residual<1e-5:
            converged = True;break
        # Residual balancing changes the optimizer penalty, not the statistical
        # objective, predictor class, candidate hyperparameters or tolerance.
        if (iteration+1)%25==0:
            old_rho=rho
            if dual_residual>10*max(primal,1e-12):rho=max(rho/2,1e-6)
            elif primal>10*max(dual_residual,1e-12):rho=min(rho*2,10.)
            if rho!=old_rho:
                dual*=old_rho/rho
                factor=cho_factor(gram+rho*ctc)
    violation = float(np.maximum(np.abs(constraint@coef)-limit,0).max())
    if not converged or violation>2e-5:
        raise ValueError(f"Spline optimization failed convergence/feasibility: {violation}, iterations {iteration}")
    return Spline(config["intervals"],coef,True,violation)


def constrained_coefficient(values,parameters,bounds,ranges,seed):
    pred = np.empty((len(values),3))
    for fold,(fit,valid) in enumerate(KFold(5,shuffle=True,random_state=int(seed)).split(values)):
        for j in range(3):
            model = fit_spline(values[fit,3:],values[fit,j],parameters[j],bounds[j],ranges[j])
            pred[valid,j] = model.predict(values[valid,3:])
    return coefficient(values,None,seed,prediction=pred)


def w1(a,b):
    assert len(a)==len(b)
    cost = cdist(a[:,:2],b[:,:2])
    cost += cdist(a[:,2:3],b[:,2:3])
    cost += cdist(a[:,3:],b[:,3:])
    mass = np.full(len(a),1/len(a))
    result,log = ot.emd2(mass,mass,cost,numThreads=1,numItermax=1000000,log=True)
    if log["result_code"]!=1 or log["warning"] is not None:
        raise ValueError(f"Exact transport did not certify optimality: {log['warning']}, code {log['result_code']}")
    return float(result)
