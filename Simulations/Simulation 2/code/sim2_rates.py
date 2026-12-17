"""Simulation 2 (Theorem 3.2): from a generator rate r_n to a coefficient rate.

Real law: smooth binary PLM law (beta0 = 1/4).  Generator rate r_n = n^{-1/2}.
Two release families with exact certificates:
  mixture   P_hat_n = (1 - delta_n) P0 + delta_n R,  W1 <= delta_n W1(P0,R) = r_n.
            Conditional means remain smooth (any alpha); TV = delta_n TV(P0, R).
  warp_a    amplitude a_k = 0.7 k^{-alpha}, k_n smallest with W_inf certificate <= r_n.
            The release's conditional means stay in a fixed C^alpha ball.
Outputs: exact transfer error vs n, estimator error vs n (m = 100 n), error vs m at fixed
n, and fitted exponents for a grid of alpha.
"""
import json
import numpy as np
from joblib import Parallel, delayed
from common import (pg, Z, RES, B0, real_law, pop_real, pop_warp, pop_mixture, sample_warp,
                    sample_mixture, warp_cert, k_for_rate, mixture_w1_unit, R_LAW, beta_ordinary)

C0 = 0.7
ALPHAS = [0.25, 0.5, 1.0, 2.0]
ALPHA_GRID = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 3.0]
NS_POP = [2 ** j for j in range(6, 25)]
NS_MC = [2 ** j for j in range(6, 15, 2)]
LAW = real_law(1.0)
P0 = pop_real(LAW)
W1U = mixture_w1_unit(P0)


def a_of(alpha):
    return lambda k: C0 * k ** (-alpha)


def release(fam, n):
    r = n ** -0.5
    if fam == 'mixture':
        d = r / W1U
        return dict(delta=d, cert=r), pop_mixture(P0, d)
    alpha = float(fam.split('_')[1])
    k = k_for_rate(r, a_of_k=a_of(alpha))
    a = a_of(alpha)(k)
    return dict(k=k, a=a, cert=warp_cert(a, k)), pop_warp(LAW, a, k)


def pop_row(fam, n):
    info, Q = release(fam, n)
    return dict(fam=fam, n=n, r_n=n ** -0.5, **info, beta_hat=Q.beta, err=abs(Q.beta - B0),
                TV=pg.tv(P0, Q))


def sample(fam, info, m, rng):
    if fam == 'mixture':
        return sample_mixture(LAW, info['delta'], m, rng)
    return sample_warp(LAW, info['a'], info['k'], m, rng)


def mc_row(fam, n, m, seed):
    rng = np.random.default_rng(seed)
    r = n ** -0.5
    if fam == 'mixture':
        info = dict(delta=r / W1U)
    else:
        alpha = float(fam.split('_')[1])
        k = k_for_rate(r, a_of_k=a_of(alpha))
        info = dict(k=k, a=a_of(alpha)(k))
    x, y, z = sample(fam, info, m, rng)
    b, _ = beta_ordinary(x, y, z, rng)
    return dict(fam=fam, n=n, m=m, seed=seed, est=b)


def main():
    fams = ['mixture'] + [f'warp_{a:g}' for a in ALPHAS]
    grid_fams = [f'warp_{a:g}' for a in ALPHA_GRID]
    pop = Parallel(n_jobs=8)(delayed(pop_row)(f, n) for f in sorted(set(fams + grid_fams))
                             for n in NS_POP)
    json.dump(dict(rows=pop, W1_unit=W1U, TV_unit=pg.tv(P0, R_LAW)),
              open(f'{RES}/sim2_population.json', 'w'), indent=1)
    print('population done', flush=True)
    jobs = [(f, n, 100 * n, 10 ** 6 * i + 1000 * j + r) for i, f in enumerate(fams)
            for j, n in enumerate(NS_MC) for r in range(20)]
    jobs += [(f, 1024, m, 5 * 10 ** 7 + 10 ** 6 * i + 1000 * j + r) for i, f in enumerate(fams)
             for j, m in enumerate([1000, 3162, 10000, 31623, 100000, 316228, 1000000, 3162278])
             for r in range(30 if m <= 10 ** 6 else 12)]
    res = Parallel(n_jobs=8)(delayed(mc_row)(*j) for j in jobs)
    json.dump(res, open(f'{RES}/sim2_mc.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
