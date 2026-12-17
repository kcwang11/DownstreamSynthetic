"""Simulation 1 (Theorem 3.1): a consistent generator with an inconsistent coefficient.

Real law: Z ~ U[0,1] independent of (X, Y) in {-1,1}^2 with P(x, y) = (1 + a^2 xy / 2) / 4,
a = 1/2, so beta0 = 1/8.  Learned law P_hat_n: X, Y conditionally independent given Z with
means a sin(2 pi k_n Z + phi_n), random phase phi_n, and k_n the smallest integer with
W_inf certificate <= r_n = n^{-1/2}.  beta(P_hat_n) = 0 for every n.
"""
import json
import numpy as np
from joblib import Parallel, delayed
from common import (pg, Z, RES, counter_certificate, sample_counter_P, rademacher_mean,
                    beta_ordinary, mmd_gauss)

A = 0.5
NS = [2 ** j for j in range(6, 17)]


def k_of_n(n):
    r = n ** -0.5
    k = 1
    while counter_certificate(A, k) > r:
        k += 1
    return k


def sample_hat(m, k, phi, rng):
    z = rng.random(m)
    s = A * np.sin(2 * np.pi * k * z + phi)
    return rademacher_mean(s, rng), rademacher_mean(s, rng), z


def one(n, mult, seed):
    rng = np.random.default_rng(seed)
    k = k_of_n(n)
    phi = rng.uniform(0, 2 * np.pi)
    xr, yr, zr = sample_counter_P(n, A, rng)
    b_real, _ = beta_ordinary(xr, yr, zr, rng)
    x, y, z = sample_hat(mult * n, k, phi, rng)
    b_syn, _ = beta_ordinary(x, y, z, rng)
    return dict(n=n, m=mult * n, k=k, seed=seed, real=b_real, synthetic=b_syn)


def main():
    P = pg.counter_P(Z, A)
    pop = []
    for n in NS:
        k = k_of_n(n)
        Q = pg.counter_Q(Z, A, k)
        pop.append(dict(n=n, k=k, r_n=n ** -0.5, W_inf=counter_certificate(A, k), TV=pg.tv(P, Q),
                        MMD=mmd_gauss(P, Q), beta_P=P.beta, beta_hat=Q.beta))
    json.dump(pop, open(f'{RES}/sim1_population.json', 'w'), indent=1)
    jobs = [(n, mult, 1000 * j + 100 * mult + r) for j, n in enumerate(NS)
            for mult in (10, 100) if not (mult == 100 and n > 2 ** 14) for r in range(30)]
    res = Parallel(n_jobs=8)(delayed(one)(*a) for a in jobs)
    json.dump(res, open(f'{RES}/sim1_mc.json', 'w'), indent=1)
    # Population decomposition (Appendix diagnostic identity) for this release, n = 4096.
    Q = pg.counter_Q(Z, A, k_of_n(4096))
    lhs, popt, nuis = pg.identity_terms(P, Q)
    json.dump(dict(lhs=lhs, pop=popt, nuis=nuis, A_Q=Q.A),
              open(f'{RES}/sim1_identity.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
