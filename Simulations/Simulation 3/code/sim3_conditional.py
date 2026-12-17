"""Simulation 3 (Theorem 3.3): conditional generation.

Real law: smooth binary PLM law (beta0 = 1/4).  Conditional releases keep Q_Z = P_Z and
specify P_hat(X = 1 | Z) and P_hat-means mu_hat(x, z) = E[Y | X = x, Z = z]:
  pair        mu_hat = beta0 x + g(z) + x e_n(z);   design unchanged.
              e_n(z) = r_n {1 + sin(2 pi k_n z)} with k_n = ceil(sqrt n): the conditional
              law is within O(r_n) (condition Ca) but the release's conditional means are
              increasingly irregular, so Theorem 3.2 gives no guarantee.
  mean-only   design changed by an O(1) amount, P_hat(X=1|Z) = (1 + m(Z))/2 + 0.3 sin(2 pi k_n Z),
              and mu_hat as in 'pair'.  Condition Cb holds at rate r_n, while
              delta_pair stays of order one.
  separate    X and Y drawn independently from the exact conditional marginals.
"""
import json
import numpy as np
from joblib import Parallel, delayed
from common import pg, Z, RES, B0, M_SMOOTH, G_SMOOTH, beta_ordinary, rademacher_mean

NS_POP = [2 ** j for j in range(6, 21)]
NS_MC = [2 ** j for j in range(6, 15, 2)]
FAMS = ['pair', 'mean-only', 'separate']


def spec(fam, n, z):
    r = n ** -0.5
    k = int(np.ceil(np.sqrt(n)))
    m, g = M_SMOOTH(z), G_SMOOTH(z)
    px = 0.5 * (1 + m)
    e = r * (1 + np.sin(2 * np.pi * k * z))
    mu = {1: B0 + g + e, -1: -B0 + g - e}
    if fam == 'mean-only':
        px = np.clip(px + 0.3 * np.sin(2 * np.pi * k * z), 0.02, 0.98)
    if fam == 'separate':
        px = 0.5 * (1 + m)
        ell = B0 * m + g
        return px, None, ell
    return px, mu, None


def pop_law(fam, n):
    px, mu, ell = spec(fam, n, Z)
    q = {}
    for (x, y) in pg.PAIRS:
        pxx = px if x == 1 else 1 - px
        if fam == 'separate':
            q[(x, y)] = pxx * 0.5 * (1 + y * ell)
        else:
            q[(x, y)] = pxx * 0.5 * (1 + y * mu[x])
    return pg.PopLaw(Z, q)


def pop_row(fam, n):
    P = pg.binary_plm_P(Z, M_SMOOTH, G_SMOOTH, B0)
    Q = pop_law(fam, n)
    dpair = Q.E(pg.w1_pairs(P.cond, Q.cond))
    dmean = np.sqrt(sum(Q.E(Q.px[x] * (Q.mu[x] - P.mu[x]) ** 2) for x in (1, -1)))
    return dict(fam=fam, n=n, r_n=n ** -0.5, err=abs(Q.beta - B0), beta_hat=Q.beta,
                delta_pair=dpair, delta_mean=float(dmean), A_Q=Q.A,
                mean_bound=float(dmean / np.sqrt(Q.A)), TV=pg.tv(P, Q))


def mc_row(fam, n, m, seed):
    rng = np.random.default_rng(seed)
    z = rng.random(m)
    px, mu, ell = spec(fam, n, z)
    x = np.where(rng.random(m) < px, 1.0, -1.0)
    if fam == 'separate':
        y = rademacher_mean(ell, rng)
    else:
        y = rademacher_mean(np.where(x > 0, mu[1], mu[-1]), rng)
    b, _ = beta_ordinary(x, y, z, rng)
    return dict(fam=fam, n=n, m=m, seed=seed, est=b)


def main():
    pop = [pop_row(f, n) for f in FAMS for n in NS_POP]
    json.dump(pop, open(f'{RES}/sim3_population.json', 'w'), indent=1)
    jobs = [(f, n, 100 * n, 10 ** 6 * i + 1000 * j + r) for i, f in enumerate(FAMS)
            for j, n in enumerate(NS_MC) for r in range(20)]
    res = Parallel(n_jobs=8)(delayed(mc_row)(*j) for j in jobs)
    json.dump(res, open(f'{RES}/sim3_mc.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
