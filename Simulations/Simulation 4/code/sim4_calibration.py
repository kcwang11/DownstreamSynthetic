"""Simulation 4 (Theorem 3.4): calibration transfers the real-data rate.

Real law: smooth binary PLM law (beta0 = 1/4).  Generator: a biased release
P_hat = 0.7 P0 + 0.3 R (smooth conditional means, beta(P_hat) far from beta0), so that the
nuisance estimation conditions A1-A3 hold for the pilot and for the release.
Calibration: Y_cal = Y + (beta_hat_n - beta_pilot)(X - b(Z)), b = spline fit of E[X|Z]
from the pilot.  Three one-at-a-time sweeps over n, m_cal and m; the other two sizes are
fixed at 2^20.
"""
import json
import numpy as np
from joblib import Parallel, delayed
from common import (RES, B0, real_law, pop_real, pop_mixture, sample_real, sample_mixture,
                    beta_ordinary, fit_spline, predict)
from simlib import cv_spline

LAW = real_law(1.0)
DELTA = 0.3
BIG = 2 ** 20
SWEEP = [2 ** j for j in range(8, 21, 2)]


def one(n, mcal, m, seed):
    rng = np.random.default_rng(seed)
    xr, yr, zr = sample_real(LAW, n, rng)
    b_real, _ = beta_ordinary(xr, yr, zr, rng)
    xp, yp, zp = sample_mixture(LAW, DELTA, mcal, rng)
    b_pilot, _ = beta_ordinary(xp, yp, zp, rng)
    th, _ = cv_spline(zp, xp, (1, 2, 4, 8, 16, 32), rng)
    x, y, z = sample_mixture(LAW, DELTA, m, rng)
    ycal = y + (b_real - b_pilot) * (x - predict(th, z))
    b_cal, _ = beta_ordinary(x, ycal, z, rng)
    b_unc, _ = beta_ordinary(x, y, z, rng)
    return dict(n=n, mcal=mcal, m=m, seed=seed, real=b_real, pilot=b_pilot,
                calibrated=b_cal, uncalibrated=b_unc)


def main():
    beta_hat = pop_mixture(pop_real(LAW), DELTA).beta
    jobs = []
    for s, name in enumerate(['n', 'mcal', 'm']):
        for j, v in enumerate(SWEEP):
            sizes = dict(n=BIG, mcal=BIG, m=BIG)
            sizes[name] = v
            jobs += [(name, sizes['n'], sizes['mcal'], sizes['m'], 10 ** 6 * s + 1000 * j + r)
                     for r in range(30)]
    res = Parallel(n_jobs=8)(delayed(one)(*j[1:]) for j in jobs)
    for j, r in zip(jobs, res):
        r['sweep'] = j[0]
    json.dump(dict(beta_hat_pop=beta_hat, rows=res), open(f'{RES}/sim4_calibration.json', 'w'),
              indent=1)


if __name__ == '__main__':
    main()
