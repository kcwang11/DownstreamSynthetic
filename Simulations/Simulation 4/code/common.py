"""Shared constructions for the Section 4 simulations.

Real laws are bounded binary partially linear laws on {-1,1}^2 x [0,1]:
    Z ~ U[0,1],  E[X|Z] = m(Z),  E[Y|X,Z] = beta0 X + g(Z),  X, Y in {-1,1}.
Learned laws ("releases") P_hat_n are indexed by the real-sample size n through a
prescribed generator rate r_n.  Two families are used:

  * warp(a, k):    each Z is moved inside its cell [j/k,(j+1)/k] by a monotone map that
                   depends on (X, Y).  (X, Y) are unchanged, so W_inf(P0, P_hat) <=
                   disp(a)/k exactly.  The release encodes (X, Y) in the fine position of
                   Z, so its conditional means oscillate at frequency k with amplitude ~a.
  * mixture(delta): (1 - delta) P0 + delta R with R putting (X, Y) = (s, s), s = +-1,
                   independently of a uniform Z.  Conditional means stay smooth;
                   TV and W1 are both proportional to delta.

All population quantities are computed exactly by quadrature (popgrid.py).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'plm'))

import popgrid as pg                                   # noqa: E402
from simlib import (BinaryPLMLaw, CellWarp, rademacher_mean, beta_ordinary,   # noqa: E402,F401
                    beta_constrained, fit_spline, predict, weierstrass, holder_constant,
                    sample_counter_P, sample_counter_Q, counter_certificate)

RES = os.path.join(HERE, 'results')
FIG = os.path.join(HERE, '..', '..', 'figures')
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

Z = pg.grid()
B0 = 0.25
M_SMOOTH = lambda z: 0.5 * np.sin(2 * np.pi * z)         # noqa: E731
G_SMOOTH = lambda z: 0.4 * np.cos(2 * np.pi * z)         # noqa: E731
L_M_SMOOTH = np.pi
L_L_SMOOTH = 2 * np.pi * np.hypot(B0 * 0.5, 0.4)
# Second-derivative bounds (alpha = 2): |m''| <= 0.5 (2 pi)^2, |l''| <= 0.419 (2 pi)^2.

P0_SMOOTH = BinaryPLMLaw(M_SMOOTH, G_SMOOTH, B0)


def real_law(alpha):
    """Real law whose conditional means have Hoelder smoothness alpha (constants L_m, L_l)."""
    if alpha >= 1:
        return dict(alpha=alpha, m=M_SMOOTH, g=G_SMOOTH, Lm=L_M_SMOOTH, Ll=L_L_SMOOTH)
    W = weierstrass(alpha)
    zz = np.linspace(0, 1, 200001)
    s = np.max(np.abs(W(zz)))
    cm, cg = 0.5 / s, 0.4 / s
    LW = holder_constant(W, alpha)
    return dict(alpha=alpha, m=lambda z: cm * W(z), g=lambda z: cg * W(z),
                Lm=cm * LW, Ll=(B0 * cm + cg) * LW)


# ----------------------------------------------------------------------------
# Releases
# ----------------------------------------------------------------------------

_DISP = {}


def warp_disp(a):
    key = round(a, 12)
    if key not in _DISP:
        _DISP[key] = CellWarp(a).disp
    return _DISP[key]


def warp_cert(a, k):
    """Exact W_inf coupling bound of the warp release."""
    return warp_disp(a) / k


def k_for_rate(r, a_of_k=None, a=None, kmax=1 << 14):
    """Smallest integer k with W_inf certificate <= r (amplitude fixed or a function of k)."""
    lo, hi = 1, kmax
    f = (lambda k: warp_cert(a, k)) if a_of_k is None else (lambda k: warp_cert(a_of_k(k), k))
    if f(hi) > r:
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if f(mid) <= r:
            hi = mid
        else:
            lo = mid + 1
    return lo


def pop_real(law):
    return pg.binary_plm_P(Z, law['m'], law['g'], B0)


def pop_warp(law, a, k):
    return pg.binary_plm_warped(Z, law['m'], law['g'], B0, a, k)


def sample_real(law, n, rng):
    return BinaryPLMLaw(law['m'], law['g'], B0).sample(n, rng)


def sample_warp(law, a, k, m, rng):
    x, y, z = sample_real(law, m, rng)
    return x, y, CellWarp(a).apply(z, x.astype(int), y.astype(int), k)


R_Q = {p: (0.5 if p[0] == p[1] else 0.0) * np.ones_like(Z) for p in pg.PAIRS}
R_LAW = pg.PopLaw(Z, R_Q)


def mixture_w1_unit(P0):
    """W1(P0, R) upper bound by the coupling that keeps Z fixed (exact pairwise OT)."""
    return P0.E(pg.w1_pairs(P0.cond, R_LAW.cond))


def pop_mixture(P0, delta):
    return pg.mixture(P0, R_LAW, delta)


def sample_mixture(law, delta, m, rng):
    x, y, z = sample_real(law, m, rng)
    s = np.where(rng.random(m) < 0.5, 1.0, -1.0)
    swap = rng.random(m) < delta
    x = np.where(swap, s, x)
    y = np.where(swap, s, y)
    return x, y, z


# ----------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------

def mmd_gauss(P, Q, s=1.0):
    """Exact Gaussian-kernel MMD (bandwidth s) for laws on {-1,1}^2 x [0,1], by FFT."""
    N = len(P.z)
    h = 1.0 / N
    t = (np.arange(-N + 1, N)) * h
    kz = np.exp(-t ** 2 / (2 * s * s))
    D = {p: (P.q[p] - Q.q[p]) * h for p in pg.PAIRS}
    L = 1 << int(np.ceil(np.log2(3 * N)))
    Kf = np.fft.rfft(kz, L)
    conv = {p: np.fft.irfft(np.fft.rfft(D[p], L) * Kf, L)[N - 1:2 * N - 1] for p in pg.PAIRS}
    tot = 0.0
    for p in pg.PAIRS:
        for p2 in pg.PAIRS:
            kxy = np.exp(-((p[0] - p2[0]) ** 2 + (p[1] - p2[1]) ** 2) / (2 * s * s))
            tot += kxy * np.dot(D[p], conv[p2])
    return float(np.sqrt(max(tot, 0.0)))


def sliced_w1(A, B, rng, nproj=200):
    """Sliced W1 between two equal-size samples (rows are observations)."""
    d = A.shape[1]
    th = rng.standard_normal((nproj, d))
    th /= np.linalg.norm(th, axis=1, keepdims=True)
    pa = np.sort(A @ th.T, axis=0)
    pb = np.sort(B @ th.T, axis=0)
    return float(np.mean(np.abs(pa - pb)))
