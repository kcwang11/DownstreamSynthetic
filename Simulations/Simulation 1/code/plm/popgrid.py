"""Exact population calculations for laws on {-1,1}^2 x [0,1].

A law R is represented by the four joint densities q_xy(z) = R(X=x, Y=y, Z in dz)/dz on
a fine uniform grid of [0, 1].  All population functionals of Section 3 are then
computed by quadrature, without Monte Carlo error:
beta(R), A_R, conditional means, the constrained target beta_h(R) of (3.10), the two
terms of the identity in Proposition 3.2, and the conditional-generation
discrepancies of Theorem 3.5.
"""
import numpy as np
from simlib import fit_spline, predict

PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def grid(N=1 << 18):
    return (np.arange(N) + 0.5) / N


class PopLaw:
    def __init__(self, z, q):
        """q: dict (x, y) -> density array on grid z (sums to 1 over pairs and z)."""
        self.z = z
        self.q = q
        self.qZ = sum(q[p] for p in PAIRS)
        self.qZ_safe = np.maximum(self.qZ, 1e-300)
        cond = {p: q[p] / self.qZ_safe for p in PAIRS}
        self.cond = cond
        self.m = sum(p[0] * cond[p] for p in PAIRS)
        self.l = sum(p[1] * cond[p] for p in PAIRS)
        exy = sum(p[0] * p[1] * cond[p] for p in PAIRS)
        self.c = exy - self.m * self.l           # Cov(X, Y | Z)
        self.v = 1.0 - self.m ** 2               # Var(X | Z)
        # E[Y | X = x, Z]
        px1 = cond[(1, 1)] + cond[(1, -1)]
        pxm = cond[(-1, 1)] + cond[(-1, -1)]
        self.mu = {1: (cond[(1, 1)] - cond[(1, -1)]) / np.maximum(px1, 1e-300),
                   -1: (cond[(-1, 1)] - cond[(-1, -1)]) / np.maximum(pxm, 1e-300)}
        self.px = {1: px1, -1: pxm}

    def E(self, f):
        """Integral of f(z) against Q_Z."""
        return np.mean(f * self.qZ)

    @property
    def A(self):
        return self.E(self.v)

    @property
    def beta(self):
        return self.E(self.c) / self.E(self.v)

    def beta_with(self, mh, lh):
        """Residual-regression functional with nuisance functions (mh, lh) on the grid."""
        num = self.E(self.c + (self.m - mh) * (self.l - lh))
        den = self.E(self.v + (self.m - mh) ** 2)
        return num / den

    def project(self, f, K, dmax):
        """argmin over constrained hat splines of E_{Q_Z}[(f - u)^2]."""
        th = fit_spline(self.z, f, K, dmax, wt=self.qZ)
        return predict(th, self.z)

    def beta_h(self, K, dmax_x, dmax_y, return_nuis=False):
        mh = self.project(self.m, K, dmax_x)
        lh = self.project(self.l, K, dmax_y)
        b = self.beta_with(mh, lh)
        if return_nuis:
            return b, mh, lh
        return b


# ----------------------------------------------------------------------------
# Constructors
# ----------------------------------------------------------------------------

def counter_P(z, a):
    return PopLaw(z, {p: 0.25 * (1 + 0.5 * a * a * p[0] * p[1]) * np.ones_like(z)
                      for p in PAIRS})


def counter_Q(z, a, k):
    s = a * np.sin(2 * np.pi * k * z)
    return PopLaw(z, {p: 0.25 * (1 + p[0] * s) * (1 + p[1] * s) for p in PAIRS})


def binary_plm_P(z, m, g, beta0):
    mz, gz = m(z), g(z)
    return PopLaw(z, {p: 0.25 * (1 + p[0] * mz) * (1 + p[1] * (beta0 * p[0] + gz))
                      for p in PAIRS})


def warp_F(u, a, sx, sy):
    return u + (a * (sx + sy) * (1 - np.cos(2 * np.pi * u)) / (2 * np.pi)
                - a * a * sx * sy * np.sin(4 * np.pi * u) / (8 * np.pi)) / (1 + 0.5 * a * a * sx * sy)


def warp_f(u, a, sx, sy):
    s = np.sin(2 * np.pi * u)
    return (1 + a * sx * s) * (1 + a * sy * s) / (1 + 0.5 * a * a * sx * sy)


def binary_plm_warped(z, m, g, beta0, a, k):
    """Exact law of the CellWarp release of a binary PLM law (see simlib.CellWarp)."""
    t = z * k
    j = np.floor(t)
    u = t - j
    q = {}
    for (x, y) in PAIRS:
        zo = (j + warp_F(u, a, x, y)) / k
        p = 0.25 * (1 + x * m(zo)) * (1 + y * (beta0 * x + g(zo)))
        q[(x, y)] = p * warp_f(u, a, x, y)
    return PopLaw(z, q)


def mixture(P, Q, t):
    return PopLaw(P.z, {p: (1 - t) * P.q[p] + t * Q.q[p] for p in PAIRS})


# ----------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------

def tv(P, Q):
    return 0.5 * sum(np.mean(np.abs(P.q[p] - Q.q[p])) for p in PAIRS)


def w1_pairs(cP, cQ):
    """Pointwise W1 between two laws on {-1,1}^2 with ground cost |x-x'|+|y-y'|.

    The cost is twice the graph distance on the 4-cycle
    (1,1)-(1,-1)-(-1,-1)-(-1,1)-(1,1), for which optimal transport has the closed
    form 2 * min_c sum_i |S_i - c| with S_i the cumulative mass differences."""
    order = ((1, 1), (1, -1), (-1, -1), (-1, 1))
    d = np.stack([cQ[p] - cP[p] for p in order])
    S = np.cumsum(d, axis=0)
    med = np.median(S, axis=0)
    return 2.0 * np.sum(np.abs(S - med), axis=0)


def identity_terms(P, Q):
    """The two terms of Proposition 3.2 and the left side A_Q (beta(Q) - beta(P))."""
    bP = P.beta
    # psi_P(x, y, z) = (x - m_P)(y - l_P - bP (x - m_P))
    def Epsi(R):
        tot = 0.0
        for (x, y) in PAIRS:
            rx = x - P.m
            psi = rx * (y - P.l - bP * rx)
            tot += np.mean(R.q[(x, y)] * psi)
        return tot
    pop = Epsi(Q) - Epsi(P)
    dm, dl = Q.m - P.m, Q.l - P.l
    nuis = -Q.E(dm * (dl - bP * dm))
    lhs = Q.A * (Q.beta - bP)
    return lhs, pop, nuis
