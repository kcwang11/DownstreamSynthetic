"""Shared tools for the partially linear simulation studies (Section 5.1).

Contents
--------
* Piecewise-linear (hat-basis) splines on [0, 1] with K equal intervals, fitted by
  least squares either without constraints or with the convex constraint
  |theta_{j+1} - theta_j| <= dmax used in Theorem 3.9 (adjacent-knot differences,
  i.e. a Lipschitz bound dmax * K).
* Cross-fitted residual-regression estimators of the partially linear coefficient:
  - ``ordinary``: unconstrained splines whose resolution K is chosen by hold-out
    prediction error on the synthetic data (a prediction-tuned analysis);
  - ``constrained``: Lipschitz-constrained splines at a prescribed resolution.
* Laws used in the controlled experiments: the bounded counterexample of
  Theorem 3.1 / 3.4, and continuous partially linear laws with smooth or rough
  adjustment functions together with a certified W_infinity perturbation.
"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import cho_factor, cho_solve, solve_triangular, cholesky

# ----------------------------------------------------------------------------
# Hat-basis splines
# ----------------------------------------------------------------------------

def _hat(z, K):
    z = np.clip(z, 0.0, 1.0)
    t = z * K
    j = np.minimum(np.floor(t).astype(np.int64), K - 1)
    w = t - j
    return j, w


def gram(z, v, K, wt=None):
    """Normal equations of the hat basis: G = B'WB, b = B'Wv (W = diag(wt))."""
    j, w = _hat(z, K)
    n = K + 1
    w0, w1 = 1.0 - w, w
    if wt is not None:
        w0s, w1s = w0 * np.sqrt(wt), w1 * np.sqrt(wt)
        G, b = _gram_core(j, w0s, w1s, v * np.sqrt(wt), K)
        return G, b
    return _gram_core(j, w0, w1, v, K)


def _gram_core(j, w0, w1, v, K):
    n = K + 1
    diag = np.bincount(j, w0 * w0, n) + np.bincount(j + 1, w1 * w1, n)
    off = np.bincount(j, w0 * w1, n)[:K]
    G = np.diag(diag)
    G[np.arange(K), np.arange(1, n)] = off
    G[np.arange(1, n), np.arange(K)] = off
    b = np.bincount(j, w0 * v, n) + np.bincount(j + 1, w1 * v, n)
    return G, b


def predict(theta, z):
    K = len(theta) - 1
    j, w = _hat(z, K)
    return theta[j] * (1.0 - w) + theta[j + 1] * w


def fit_spline(z, v, K, dmax=None, ridge=1e-10, wt=None):
    """Least-squares hat spline; optional bound |theta_{j+1}-theta_j| <= dmax."""
    G, b = gram(z, v, K, wt)
    G = G + ridge * max(np.trace(G), 1.0) / (K + 1) * np.eye(K + 1)
    if dmax is None or not np.isfinite(dmax):
        return cho_solve(cho_factor(G), b)
    # theta = T phi with phi = (theta_0, d_1, ..., d_K) and box bounds on d.
    T = np.tril(np.ones((K + 1, K + 1)))
    H = T.T @ G @ T
    H = 0.5 * (H + H.T) + 1e-12 * np.trace(H) * np.eye(K + 1)
    R = cholesky(H, lower=False)              # H = R'R
    c = solve_triangular(R, T.T @ b, trans='T', lower=False)
    lb = np.r_[-np.inf, -dmax * np.ones(K)]
    ub = np.r_[np.inf, dmax * np.ones(K)]
    sol = lsq_linear(R, c, bounds=(lb, ub), method='bvls', tol=1e-12)
    return T @ sol.x


def cv_spline(z, v, grid, rng, frac=0.2):
    """Prediction-tuned unconstrained spline: choose K on a synthetic hold-out set."""
    n = len(z)
    idx = rng.permutation(n)
    nv = int(frac * n)
    va, tr = idx[:nv], idx[nv:]
    best, bestK = np.inf, grid[0]
    for K in grid:
        if K > max(len(tr) // 5, 1):
            break
        th = fit_spline(z[tr], v[tr], K)
        err = np.mean((v[va] - predict(th, z[va])) ** 2)
        if err < best:
            best, bestK = err, K
    return fit_spline(z, v, bestK), bestK


# ----------------------------------------------------------------------------
# Residual-regression estimators
# ----------------------------------------------------------------------------

CV_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def _crossfit(x, y, z, fitter, rng, folds=2):
    n = len(x)
    perm = rng.permutation(n)
    parts = np.array_split(perm, folds)
    num = den = 0.0
    info = []
    for f in range(folds):
        ev = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        mx, my, inf = fitter(x[tr], y[tr], z[tr])
        rx = x[ev] - mx(z[ev])
        ry = y[ev] - my(z[ev])
        num += rx @ ry
        den += rx @ rx
        info.append(inf)
    return num / den, info


def beta_ordinary(x, y, z, rng, grid=CV_GRID):
    """Cross-fitted residual regression with prediction-tuned unconstrained splines."""
    def fitter(xt, yt, zt):
        tx, Kx = cv_spline(zt, xt, grid, rng)
        ty, Ky = cv_spline(zt, yt, grid, rng)
        return (lambda s: predict(tx, s)), (lambda s: predict(ty, s)), (Kx, Ky)
    return _crossfit(x, y, z, fitter, rng)


def beta_constrained(x, y, z, K, dmax_x, dmax_y, rng):
    """Cross-fitted residual regression with Lipschitz-constrained splines."""
    def fitter(xt, yt, zt):
        tx = fit_spline(zt, xt, K, dmax_x)
        ty = fit_spline(zt, yt, K, dmax_y)
        return (lambda s: predict(tx, s)), (lambda s: predict(ty, s)), None
    return _crossfit(x, y, z, fitter, rng)[0]


def beta_fixedK(x, y, z, K, rng):
    """Cross-fitted residual regression with unconstrained splines at fixed K."""
    return beta_constrained(x, y, z, K, None, None, rng)


def beta_oracle_means(x, y, z, m, l):
    """Residual regression with known conditional means (population beta)."""
    rx = x - m(z)
    ry = y - l(z)
    return (rx @ ry) / (rx @ rx)


# ----------------------------------------------------------------------------
# Bounded counterexample (Theorem 3.1) and sharp family (Theorem 3.4)
# ----------------------------------------------------------------------------

def rademacher_mean(mu, rng):
    """Draw from {-1, 1} with the given conditional mean."""
    return np.where(rng.random(mu.shape) < (1.0 + mu) / 2.0, 1.0, -1.0)


def sample_counter_P(M, a, rng):
    z = rng.random(M)
    x = np.where(rng.random(M) < 0.5, 1.0, -1.0)
    y = rademacher_mean(0.5 * a * a * x, rng)
    return x, y, z


def sample_counter_Q(M, a, k, rng):
    z = rng.random(M)
    s = a * np.sin(2 * np.pi * k * z)
    return rademacher_mean(s, rng), rademacher_mean(s, rng), z


def counter_certificate(a, k, ngrid=20001):
    """Exact W_inf coupling bound sup_{x,y,z} |F_{xy,k}(z) - z| from (A.?) in the paper."""
    z = np.linspace(0, 1, ngrid)
    I1 = (1 - np.cos(2 * np.pi * k * z)) / (2 * np.pi * k)
    I2 = -np.sin(4 * np.pi * k * z) / (8 * np.pi * k)
    best = 0.0
    for xx in (-1, 1):
        for yy in (-1, 1):
            F = (a * (xx + yy) * I1 + a * a * xx * yy * I2) / (1 + 0.5 * a * a * xx * yy)
            best = max(best, np.max(np.abs(F)))
    return best


def counter_tv(a, k, ngrid=200001):
    """TV(P, Q_k) = 1/2 * int sum_{x,y} |p(x,y) - q(x,y|z)| dz."""
    z = (np.arange(ngrid) + 0.5) / ngrid
    s = np.sin(2 * np.pi * k * z)
    tot = 0.0
    for xx in (-1, 1):
        for yy in (-1, 1):
            p = 0.25 * (1 + 0.5 * a * a * xx * yy)
            q = 0.25 * (1 + a * xx * s) * (1 + a * yy * s)
            tot += np.mean(np.abs(p - q))
    return 0.5 * tot


# ----------------------------------------------------------------------------
# Continuous partially linear laws
# ----------------------------------------------------------------------------

def weierstrass(alpha, J=12, amp=1.0):
    """Globally alpha-Hoelder Weierstrass-type function on [0, 1]."""
    ph = np.arange(J + 1) * 1.3
    w = 2.0 ** (-alpha * np.arange(J + 1))
    def f(z):
        z = np.asarray(z)
        out = np.zeros_like(z, dtype=float)
        for j in range(J + 1):
            out += w[j] * np.sin(2 * np.pi * (2 ** j) * z + ph[j])
        return amp * out
    return f


def holder_constant(f, alpha, ngrid=1 << 15, nlag=200):
    z = np.linspace(0, 1, ngrid + 1)
    v = f(z)
    best = 0.0
    lags = np.unique(np.round(np.geomspace(1, ngrid // 2, nlag)).astype(int))
    for d in lags:
        r = np.max(np.abs(v[d:] - v[:-d])) / (d / ngrid) ** alpha
        best = max(best, r)
    return best


class PLMLaw:
    """Z ~ U[0,1], V ~ U[-1/2,1/2], U ~ U[-1/4,1/4];
    X = m(Z) + V, Y = beta0 X + g(Z) + U.  beta(P) = beta0, A_P = 1/12."""

    def __init__(self, m, g, beta0):
        self.m, self.g, self.beta0 = m, g, beta0

    def ell(self, z):
        return self.beta0 * self.m(z) + self.g(z)

    def sample(self, M, rng, return_noise=False):
        z = rng.random(M)
        v = rng.random(M) - 0.5
        u = 0.5 * (rng.random(M) - 0.5)
        x = self.m(z) + v
        y = self.beta0 * x + self.g(z) + u
        if return_noise:
            return x, y, z, v, u
        return x, y, z


class CellWarp:
    """Certified W_inf perturbation of a PLM law.

    Each Z is moved within its cell [j/k, (j+1)/k] by the monotone map
    u -> F_{sx,sy}^{-1}(u), where sx = sign(X - m_P(Z)), sy = sign(Y - l_P(Z)) and
    F_{sx,sy} is the distribution function of the density proportional to
    (1 + a sx sin 2 pi u)(1 + a sy sin 2 pi u) on [0, 1].  This transplants the
    mechanism of Theorem 3.1 onto a continuous law: (X, Y) are untouched and Z moves
    by at most eps = max |F^{-1}(u) - u| / k, so W_inf(P, Q) <= eps exactly.
    """

    def __init__(self, a, ngrid=4001):
        self.a = a
        u = np.linspace(0, 1, ngrid)
        self.u = u
        self.inv = {}
        disp = 0.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                F = u + (a * (sx + sy) * (1 - np.cos(2 * np.pi * u)) / (2 * np.pi)
                         - a * a * sx * sy * np.sin(4 * np.pi * u) / (8 * np.pi)
                         ) / (1 + 0.5 * a * a * sx * sy)
                self.inv[(sx, sy)] = F
                disp = max(disp, np.max(np.abs(F - u)))
        self.disp = disp  # max within-cell displacement, in cell units

    def eps(self, k):
        return self.disp / k

    def apply(self, z, sx, sy, k):
        t = z * k
        j = np.minimum(np.floor(t), k - 1)
        u = t - j
        out = np.empty_like(u)
        for (a1, a2), F in self.inv.items():
            sel = (sx == a1) & (sy == a2)
            out[sel] = np.interp(u[sel], F, self.u)
        return (j + out) / k


def sample_warped(law, warp, k, M, rng):
    x, y, z, v, u = law.sample(M, rng, return_noise=True)
    sx = np.where(v >= 0, 1, -1)
    sy = np.where(law.beta0 * v + u >= 0, 1, -1)
    return x, y, warp.apply(z, sx, sy, k)


class BinaryPLMLaw:
    """Bounded binary partially linear law (the setting of Theorems 3.1 and 3.4).

    Z ~ U[0,1];  X in {-1,1} with E[X|Z] = m(Z);  Y in {-1,1} with
    E[Y|X,Z] = beta0 X + g(Z).  Then beta(P) = beta0, l_P = beta0 m + g and
    A_P = E[1 - m(Z)^2].  Requires |m| <= 1 and |beta0| + |g| <= 1.
    """

    def __init__(self, m, g, beta0):
        self.m, self.g, self.beta0 = m, g, beta0

    def ell(self, z):
        return self.beta0 * self.m(z) + self.g(z)

    def sample(self, M, rng):
        z = rng.random(M)
        x = rademacher_mean(self.m(z), rng)
        y = rademacher_mean(self.beta0 * x + self.g(z), rng)
        return x, y, z


def sample_warped_binary(law, warp, k, M, rng):
    """Release Q: (X, Y) as under P; Z moved within its cell according to (X, Y)."""
    x, y, z = law.sample(M, rng)
    return x, y, warp.apply(z, x.astype(int), y.astype(int), k)
