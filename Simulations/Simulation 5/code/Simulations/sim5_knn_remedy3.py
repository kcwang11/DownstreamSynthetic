"""KNN versus the paper's bounded Lipschitz spline class for Simulation 5.

Real: X=h_alpha(Z)+UX+S, Y=h_alpha(Z)+UY+S, UX=-UY signs;
S is an independent shared sign. Real beta=0. Synthetic replaces S with
sign(sin(2*pi*frequency*Z)); synthetic beta=-1. No generator is fitted.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import cholesky_banded, cho_solve_banded
from threadpoolctl import threadpool_limits

from Simulations.sim5_alpha1_resolved import coupling_cost
from Simulations.sim5_real_sanity import h
from Simulations.sim5_reconstruction import sufficient_statistics, predict

L, B, C = 13., 3., 2.
NEIGHBORS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])


@njit(nogil=True, cache=True)
def nearest_starts(sorted_z, queries, neighbors):
    """Exact equal-weight KNN windows in one dimension; no distance matrix."""
    starts = np.empty(len(queries), dtype=np.int64)
    n = len(sorted_z)
    for i in range(len(queries)):
        lo, hi = 0, n-neighbors
        z = queries[i]
        while lo < hi:
            mid = (lo+hi)//2
            if z-sorted_z[mid] > sorted_z[mid+neighbors]-z:
                lo = mid+1
            else:
                hi = mid
        starts[i] = lo
    return starts


def knn_predict(sorted_z, cumulative_y, query, neighbors):
    starts = nearest_starts(sorted_z, query, int(neighbors))
    return (cumulative_y[starts+neighbors]-cumulative_y[starts])/neighbors


def fit_knn_pair(z, x, y, query, rng, fixed_neighbors=None):
    """Select neighbor count separately by validation; refit on training fold."""
    perm = rng.permutation(len(z))
    if fixed_neighbors is not None:
        if not 1 <= fixed_neighbors <= len(z):
            raise ValueError('Neighbor count must be between 1 and the training-fold size')
        order = np.argsort(z)
        sz = z[order]
        predictions = [knn_predict(sz, np.r_[0., np.cumsum(v[order])], query, fixed_neighbors)
                       for v in (x, y)]
        return predictions, [fixed_neighbors, fixed_neighbors]
    held = int(np.ceil(0.2*len(z)))
    val, train = perm[:held], perm[held:]
    order = train[np.argsort(z[train])]
    sz = z[order]
    sums = [np.r_[0., np.cumsum(v[order])] for v in (x, y)]
    scores = [[], []]
    candidates = NEIGHBORS[NEIGHBORS <= len(train)]
    for neighbors in candidates:
        starts = nearest_starts(sz, z[val], int(neighbors))
        for j, response in enumerate((x, y)):
            fitted = (sums[j][starts+neighbors]-sums[j][starts])/neighbors
            scores[j].append(float(np.mean((response[val]-fitted)**2)))
    chosen = [int(candidates[np.argmin(s)]) for s in scores]
    order = np.argsort(z)
    sz = z[order]
    predictions = []
    for response, neighbors in zip((x, y), chosen):
        cumulative = np.r_[0., np.cumsum(response[order])]
        predictions.append(knn_predict(sz, cumulative, query, neighbors))
    return predictions, chosen


def difference_transpose(v):
    return np.r_[-v[0], v[:-1]-v[1:], v[-1]]


def bounded_spline(z, y, intervals, alpha):
    """Minimize empirical squared loss over the exact order-2 spline class.

    |theta|<=2B and |diff theta|<=C*L*K^-min(alpha,1) are equivalent to
    the function range and Lipschitz bounds. No ridge changes the objective.
    """
    diagonal, off, rhs = sufficient_statistics(z, y, intervals)
    raw_band = np.zeros((2, intervals+1))
    raw_band[0] = diagonal
    raw_band[1, :-1] = off
    theta = cho_solve_banded((cholesky_banded(raw_band, lower=True), True), rhs)
    limit = C*L*intervals**(-min(alpha, 1))
    if np.max(np.abs(theta)) <= 2*B and np.max(np.abs(np.diff(theta))) <= limit:
        return theta, dict(iterations=0, primal_residual=0., stationarity_residual=0.,
                           max_abs_knot=float(np.max(np.abs(theta))),
                           max_abs_difference=float(np.max(np.abs(np.diff(theta)))),
                           difference_bound=limit)
    rho = float(diagonal.mean())
    counts = np.full(intervals+1, 2.)
    counts[[0, -1]] = 1.
    band = raw_band.copy()
    band[0] += rho*(1+counts)
    band[1, :-1] -= rho
    chol = cholesky_banded(band, lower=True)
    value = np.clip(theta, -2*B, 2*B)
    diff = np.clip(np.diff(theta), -limit, limit)
    dual_value, dual_diff = np.zeros_like(theta), np.zeros(intervals)
    scale = max(1., float(np.max(np.abs(rhs))))
    for iteration in range(1, 20001):
        theta = cho_solve_banded((chol, True),
            rhs+rho*(value-dual_value+difference_transpose(diff-dual_diff)))
        dt = np.diff(theta)
        previous_value, previous_diff = value.copy(), diff.copy()
        value = np.clip(theta+dual_value, -2*B, 2*B)
        diff = np.clip(dt+dual_diff, -limit, limit)
        dual_value += theta-value
        dual_diff += dt-diff
        primal = max(float(np.max(np.abs(theta-value))), float(np.max(np.abs(dt-diff))))
        dual = float(np.max(np.abs(rho*(value-previous_value+difference_transpose(diff-previous_diff)))))
        if primal < 1e-8 and dual < 1e-9*scale:
            return theta, dict(iterations=iteration, primal_residual=primal,
                stationarity_residual=dual/scale,
                max_abs_knot=float(np.max(np.abs(theta))),
                max_abs_difference=float(np.max(np.abs(dt))), difference_bound=limit)
    raise RuntimeError(f'QP did not converge for alpha={alpha}, K={intervals}')


def intervals_for(alpha, m, r):
    fitting = (m/np.log(m))**(1/(2*alpha+1))
    if alpha < 1:
        fitting = min(fitting, r**(-1/(1+alpha)))
    return max(2, int(np.ceil(fitting)))


def replicate(task):
    alpha, frequency, rep, m, fixed_neighbors = task
    seed = [20261105, 903, frequency, rep]
    if alpha != 1:
        seed.append(int(alpha*100))
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    z = rng.random(m)
    ux, uy = np.array([[1., -1.], [-1., 1.]])[rng.integers(0, 2, size=m)].T
    hz = h(z, alpha)
    d = np.sign(np.sin(2*np.pi*frequency*z))
    x, y = hz+ux+d, hz+uy+d
    true_mean = hz+d
    bound = coupling_cost(alpha, frequency, 2.)
    intervals = intervals_for(alpha, m, bound)
    folds = np.array_split(rng.permutation(m), 2)
    fitted = {name: np.empty((2, m)) for name in ('ordinary', 'constrained')}
    choices, diagnostics, empty_training_chunks = [], [], []
    for test, train in (folds, folds[::-1]):
        knn_predictions, chosen = fit_knn_pair(z[train], x[train], y[train], z[test], rng, fixed_neighbors)
        choices.extend(chosen)
        occupancy = np.bincount(np.minimum((z[train]*2*frequency).astype(int), 2*frequency-1), minlength=2*frequency)
        empty_training_chunks.append(int(np.sum(occupancy == 0)))
        for j, response in enumerate((x, y)):
            knots, diag = bounded_spline(z[train], response[train], intervals, alpha)
            diagnostics.append(diag)
            fitted['ordinary'][j, test] = knn_predictions[j]
            fitted['constrained'][j, test] = predict(z[test], knots)
    row = dict(alpha=alpha, frequency=frequency, replication=rep, m=m,
               intervals=intervals, neighbor_counts=choices,
               empty_sign_intervals_in_training=empty_training_chunks,
               solver_diagnostics=diagnostics)
    for name, predictions in fitted.items():
        rx, ry = x-predictions[0], y-predictions[1]
        row[name+'_beta'] = float(np.dot(rx, ry)/np.dot(rx, rx))
        for j, label in enumerate(('X', 'Y')):
            row[name+'_'+label+'_mean_mse'] = float(np.mean((predictions[j]-true_mean)**2))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alphas', type=float, nargs='+', choices=[0.25, 0.5, 1., 2.], default=[0.25, 0.5, 1., 2.])
    p.add_argument('--frequencies', type=int, nargs='+', default=[1, 8, 64, 512, 4096])
    p.add_argument('--sample-size', type=int, default=100000)
    p.add_argument('--replications', type=int, default=30)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--neighbors', type=int, help='fixed neighbor count; omit for prediction-error tuning')
    p.add_argument('--output', default='Simulations/sim5_knn_remedy3_results')
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), m=args.sample_size, L=L, B=B, C=C,
        mean_scales=[1, 1], real_beta=0, synthetic_beta=-1,
        ordinary=(f'Exact 1D equal-weight {args.neighbors}-nearest-neighbor regression; fixed for both responses and every training fold'
                  if args.neighbors is not None else 'Exact 1D equal-weight KNN; 20% training-fold validation; neighbor counts 1,2,...,1024 powers of two; separately tune X and Y; refit on full training fold'),
        constrained='Appendix S_alpha,K: order-2 B-splines; sup norm <=2B=6; Lip <=2L*K**max(1-alpha,0); unpenalized empirical least squares',
        intervals='ceil(min(r**(-1/(1+alpha)),(m/log(m))**(1/(2*alpha+1)))) for alpha<1; fitting term alone otherwise; minimum 2; r is coupling upper bound',
        source='User-provided manuscript, app:spline-construction and spline resolution rule',
        approximation='For these specified h_alpha, linear interpolation is feasible at C=2 and has O(K**(-alpha)) uniform error.',
        fitting='Tridiagonal ADMM QP; primal tolerance 1e-8, scaled stationarity tolerance 1e-9; raise if nonconvergent')
    (out/'config.json').write_text(json.dumps(config, indent=2))
    # Compile once before workers start.
    nearest_starts(np.array([0., 0.5, 1.]), np.array([0.2]), 1)
    raw, started = [], time.monotonic()
    total = len(args.alphas)*len(args.frequencies)*args.replications
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as executor:
        for alpha in args.alphas:
            for frequency in args.frequencies:
                futures = [executor.submit(replicate, (alpha, frequency, rep, args.sample_size, args.neighbors)) for rep in range(args.replications)]
                for future in as_completed(futures):
                    raw.append(future.result())
                    elapsed = time.monotonic()-started
                    eta = elapsed*(total-len(raw))/len(raw)
                    (out/'progress.txt').write_text(f'RUNNING | {100*len(raw)/total:.1f}% | {len(raw)}/{total} replications | elapsed {elapsed:.0f}s | ETA {eta:.0f}s\n')
                (out/'replications.json').write_text(json.dumps(raw, indent=2))
    summary = []
    for alpha in args.alphas:
        for frequency in args.frequencies:
            selected = [r for r in raw if r['alpha']==alpha and r['frequency']==frequency]
            row = dict(alpha=alpha, frequency=frequency, m=args.sample_size,
                       replications=args.replications, intervals=selected[0]['intervals'],
                       w1_coupling_bound=coupling_cost(alpha, frequency, 2.),
                       neighbors_min=min(k for r in selected for k in r['neighbor_counts']),
                       neighbors_max=max(k for r in selected for k in r['neighbor_counts']),
                       max_empty_training_sign_intervals=max(k for r in selected for k in r['empty_sign_intervals_in_training']))
            for name in ('ordinary', 'constrained'):
                betas = np.array([r[name+'_beta'] for r in selected])
                row[name+'_mean_beta'] = float(betas.mean())
                row[name+'_mean_beta_mcse'] = float(betas.std(ddof=1)/np.sqrt(len(betas)))
                row[name+'_rmse_to_real'] = float(np.sqrt(np.mean(betas**2)))
                for label in ('X', 'Y'):
                    row[name+'_'+label+'_mean_mse'] = float(np.mean([r[name+'_'+label+'_mean_mse'] for r in selected]))
            row['max_spline_range'] = max(d['max_abs_knot'] for r in selected for d in r['solver_diagnostics'])
            row['max_solver_primal_residual'] = max(d['primal_residual'] for r in selected for d in r['solver_diagnostics'])
            summary.append(row)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out/'progress.txt').write_text(f'DONE | {total}/{total} replications | elapsed {time.monotonic()-started:.1f}s\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
