"""Three-dimensional constrained tensor-product linear hat splines."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized, spsolve
from sklearn.model_selection import KFold

from .data import TabularSample
from .nuisance import NuisanceSettings, make_nuisance_learner


RESOLUTION_CANDIDATES = (2, 3, 4, 5, 6, 8)


@dataclass(frozen=True)
class AdmmSettings:
    rho: float = 0.01
    ridge: float = 1.0e-8
    max_iterations: int = 2_000
    absolute_tolerance: float = 1.0e-3
    relative_tolerance: float = 1.0e-3


@dataclass(frozen=True)
class SmoothnessGridSettings:
    grid_points: int = 31
    representative_quantiles: tuple[float, ...] = (0.25, 0.5, 0.75)
    inflation_factor: float = 2.0


@dataclass(frozen=True)
class SmoothnessBounds:
    x: np.ndarray
    y: np.ndarray
    grid_settings: SmoothnessGridSettings


@dataclass(frozen=True)
class TensorSplineFit:
    intervals: int
    coefficients: np.ndarray
    smoothness_bounds: np.ndarray
    converged: bool
    iterations: int

    def predict(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(tensor_hat_basis(z, self.intervals) @ self.coefficients)


def tensor_hat_basis(z: np.ndarray, intervals: int) -> sparse.csr_matrix:
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError("z must have three columns")
    clipped = np.clip(z, 0.0, 1.0)
    scaled = clipped * intervals
    lower = np.minimum(np.floor(scaled).astype(int), intervals - 1)
    fraction = scaled - lower
    side = intervals + 1
    bits = np.asarray(tuple(itertools.product((0, 1), repeat=3)), dtype=int)
    coordinates = lower[:, None, :] + bits[None, :, :]
    component_weights = np.where(
        bits[None, :, :] == 1,
        fraction[:, None, :],
        1.0 - fraction[:, None, :],
    )
    values = np.prod(component_weights, axis=2).ravel()
    columns = (
        (coordinates[:, :, 0] * side + coordinates[:, :, 1]) * side
        + coordinates[:, :, 2]
    ).ravel()
    rows = np.repeat(np.arange(z.shape[0]), 8)
    return sparse.csr_matrix(
        (values, (rows, columns)),
        shape=(z.shape[0], side**3),
    )


def adjacent_difference_matrix(intervals: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Return D and axis labels with rows theta[next]-theta[current]."""

    side = intervals + 1
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    axes: list[int] = []
    row = 0
    for axis in range(3):
        for i in range(side):
            for j in range(side):
                for k in range(side):
                    coordinate = [i, j, k]
                    if coordinate[axis] == intervals:
                        continue
                    next_coordinate = coordinate.copy()
                    next_coordinate[axis] += 1
                    current_index = (coordinate[0] * side + coordinate[1]) * side + coordinate[2]
                    next_index = (
                        (next_coordinate[0] * side + next_coordinate[1]) * side
                        + next_coordinate[2]
                    )
                    rows.extend((row, row))
                    columns.extend((current_index, next_index))
                    values.extend((-1.0, 1.0))
                    axes.append(axis)
                    row += 1
    return (
        sparse.csr_matrix((values, (rows, columns)), shape=(row, side**3)),
        np.asarray(axes, dtype=int),
    )


def fit_constrained_tensor_spline(
    z: np.ndarray,
    response: np.ndarray,
    intervals: int,
    smoothness_bounds: np.ndarray,
    settings: AdmmSettings,
) -> TensorSplineFit:
    """Solve constrained least squares by deterministic ADMM.

    A coefficient difference across adjacent knots in coordinate j is bounded
    by L_j / K: adjacent knots are 1/K apart, so this is exactly the discrete
    slope constraint |delta theta|/(1/K) <= L_j.
    """

    bounds = np.asarray(smoothness_bounds, dtype=float)
    if bounds.shape != (3,) or np.any(bounds < 0.0):
        raise ValueError("smoothness_bounds must be three nonnegative values")
    design = tensor_hat_basis(z, intervals)
    difference, axes = adjacent_difference_matrix(intervals)
    edge_bounds = bounds[axes] / intervals
    dimension = design.shape[1]
    system = (
        design.T @ design
        + settings.rho * (difference.T @ difference)
        + settings.ridge * sparse.eye(dimension, format="csc")
    ).tocsc()
    solve = factorized(system)
    rhs_data = np.asarray(design.T @ np.asarray(response, dtype=float)).ravel()
    coefficient = np.asarray(spsolve(
        (design.T @ design + settings.ridge * sparse.eye(dimension)).tocsc(),
        rhs_data,
    )).ravel()
    projected = np.clip(difference @ coefficient, -edge_bounds, edge_bounds)
    dual = np.zeros_like(projected)
    converged = False
    iteration = 0
    for iteration in range(1, settings.max_iterations + 1):
        coefficient = solve(
            rhs_data + settings.rho * np.asarray(difference.T @ (projected - dual)).ravel()
        )
        difference_value = np.asarray(difference @ coefficient).ravel()
        previous = projected.copy()
        projected = np.clip(difference_value + dual, -edge_bounds, edge_bounds)
        dual += difference_value - projected
        primal_norm = np.linalg.norm(difference_value - projected)
        dual_norm = settings.rho * np.linalg.norm(difference.T @ (projected - previous))
        primal_limit = settings.absolute_tolerance * np.sqrt(projected.size) + settings.relative_tolerance * max(
            np.linalg.norm(difference_value), np.linalg.norm(projected)
        )
        dual_limit = settings.absolute_tolerance * np.sqrt(dimension) + settings.relative_tolerance * np.linalg.norm(
            settings.rho * (difference.T @ dual)
        )
        if primal_norm <= primal_limit and dual_norm <= dual_limit:
            converged = True
            break
    return TensorSplineFit(intervals, coefficient, bounds, converged, iteration)


def estimate_owner_smoothness_bounds(
    real_sample: TabularSample,
    nuisance_settings: NuisanceSettings,
    random_seed: int,
    grid_settings: SmoothnessGridSettings = SmoothnessGridSettings(),
) -> SmoothnessBounds:
    real_sample.validate()
    models = []
    for offset, response in enumerate((real_sample.x, real_sample.y)):
        model = make_nuisance_learner(
            "hist_gradient_boosting", nuisance_settings, random_seed + offset
        )
        model.fit(real_sample.z, response)
        models.append(model)
    grid = np.linspace(0.0, 1.0, grid_settings.grid_points)
    quantiles = np.quantile(
        real_sample.z, grid_settings.representative_quantiles, axis=0
    )

    def bounds_for(model) -> np.ndarray:
        output = np.zeros(3, dtype=float)
        for axis in range(3):
            other = [value for value in range(3) if value != axis]
            largest = 0.0
            for first in range(len(grid_settings.representative_quantiles)):
                for second in range(len(grid_settings.representative_quantiles)):
                    points = np.empty((grid.size, 3), dtype=float)
                    points[:, axis] = grid
                    points[:, other[0]] = quantiles[first, other[0]]
                    points[:, other[1]] = quantiles[second, other[1]]
                    predictions = model.predict(points)
                    largest = max(largest, float(np.max(np.abs(np.diff(predictions) / np.diff(grid)))))
            output[axis] = grid_settings.inflation_factor * largest
        return output

    return SmoothnessBounds(bounds_for(models[0]), bounds_for(models[1]), grid_settings)


def _select_resolution(
    z: np.ndarray,
    response: np.ndarray,
    bounds: np.ndarray,
    seed: int,
    admm_settings: AdmmSettings,
    candidates: tuple[int, ...],
) -> int:
    rng = np.random.default_rng(seed)
    order = rng.permutation(z.shape[0])
    validation_size = max(1, int(np.ceil(0.2 * z.shape[0])))
    validation, fitting = order[:validation_size], order[validation_size:]
    errors = []
    for intervals in candidates:
        fit = fit_constrained_tensor_spline(
            z[fitting], response[fitting], intervals, bounds, admm_settings
        )
        errors.append(float(np.mean((response[validation] - fit.predict(z[validation])) ** 2)))
    return candidates[int(np.argmin(errors))]


def constrained_cross_fitted_coefficient(
    sample: TabularSample,
    bounds: SmoothnessBounds,
    random_seed: int,
    *,
    folds: int = 5,
    candidates: tuple[int, ...] = RESOLUTION_CANDIDATES,
    admm_settings: AdmmSettings = AdmmSettings(),
) -> tuple[float, list[dict[str, object]]]:
    sample.validate()
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_seed)
    predicted_x = np.empty(sample.x.size)
    predicted_y = np.empty(sample.y.size)
    diagnostics: list[dict[str, object]] = []
    for fold, (training, evaluation) in enumerate(splitter.split(sample.z)):
        fold_diagnostic: dict[str, object] = {"fold": fold}
        for name, response, output, slope_bounds, offset in (
            ("x", sample.x, predicted_x, bounds.x, 1),
            ("y", sample.y, predicted_y, bounds.y, 2),
        ):
            selected = _select_resolution(
                sample.z[training], response[training], slope_bounds,
                random_seed + 10 * fold + offset, admm_settings, candidates,
            )
            fit = fit_constrained_tensor_spline(
                sample.z[training], response[training], selected,
                slope_bounds, admm_settings,
            )
            output[evaluation] = fit.predict(sample.z[evaluation])
            fold_diagnostic[name] = {
                "K": selected, "converged": fit.converged,
                "iterations": fit.iterations,
            }
        diagnostics.append(fold_diagnostic)
    residual_x = sample.x - predicted_x
    residual_y = sample.y - predicted_y
    coefficient = float((residual_x @ residual_y) / (residual_x @ residual_x))
    return coefficient, diagnostics


def constrained_configuration_json(
    admm: AdmmSettings = AdmmSettings(),
    grid: SmoothnessGridSettings = SmoothnessGridSettings(),
) -> dict[str, object]:
    return {
        "candidate_intervals_per_coordinate": list(RESOLUTION_CANDIDATES),
        "basis": "tensor product of piecewise-linear one-dimensional hat bases",
        "adjacent_constraint": "abs(theta[next_j]-theta[current]) <= L_j/K",
        "cross_fitting_folds": 5,
        "resolution_validation_fraction": 0.20,
        "admm": asdict(admm),
        "smoothness_grid": asdict(grid),
    }
