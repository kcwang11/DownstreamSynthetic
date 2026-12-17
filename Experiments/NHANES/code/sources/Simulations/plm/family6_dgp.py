"""Exact real-data DGP for Simulation Family 6."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


BETA_0 = 1.5
RESIDUAL_PREDICTOR_VARIANCE = 1.0 / 12.0
REAL_SAMPLE_SIZES = (500, 2_000, 8_000)
RELEASE_MULTIPLIER = 20
REAL_DATASETS_PER_SIZE = 30
FIDELITY_N = 2_000
FIDELITY_DATASETS = 40
FIDELITY_SIGMAS = (0.01, 0.03, 0.1, 0.2, 0.3, 0.5)
MAIN_KERNEL_SIGMA = 0.3


@dataclass(frozen=True)
class ContinuousSample:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    def validate(self) -> None:
        if not (self.x.ndim == self.y.ndim == self.z.ndim == 1):
            raise ValueError("x, y, and z must be one-dimensional")
        if not (self.x.size == self.y.size == self.z.size):
            raise ValueError("x, y, and z must have equal lengths")

    def matrix_xyz(self) -> np.ndarray:
        self.validate()
        return np.column_stack((self.x, self.y, self.z))

    @classmethod
    def from_matrix_xyz(cls, matrix: np.ndarray) -> "ContinuousSample":
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != 3:
            raise ValueError("matrix must have columns X, Y, Z")
        return cls(matrix[:, 0], matrix[:, 1], matrix[:, 2])


def sample_real_dgp(size: int, rng: np.random.Generator) -> ContinuousSample:
    """Draw the real law exactly as stated in the simulation appendix."""

    if size < 1:
        raise ValueError("size must be positive")
    z = rng.uniform(0.0, 1.0, size)
    v = rng.uniform(-0.5, 0.5, size)
    u = rng.uniform(-0.25, 0.25, size)
    x = 0.5 * np.sin(2.0 * np.pi * z) + v
    y = 1.5 * x + 0.5 * np.cos(2.0 * np.pi * z) + u
    return ContinuousSample(x=x, y=y, z=z)


def true_mean_x(z: np.ndarray) -> np.ndarray:
    return 0.5 * np.sin(2.0 * np.pi * np.asarray(z, dtype=float))


def true_mean_y(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 0.75 * np.sin(2.0 * np.pi * z) + 0.5 * np.cos(2.0 * np.pi * z)


def true_conditional_mean_y(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return 1.5 * np.asarray(x, dtype=float) + 0.5 * np.cos(
        2.0 * np.pi * np.asarray(z, dtype=float)
    )


def oracle_residual_coefficient(sample: ContinuousSample) -> tuple[float, float]:
    """Coefficient and predictor variance using the known conditional means."""

    residual_x = sample.x - true_mean_x(sample.z)
    residual_y = sample.y - true_mean_y(sample.z)
    variance = float(np.mean(residual_x**2))
    coefficient = float(np.mean(residual_x * residual_y) / variance)
    return coefficient, variance

