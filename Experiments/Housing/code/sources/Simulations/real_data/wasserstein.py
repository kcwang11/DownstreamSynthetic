"""Exact empirical transport and TV diagnostics for California Housing."""

from __future__ import annotations

import numpy as np
import ot
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import TabularSample


def california_ground_cost(
    first: TabularSample, second: TabularSample
) -> np.ndarray:
    """Return |X-X'| + |Y-Y'| + ||Z-Z'||_2 with normalized Z."""

    first.validate()
    second.validate()
    return (
        np.abs(first.x[:, None] - second.x[None, :])
        + np.abs(first.y[:, None] - second.y[None, :])
        + cdist(first.z, second.z, metric="euclidean")
    )


def exact_equal_weight_empirical_w1(
    first: TabularSample, second: TabularSample
) -> float:
    """Minimum-cost one-to-one assignment, reported as mean matched cost."""

    if first.x.size != second.x.size:
        raise ValueError("empirical measures must have the same number of records")
    cost = california_ground_cost(first, second)
    rows, columns = linear_sum_assignment(cost)
    return float(np.mean(cost[rows, columns]))


def pot_equal_weight_empirical_w1(first: TabularSample, second: TabularSample) -> float:
    """Exact balanced empirical W1 using POT's network-simplex solver.

    Each record has mass ``1 / n``.  No entropic regularization or Sinkhorn
    approximation is used.  With equal sample sizes this has the same
    mathematical target as :func:`exact_equal_weight_empirical_w1`.
    """

    if first.x.size != second.x.size:
        raise ValueError("empirical measures must have the same number of records")
    sample_size = first.x.size
    weights = np.full(sample_size, 1.0 / sample_size, dtype=float)
    return float(
        ot.emd2(
            weights,
            weights,
            california_ground_cost(first, second),
            numThreads=1,
        )
    )


def direct_empirical_total_variation(
    first: TabularSample, second: TabularSample
) -> float:
    """Exact TV between the two equally weighted *empirical* measures.

    This is ``1 - sum_s min(P_n({s}), Q_n({s}))``.  It is deliberately kept
    separate from any binned or density-estimated TV: for continuous synthetic
    releases it will generally equal one because the two samples have no
    exactly shared records.
    """

    if first.x.size != second.x.size:
        raise ValueError("empirical measures must have the same number of records")

    def record_counts(sample: TabularSample) -> dict[bytes, int]:
        records = np.column_stack((sample.x, sample.y, sample.z))
        return {
            row.tobytes(): int(count)
            for row, count in zip(*np.unique(records, axis=0, return_counts=True))
        }

    first_counts = record_counts(first)
    second_counts = record_counts(second)
    common_mass = sum(
        min(count, second_counts.get(record, 0))
        for record, count in first_counts.items()
    ) / first.x.size
    return float(1.0 - common_mass)
