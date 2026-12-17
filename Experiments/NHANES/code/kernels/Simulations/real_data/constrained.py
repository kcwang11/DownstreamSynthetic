"""Housing tensor-hat basis used by the current frozen spline regression."""
from __future__ import annotations
import itertools
import numpy as np
from scipy import sparse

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
