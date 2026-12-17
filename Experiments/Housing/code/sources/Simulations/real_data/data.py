"""California Housing loading, normalization, and fixed sample split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_california_housing


SPLIT_SEED = 20261027
X_COLUMN = "MedInc"
Y_COLUMN = "MedHouseVal"
Z_COLUMNS = ("Latitude", "Longitude", "HouseAge")
RESULTS_DIRECTORY = Path(__file__).with_name("results")
SPLIT_FILE = RESULTS_DIRECTORY / "split_indices.npz"
TRANSFORM_FILE = RESULTS_DIRECTORY / "z_transform.json"


@dataclass(frozen=True)
class TabularSample:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    row_indices: np.ndarray | None = None

    def validate(self) -> None:
        if self.x.ndim != 1 or self.y.ndim != 1 or self.z.ndim != 2:
            raise ValueError("x/y must be vectors and z must be a matrix")
        if self.z.shape != (self.x.size, 3) or self.y.size != self.x.size:
            raise ValueError("sample must have X, Y, and three Z coordinates")

    def matrix_xy_z(self) -> np.ndarray:
        self.validate()
        return np.column_stack((self.x, self.y, self.z))

    @classmethod
    def from_matrix_xy_z(cls, values: np.ndarray) -> "TabularSample":
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != 5:
            raise ValueError("values must have columns X, Y, Z1, Z2, Z3")
        return cls(values[:, 0], values[:, 1], values[:, 2:5])


@dataclass(frozen=True)
class ZRangeTransform:
    columns: tuple[str, str, str]
    minimum: np.ndarray
    maximum: np.ndarray

    def transform(self, raw_z: np.ndarray) -> np.ndarray:
        raw_z = np.asarray(raw_z, dtype=float)
        return (raw_z - self.minimum) / (self.maximum - self.minimum)

    def inverse_transform(self, normalized_z: np.ndarray) -> np.ndarray:
        normalized_z = np.asarray(normalized_z, dtype=float)
        return normalized_z * (self.maximum - self.minimum) + self.minimum

    def as_json(self) -> dict[str, object]:
        return {
            "columns": list(self.columns),
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
            "source": "full published California Housing dataset ranges",
        }


@dataclass(frozen=True)
class CaliforniaHousingSplit:
    full: TabularSample
    training_pool: TabularSample
    reference: TabularSample
    transform: ZRangeTransform
    training_indices: np.ndarray
    reference_indices: np.ndarray


def load_california_housing_split(save_artifacts: bool = True) -> CaliforniaHousingSplit:
    frame = fetch_california_housing(as_frame=True).frame
    raw_z = frame.loc[:, Z_COLUMNS].to_numpy(dtype=float)
    transform = ZRangeTransform(
        columns=Z_COLUMNS,
        minimum=np.min(raw_z, axis=0),
        maximum=np.max(raw_z, axis=0),
    )
    full = TabularSample(
        x=frame[X_COLUMN].to_numpy(dtype=float),
        y=frame[Y_COLUMN].to_numpy(dtype=float),
        z=transform.transform(raw_z),
        row_indices=np.arange(frame.shape[0], dtype=int),
    )
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = rng.permutation(full.x.size)
    training_indices, reference_indices = np.array_split(shuffled, 2)

    def subset(indices: np.ndarray) -> TabularSample:
        return TabularSample(
            full.x[indices], full.y[indices], full.z[indices], indices.copy()
        )

    if save_artifacts:
        RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            SPLIT_FILE,
            split_seed=np.array([SPLIT_SEED], dtype=np.int64),
            training_indices=training_indices,
            reference_indices=reference_indices,
        )
        TRANSFORM_FILE.write_text(
            json.dumps(transform.as_json(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return CaliforniaHousingSplit(
        full=full,
        training_pool=subset(training_indices),
        reference=subset(reference_indices),
        transform=transform,
        training_indices=training_indices,
        reference_indices=reference_indices,
    )


def draw_training_sample(
    training_pool: TabularSample, size: int, rng: np.random.Generator
) -> TabularSample:
    if size > training_pool.x.size:
        raise ValueError("training sample cannot exceed the training pool")
    selected = rng.choice(training_pool.x.size, size=size, replace=False)
    rows = None
    if training_pool.row_indices is not None:
        rows = training_pool.row_indices[selected].copy()
    return TabularSample(
        training_pool.x[selected],
        training_pool.y[selected],
        training_pool.z[selected],
        rows,
    )
