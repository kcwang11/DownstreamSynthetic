"""Within-real-sample California Housing kernel experiment.

The target in this experiment is the cross-fitted coefficient of each real
sample itself.  Earlier held-out-reference analyses are deliberately not used
in any primary error calculation here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
# Windows joblib may try to invoke a missing system utility merely to discover
# a CPU count.  Supply an explicit ceiling that supports the requested
# 16-process experiment and avoids that platform-specific probe.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "16")
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from .constrained import (
    SmoothnessBounds,
    constrained_configuration_json,
    constrained_cross_fitted_coefficient,
    estimate_owner_smoothness_bounds,
)
from .data import RESULTS_DIRECTORY, TabularSample, draw_training_sample, load_california_housing_split
from .generators import KernelGenerator
from .nuisance import PRIMARY_NUISANCE_SETTINGS, ordinary_coefficient
from .wasserstein import exact_equal_weight_empirical_w1


BASE_SEED = 20261350
SAMPLE_SIZES = (500, 2_000, 8_000)
RELEASE_MULTIPLIERS = (1, 5, 20)
SIGMAS = (0.01, 0.03, 0.10, 0.20, 0.30, 0.50)
REPLICATIONS = 30
W1_SAMPLE_SIZE = 500
DEFAULT_N_JOBS = 16
PARALLEL_LOAD_SMOKE_REPLICATIONS = 16
FULL_CHECKPOINT_FILE = RESULTS_DIRECTORY / "within_sample_kernel_checkpoint.jsonl"
FULL_CONFIG_FILE = RESULTS_DIRECTORY / "within_sample_kernel_config.json"


@dataclass(frozen=True)
class RealContext:
    n: int
    replication: int
    real: TabularSample
    beta_hat_real: float
    bounds: SmoothnessBounds
    kernel_coordinate_scales: np.ndarray
    training_selection_seed: int
    real_analysis_seed: int
    bounds_seed: int
    beta_seconds: float
    bounds_seconds: float


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def _draw_real_sample(n: int, replication: int) -> tuple[TabularSample, int]:
    split = load_california_housing_split(save_artifacts=True)
    selection_seed = _seed(BASE_SEED, n, replication, 1)
    # draw_training_sample is generic sampling without replacement despite its
    # historical name.  Using ``full`` implements D_n from the full dataset.
    sample = draw_training_sample(split.full, n, np.random.default_rng(selection_seed))
    return sample, selection_seed


def _make_real_context(n: int, replication: int) -> RealContext:
    real, selection_seed = _draw_real_sample(n, replication)
    real_analysis_seed = _seed(BASE_SEED, n, replication, 2)
    bounds_seed = _seed(BASE_SEED, n, replication, 3)
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        beta_hat_real = ordinary_coefficient(
            real, real_analysis_seed, PRIMARY_NUISANCE_SETTINGS
        )
        beta_seconds = time.perf_counter() - started
        started = time.perf_counter()
        bounds = estimate_owner_smoothness_bounds(
            real, PRIMARY_NUISANCE_SETTINGS, bounds_seed
        )
        bounds_seconds = time.perf_counter() - started
    return RealContext(
        n=n,
        replication=replication,
        real=real,
        beta_hat_real=beta_hat_real,
        bounds=bounds,
        kernel_coordinate_scales=np.std(real.matrix_xy_z(), axis=0, ddof=0),
        training_selection_seed=selection_seed,
        real_analysis_seed=real_analysis_seed,
        bounds_seed=bounds_seed,
        beta_seconds=beta_seconds,
        bounds_seconds=bounds_seconds,
    )


def _w1_real_subsample(real: TabularSample, seed: int) -> TabularSample:
    if real.x.size == W1_SAMPLE_SIZE:
        return real
    selected = np.random.default_rng(seed).choice(
        real.x.size, size=W1_SAMPLE_SIZE, replace=False
    )
    return TabularSample(real.x[selected], real.y[selected], real.z[selected])


def _calibrated_coefficient(
    generator: KernelGenerator,
    beta_hat_real: float,
    m: int,
    pilot_seed: int,
    pilot_analysis_seed: int,
    final_seed: int,
    calibrated_analysis_seed: int,
) -> tuple[float, float]:
    """Independent pilot/final release, with the specified b(z)=0 map."""

    pilot = generator.generate(m, pilot_seed)
    pilot_beta = ordinary_coefficient(
        pilot, pilot_analysis_seed, PRIMARY_NUISANCE_SETTINGS
    )
    fresh = generator.generate(m, final_seed)
    calibrated = TabularSample(
        fresh.x.copy(),
        fresh.y + (beta_hat_real - pilot_beta) * fresh.x,
        fresh.z.copy(),
    )
    return (
        ordinary_coefficient(
            calibrated, calibrated_analysis_seed, PRIMARY_NUISANCE_SETTINGS
        ),
        pilot_beta,
    )


def _diagnostic_fields(constrained_diagnostics: list[dict[str, object]]) -> dict[str, object]:
    folds = [
        fold[response]
        for fold in constrained_diagnostics
        for response in ("x", "y")
    ]
    configuration = {
        "constrained_all_converged": all(bool(fold["converged"]) for fold in folds),
        "constrained_max_iterations": max(int(fold["iterations"]) for fold in folds),
        "constrained_selected_K": json.dumps(
            [[fold["x"]["K"], fold["y"]["K"]] for fold in constrained_diagnostics]
        ),
    }
    return configuration


def _run_sigma_context(context: RealContext, sigma: float, multipliers: Iterable[int], *, fitted_generator=None, cached_w1=None) -> list[dict[str, object]]:
    """Cache the fitted kernel generator and W1 once for one (D_n, sigma)."""

    generator_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), 10)
    w1_real_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), 11)
    w1_synthetic_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), 12)
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        # The coordinate scales are calculated once with D_n and reused over
        # every sigma and release size.  This is equivalent to the existing
        # fit_kernel_generator implementation with its stated ddof=0 rule.
        generator = fitted_generator if fitted_generator is not None else KernelGenerator(
            context.real.matrix_xy_z(), sigma, context.kernel_coordinate_scales
        )
        kernel_fit_seconds = time.perf_counter() - started

        started = time.perf_counter()
        if cached_w1 is None:
            w1_real = _w1_real_subsample(context.real, w1_real_seed)
            w1_synthetic = generator.generate(W1_SAMPLE_SIZE, w1_synthetic_seed)
            w1 = exact_equal_weight_empirical_w1(w1_real, w1_synthetic)
        else:
            w1 = cached_w1
        w1_seconds = time.perf_counter() - started

        rows: list[dict[str, object]] = []
        for multiplier in multipliers:
            m = multiplier * context.n
            ordinary_release_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 20)
            ordinary_analysis_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 21)
            constrained_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 22)
            pilot_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 23)
            pilot_analysis_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 24)
            calibrated_release_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 25)
            calibrated_analysis_seed = _seed(BASE_SEED, context.n, context.replication, int(sigma * 1000), multiplier, 26)

            started = time.perf_counter()
            ordinary_release = generator.generate(m, ordinary_release_seed)
            kernel_generation_seconds = time.perf_counter() - started
            started = time.perf_counter()
            beta_ordinary = ordinary_coefficient(
                ordinary_release, ordinary_analysis_seed, PRIMARY_NUISANCE_SETTINGS
            )
            ordinary_seconds = time.perf_counter() - started
            started = time.perf_counter()
            beta_constrained, constrained_diagnostics = constrained_cross_fitted_coefficient(
                ordinary_release, context.bounds, constrained_seed
            )
            constrained_seconds = time.perf_counter() - started
            started = time.perf_counter()
            beta_calibrated, beta_pilot = _calibrated_coefficient(
                generator, context.beta_hat_real, m, pilot_seed, pilot_analysis_seed,
                calibrated_release_seed, calibrated_analysis_seed,
            )
            calibration_seconds = time.perf_counter() - started
            rows.append({
                "n": context.n,
                "replication": context.replication,
                "sigma": sigma,
                "m": m,
                "beta_hat_real": context.beta_hat_real,
                "beta_hat_ordinary": beta_ordinary,
                "beta_hat_constrained": beta_constrained,
                "beta_hat_calibrated": beta_calibrated,
                "beta_hat_pilot": beta_pilot,
                "delta_ordinary": beta_ordinary - context.beta_hat_real,
                "delta_constrained": beta_constrained - context.beta_hat_real,
                "delta_calibrated": beta_calibrated - context.beta_hat_real,
                "w1": w1,
                "training_selection_seed": context.training_selection_seed,
                "real_analysis_seed": context.real_analysis_seed,
                "bounds_seed": context.bounds_seed,
                "generator_seed": generator_seed,
                "ordinary_release_seed": ordinary_release_seed,
                "ordinary_analysis_seed": ordinary_analysis_seed,
                "constrained_seed": constrained_seed,
                "pilot_seed": pilot_seed,
                "pilot_analysis_seed": pilot_analysis_seed,
                "calibrated_release_seed": calibrated_release_seed,
                "calibrated_analysis_seed": calibrated_analysis_seed,
                "w1_real_seed": w1_real_seed,
                "w1_synthetic_seed": w1_synthetic_seed,
                "real_beta_seconds": context.beta_seconds,
                "owner_bounds_seconds": context.bounds_seconds,
                "kernel_fit_seconds": kernel_fit_seconds,
                "kernel_generation_seconds": kernel_generation_seconds,
                "ordinary_seconds": ordinary_seconds,
                "constrained_seconds": constrained_seconds,
                "calibration_seconds": calibration_seconds,
                "w1_seconds": w1_seconds,
                **_diagnostic_fields(constrained_diagnostics),
            })
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_csv_atomic(path: Path, rows: list[dict[str, object]]) -> None:
    """Replace a CSV only after its complete sorted contents are durable."""

    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def summarize_within_sample(raw_rows: list[dict[str, object]], output: Path) -> None:
    grouped: dict[tuple[int, float, int], list[dict[str, object]]] = defaultdict(list)
    for row in raw_rows:
        grouped[(int(row["n"]), float(row["sigma"]), int(row["m"]))].append(row)
    summary: list[dict[str, object]] = []
    for (n, sigma, m), rows in sorted(grouped.items()):
        w1 = np.asarray([float(row["w1"]) for row in rows])
        for method in ("ordinary", "constrained", "calibrated"):
            delta = np.asarray([float(row[f"delta_{method}"]) for row in rows])
            summary.append({
                "n": n, "sigma": sigma, "m": m, "method": method,
                "mean_delta": float(np.mean(delta)),
                "rmse_delta": float(np.sqrt(np.mean(delta ** 2))),
                "median_absolute_delta": float(np.median(np.abs(delta)),),
                "sd_delta": float(np.std(delta, ddof=1)) if delta.size > 1 else 0.0,
                "mean_w1": float(np.mean(w1)),
                "sd_w1": float(np.std(w1, ddof=1)) if w1.size > 1 else 0.0,
                "replications": len(rows),
            })
    _write_csv(output, summary)


def _result_digest(rows: list[dict[str, object]]) -> str:
    ignored = {key for key in rows[0] if key.endswith("_seconds")}
    stable = [
        {key: value for key, value in row.items() if key not in ignored}
        for row in sorted(rows, key=lambda row: (row["replication"], row["sigma"], row["m"]))
    ]
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode("utf-8")).hexdigest()


def _cell_key(row: dict[str, object]) -> tuple[int, int, float, int]:
    return (
        int(row["n"]), int(row["replication"]),
        float(row.get("sigma", 0.0)), int(row["m"]),
    )


def _experiment_configuration(
    sample_sizes: tuple[int, ...],
    replications: int,
    sigmas: tuple[float, ...],
    release_multipliers: tuple[int, ...],
) -> dict[str, object]:
    """Configuration fields that determine cell identities and results."""

    configuration = {
        "checkpoint_schema_version": 1,
        "base_seed": BASE_SEED,
        "sample_sizes": list(sample_sizes),
        "release_multipliers": list(release_multipliers),
        "sigmas": list(sigmas),
        "replications": replications,
        "w1_sample_size": W1_SAMPLE_SIZE,
        "real_sample_source": "full California Housing dataset; sampling without replacement",
        "kernel_coordinate_sd_ddof": 0,
        "nuisance": PRIMARY_NUISANCE_SETTINGS.as_json(),
        "constrained": constrained_configuration_json(),
        "w1": {
            "solver": "scipy.optimize.linear_sum_assignment",
            "ground_metric": "abs(X-X') + abs(Y-Y') + Euclidean(normalized Z-Z')",
        },
    }
    # Normalize tuples and NumPy-compatible scalars to their on-disk JSON
    # representation before hashing or equality checks.
    return json.loads(json.dumps(configuration, sort_keys=True))


def _configuration_digest(configuration: dict[str, object]) -> str:
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _prepare_saved_configuration(
    path: Path,
    configuration: dict[str, object],
    *,
    n_jobs: int,
    status: str,
    timing: dict[str, object] | None = None,
) -> None:
    digest = _configuration_digest(configuration)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("configuration_sha256") != digest or saved.get("experiment_configuration") != configuration:
            raise ValueError(
                f"saved configuration does not match the requested experiment: {path}"
            )
    payload: dict[str, object] = {
        "configuration_sha256": digest,
        "experiment_configuration": configuration,
        "execution": {
            "selected_n_jobs": n_jobs,
            "inner_numerical_threads": 1,
            "status": status,
        },
    }
    if timing is not None:
        payload["execution"]["timing"] = timing  # type: ignore[index]
    _write_json_atomic(path, payload)


def _initialize_checkpoint(
    path: Path, configuration: dict[str, object]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "record_type": "metadata",
        "configuration_sha256": _configuration_digest(configuration),
        "experiment_configuration": configuration,
    }
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write((json.dumps(metadata, sort_keys=True) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path, configuration: dict[str, object]
) -> list[dict[str, object]]:
    """Read complete JSONL records and recover from a partial final append."""

    if not path.exists():
        _initialize_checkpoint(path, configuration)
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records: list[dict[str, object]] = []
    valid_bytes = 0
    for index, line in enumerate(lines):
        is_last = index == len(lines) - 1
        if not line.endswith(b"\n"):
            if not is_last:
                raise ValueError(f"malformed checkpoint record {index + 1}: {path}")
            break
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if not is_last:
                raise
            break
        records.append(record)
        valid_bytes += len(line)
    if valid_bytes != len(data):
        with path.open("r+b") as handle:
            handle.truncate(valid_bytes)
            handle.flush()
            os.fsync(handle.fileno())
    if not records or records[0].get("record_type") != "metadata":
        raise ValueError(f"checkpoint is missing its metadata header: {path}")
    metadata = records[0]
    if (
        metadata.get("configuration_sha256") != _configuration_digest(configuration)
        or metadata.get("experiment_configuration") != configuration
    ):
        raise ValueError(f"checkpoint configuration does not match: {path}")
    rows: list[dict[str, object]] = []
    seen: set[tuple[int, int, float, int]] = set()
    for record in records[1:]:
        if record.get("record_type") != "result" or not isinstance(record.get("row"), dict):
            raise ValueError(f"invalid checkpoint result record: {path}")
        row = record["row"]
        key = _cell_key(row)
        if key in seen:
            raise ValueError(f"duplicate checkpoint cell {key}: {path}")
        seen.add(key)
        rows.append(row)
    return rows


def _append_checkpoint_row(handle, row: dict[str, object]) -> None:
    record = {"record_type": "result", "row": row}
    handle.write((json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))
    handle.flush()
    os.fsync(handle.fileno())


def run_design(
    *,
    sample_sizes: Iterable[int],
    replications: int,
    sigmas: Iterable[float],
    release_multipliers: Iterable[int],
    n_jobs: int,
    output_raw: Path,
    output_summary: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Run one deterministic configuration; does not use held-out beta_ref."""

    sample_sizes, sigmas, release_multipliers = tuple(sample_sizes), tuple(sigmas), tuple(release_multipliers)
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    started = time.perf_counter()
    contexts = [
        _make_real_context(n, replication)
        for n in sample_sizes for replication in range(replications)
    ]
    preparation_seconds = time.perf_counter() - started
    jobs = [(context, sigma) for context in contexts for sigma in sigmas]
    started = time.perf_counter()
    if n_jobs == 1:
        grouped_rows = [_run_sigma_context(context, sigma, release_multipliers) for context, sigma in jobs]
    else:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            grouped_rows = Parallel(n_jobs=n_jobs)(
                delayed(_run_sigma_context)(context, sigma, release_multipliers)
                for context, sigma in jobs
            )
    analysis_seconds = time.perf_counter() - started
    rows = [row for block in grouped_rows for row in block]
    rows.sort(key=lambda row: (int(row["n"]), int(row["replication"]), float(row["sigma"]), int(row["m"])))
    _write_csv(output_raw, rows)
    summarize_within_sample(rows, output_summary)
    return rows, {
        "preparation_seconds": preparation_seconds,
        "parallel_analysis_seconds": analysis_seconds,
        "wall_seconds": preparation_seconds + analysis_seconds,
        "result_digest": _result_digest(rows),
        "independent_sigma_tasks": len(jobs),
    }


def run_checkpointed_design(
    *,
    sample_sizes: Iterable[int],
    replications: int,
    sigmas: Iterable[float],
    release_multipliers: Iterable[int],
    n_jobs: int,
    checkpoint_file: Path,
    configuration_file: Path,
    output_raw: Path,
    output_summary: Path,
    stop_after_new_rows: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Run missing cells and durably checkpoint every returned result row."""

    sample_sizes = tuple(int(value) for value in sample_sizes)
    sigmas = tuple(float(value) for value in sigmas)
    release_multipliers = tuple(int(value) for value in release_multipliers)
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    if stop_after_new_rows is not None and stop_after_new_rows < 1:
        raise ValueError("stop_after_new_rows must be positive")
    configuration = _experiment_configuration(
        sample_sizes, replications, sigmas, release_multipliers
    )
    _prepare_saved_configuration(
        configuration_file, configuration, n_jobs=n_jobs, status="running"
    )
    rows = _load_checkpoint(checkpoint_file, configuration)
    completed = {_cell_key(row) for row in rows}
    initial_completed = len(completed)
    expected = {
        (n, replication, sigma, multiplier * n)
        for n in sample_sizes
        for replication in range(replications)
        for sigma in sigmas
        for multiplier in release_multipliers
    }
    unexpected = completed - expected
    if unexpected:
        raise ValueError(f"checkpoint contains cells outside this experiment: {sorted(unexpected)[:3]}")

    started = time.perf_counter()
    jobs: list[tuple[RealContext, float, tuple[int, ...]]] = []
    planned_new_rows = 0
    for n in sample_sizes:
        for replication in range(replications):
            missing_by_sigma = {
                sigma: tuple(
                    multiplier
                    for multiplier in release_multipliers
                    if (n, replication, sigma, multiplier * n) not in completed
                )
                for sigma in sigmas
            }
            if not any(missing_by_sigma.values()):
                continue
            context = _make_real_context(n, replication)
            for sigma in sigmas:
                missing = missing_by_sigma[sigma]
                if not missing:
                    continue
                if stop_after_new_rows is not None:
                    remaining = stop_after_new_rows - planned_new_rows
                    if remaining <= 0:
                        break
                    missing = missing[:remaining]
                jobs.append((context, sigma, missing))
                planned_new_rows += len(missing)
            if stop_after_new_rows is not None and planned_new_rows >= stop_after_new_rows:
                break
        if stop_after_new_rows is not None and planned_new_rows >= stop_after_new_rows:
            break
    preparation_seconds = time.perf_counter() - started

    started = time.perf_counter()
    newly_saved = 0
    if n_jobs == 1:
        result_blocks = (
            _run_sigma_context(context, sigma, multipliers)
            for context, sigma, multipliers in jobs
        )
        parallel_owner = None
    else:
        parallel_owner = Parallel(n_jobs=n_jobs, return_as="generator_unordered")
        with parallel_config(backend="loky", inner_max_num_threads=1):
            result_blocks = parallel_owner(
                delayed(_run_sigma_context)(context, sigma, multipliers)
                for context, sigma, multipliers in jobs
            )
    with checkpoint_file.open("ab") as checkpoint_handle:
        for block in result_blocks:
            for row in block:
                key = _cell_key(row)
                if key in completed:
                    raise ValueError(f"worker returned duplicate completed cell: {key}")
                if key not in expected:
                    raise ValueError(f"worker returned unexpected cell: {key}")
                _append_checkpoint_row(checkpoint_handle, row)
                rows.append(row)
                completed.add(key)
                newly_saved += 1
    analysis_seconds = time.perf_counter() - started

    complete = completed == expected
    if complete:
        if len(rows) != len(expected) or len(completed) != len(expected):
            raise ValueError("completed checkpoint does not contain each expected cell exactly once")
        rows.sort(key=_cell_key)
        _write_csv_atomic(output_raw, rows)
        temporary_summary = output_summary.with_name(output_summary.name + ".tmp")
        summarize_within_sample(rows, temporary_summary)
        os.replace(temporary_summary, output_summary)
    timing = {
        "preparation_seconds": preparation_seconds,
        "parallel_analysis_seconds": analysis_seconds,
        "wall_seconds": preparation_seconds + analysis_seconds,
        "result_digest": _result_digest(rows) if rows else None,
        "scheduled_sigma_tasks": len(jobs),
        "initial_completed_cells": initial_completed,
        "newly_saved_cells": newly_saved,
        "completed_cells": len(completed),
        "expected_cells": len(expected),
        "complete": complete,
    }
    _prepare_saved_configuration(
        configuration_file,
        configuration,
        n_jobs=n_jobs,
        status="complete" if complete else "checkpointed_incomplete",
        timing=timing,
    )
    return rows, timing


def run_full_kernel_experiment(n_jobs: int = DEFAULT_N_JOBS) -> dict[str, object]:
    """Run or resume the full kernel grid from its durable checkpoint."""

    raw_file = RESULTS_DIRECTORY / "within_sample_kernel_raw.csv"
    summary_file = RESULTS_DIRECTORY / "within_sample_kernel_summary.csv"
    _, timing = run_checkpointed_design(
        sample_sizes=SAMPLE_SIZES,
        replications=REPLICATIONS,
        sigmas=SIGMAS,
        release_multipliers=RELEASE_MULTIPLIERS,
        n_jobs=n_jobs,
        checkpoint_file=FULL_CHECKPOINT_FILE,
        configuration_file=FULL_CONFIG_FILE,
        output_raw=raw_file,
        output_summary=summary_file,
    )
    return {
        "checkpoint_file": str(FULL_CHECKPOINT_FILE),
        "configuration_file": str(FULL_CONFIG_FILE),
        "raw_file": str(raw_file),
        "summary_file": str(summary_file),
        "timing": timing,
    }


def run_smoke_benchmarks() -> dict[str, object]:
    """Run only the prescribed n=500, m=500, two-replication smoke design."""

    physical_cores = None
    try:
        import psutil
        physical_cores = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    # There are only four independent (replication, sigma) tasks in the smoke
    # design, so more than four worker processes cannot increase concurrency.
    job_counts = (1, 2, 4)
    benchmark_rows = []
    serial_digest = None
    for n_jobs in job_counts:
        raw = RESULTS_DIRECTORY / f"within_sample_kernel_smoke_njobs{n_jobs}_raw.csv"
        summary = RESULTS_DIRECTORY / f"within_sample_kernel_smoke_njobs{n_jobs}_summary.csv"
        rows, timing = run_design(
            sample_sizes=(500,), replications=2, sigmas=(0.01, 0.10),
            release_multipliers=(1,), n_jobs=n_jobs,
            output_raw=raw, output_summary=summary,
        )
        if serial_digest is None:
            serial_digest = timing["result_digest"]
        benchmark_rows.append({
            "n_jobs": n_jobs,
            **timing,
            "identical_to_serial": timing["result_digest"] == serial_digest,
            "raw_file": raw.name,
            "summary_file": summary.name,
            "rows": len(rows),
        })
    serial_wall = float(benchmark_rows[0]["wall_seconds"])
    for row in benchmark_rows:
        row["speedup_vs_serial"] = serial_wall / float(row["wall_seconds"])
    report = {
        "label": "SMOKE TEST ONLY; FULL GRID NOT RUN",
        "design": {"n": 500, "m": 500, "sigmas": [0.01, 0.10], "replications": 2},
        "statistical_target": "delta = beta_hat_synthetic - beta_hat_real for the same D_n",
        "caching": {
            "per_real_sample": ["beta_hat_real", "owner_smoothness_bounds", "kernel_coordinate_scales"],
            "per_real_sample_sigma": ["fitted_kernel_generator", "W1"],
        },
        "parallelism": {
            "backend": "joblib loky process workers",
            "inner_threads": 1,
            "physical_cpu_count": physical_cores,
            "not_benchmarked_above_four_workers": "only four independent sigma tasks exist in this smoke design",
        },
        "gpu": {
            "torch_cuda_available": _cuda_available(),
            "native_gpu_paths": {
                "HistGradientBoosting": "CPU-only in this implementation",
                "constrained_tensor_splines": "CPU-only SciPy sparse/ADMM implementation",
                "exact_W1_assignment": "CPU-only SciPy linear_sum_assignment",
            },
        },
        "benchmark": benchmark_rows,
    }
    (RESULTS_DIRECTORY / "within_sample_kernel_smoke_benchmark.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def run_restart_smoke_test() -> dict[str, object]:
    """Checkpoint two cells, resume, and compare with a clean serial run."""

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="within_sample_restart_smoke_", dir=RESULTS_DIRECTORY
    ) as temporary_name:
        directory = Path(temporary_name)
        clean_rows, _ = run_design(
            sample_sizes=(500,), replications=1, sigmas=(0.01, 0.10),
            release_multipliers=(1,), n_jobs=1,
            output_raw=directory / "clean_raw.csv",
            output_summary=directory / "clean_summary.csv",
        )
        checkpoint = directory / "restart_checkpoint.jsonl"
        configuration = directory / "restart_config.json"
        restart_raw = directory / "restart_raw.csv"
        restart_summary = directory / "restart_summary.csv"
        partial_rows, partial_timing = run_checkpointed_design(
            sample_sizes=(500,), replications=1, sigmas=(0.01, 0.10),
            release_multipliers=(1,), n_jobs=1,
            checkpoint_file=checkpoint,
            configuration_file=configuration,
            output_raw=restart_raw,
            output_summary=restart_summary,
            stop_after_new_rows=1,
        )
        saved_before_restart = {
            _cell_key(row): json.dumps(row, sort_keys=True)
            for row in partial_rows
        }
        resumed_rows, resumed_timing = run_checkpointed_design(
            sample_sizes=(500,), replications=1, sigmas=(0.01, 0.10),
            release_multipliers=(1,), n_jobs=1,
            checkpoint_file=checkpoint,
            configuration_file=configuration,
            output_raw=restart_raw,
            output_summary=restart_summary,
        )
        saved_after_restart = {
            _cell_key(row): json.dumps(row, sort_keys=True)
            for row in resumed_rows if _cell_key(row) in saved_before_restart
        }
        completed_keys = [_cell_key(row) for row in resumed_rows]
        report = {
            "label": "RESTART SMOKE TEST; NOT THE FULL EXPERIMENT",
            "partial_saved_cells": partial_timing["completed_cells"],
            "resume_initial_completed_cells": resumed_timing["initial_completed_cells"],
            "resume_newly_saved_cells": resumed_timing["newly_saved_cells"],
            "final_completed_cells": resumed_timing["completed_cells"],
            "saved_cells_unchanged_after_restart": saved_before_restart == saved_after_restart,
            "no_duplicate_cells": len(completed_keys) == len(set(completed_keys)),
            "statistical_result_digest_clean": _result_digest(clean_rows),
            "statistical_result_digest_resumed": _result_digest(resumed_rows),
            "statistical_outputs_exact_match": _result_digest(clean_rows) == _result_digest(resumed_rows),
            "final_raw_written": restart_raw.exists(),
            "final_summary_written": restart_summary.exists(),
            "checkpoint_retained_through_completion": checkpoint.exists(),
        }
    report_file = RESULTS_DIRECTORY / "within_sample_kernel_restart_smoke.json"
    _write_json_atomic(report_file, report)
    return report


def run_parallel_load_smoke(n_jobs: int = DEFAULT_N_JOBS) -> dict[str, object]:
    """Exercise 16 workers with 32 independent small sigma tasks.

    This is a computational load test, not part of the publication grid.  It
    uses 16 independent n=500 real samples and two sigma values per sample.
    """

    raw_file = RESULTS_DIRECTORY / f"within_sample_kernel_load_smoke_njobs{n_jobs}_raw.csv"
    summary_file = RESULTS_DIRECTORY / f"within_sample_kernel_load_smoke_njobs{n_jobs}_summary.csv"
    rows, timing = run_design(
        sample_sizes=(500,),
        replications=PARALLEL_LOAD_SMOKE_REPLICATIONS,
        sigmas=(0.01, 0.10),
        release_multipliers=(1,),
        n_jobs=n_jobs,
        output_raw=raw_file,
        output_summary=summary_file,
    )
    report = {
        "label": "32-TASK PARALLEL LOAD SMOKE; NOT THE FULL EXPERIMENT",
        "n_jobs": n_jobs,
        "n": 500,
        "m": 500,
        "replications": PARALLEL_LOAD_SMOKE_REPLICATIONS,
        "sigmas": [0.01, 0.10],
        "expected_tasks": PARALLEL_LOAD_SMOKE_REPLICATIONS * 2,
        "completed_rows": len(rows),
        "all_constrained_fits_converged": all(
            bool(row["constrained_all_converged"]) for row in rows
        ),
        "maximum_constrained_iterations": max(
            int(row["constrained_max_iterations"]) for row in rows
        ),
        "raw_file": raw_file.name,
        "summary_file": summary_file.name,
        **timing,
    }
    report_file = RESULTS_DIRECTORY / f"within_sample_kernel_load_smoke_njobs{n_jobs}.json"
    report_file.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def run_full_size_memory_smoke() -> dict[str, object]:
    """Run one largest-size cell while sampling process-tree resident memory."""

    try:
        import psutil
    except ImportError as error:
        raise RuntimeError("psutil is required for the memory smoke test") from error

    process = psutil.Process()

    def process_tree_rss() -> int:
        total = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    stop = threading.Event()
    samples: list[int] = []

    def monitor() -> None:
        while not stop.wait(0.05):
            samples.append(process_tree_rss())

    baseline_rss = process_tree_rss()
    samples.append(baseline_rss)
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    try:
        raw_file = RESULTS_DIRECTORY / "within_sample_kernel_full_size_memory_smoke_raw.csv"
        summary_file = RESULTS_DIRECTORY / "within_sample_kernel_full_size_memory_smoke_summary.csv"
        rows, timing = run_design(
            sample_sizes=(8_000,),
            replications=1,
            sigmas=(0.30,),
            release_multipliers=(20,),
            n_jobs=1,
            output_raw=raw_file,
            output_summary=summary_file,
        )
    finally:
        stop.set()
        monitor_thread.join()
        samples.append(process_tree_rss())

    row = rows[0]
    peak_rss = max(samples)
    gib = 1024.0 ** 3
    report = {
        "label": "ONE-CELL FULL-SIZE MEMORY SMOKE; NOT THE FULL EXPERIMENT",
        "n": 8_000,
        "m": 160_000,
        "replication": 0,
        "sigma": 0.30,
        "n_jobs": 1,
        "memory_sampling_interval_seconds": 0.05,
        "memory_samples": len(samples),
        "baseline_process_tree_rss_bytes": baseline_rss,
        "peak_process_tree_rss_bytes": peak_rss,
        "incremental_peak_rss_bytes": peak_rss - baseline_rss,
        "baseline_process_tree_rss_gib": baseline_rss / gib,
        "peak_process_tree_rss_gib": peak_rss / gib,
        "incremental_peak_rss_gib": (peak_rss - baseline_rss) / gib,
        "naive_16_worker_peak_gib": 16.0 * peak_rss / gib,
        "timing": timing,
        "component_seconds": {
            key: float(row[key])
            for key in (
                "real_beta_seconds", "owner_bounds_seconds", "kernel_fit_seconds",
                "kernel_generation_seconds", "ordinary_seconds",
                "constrained_seconds", "calibration_seconds", "w1_seconds",
            )
        },
        "coefficients": {
            key: float(row[key])
            for key in (
                "beta_hat_real", "beta_hat_ordinary", "beta_hat_constrained",
                "beta_hat_calibrated", "beta_hat_pilot",
            )
        },
        "constrained_all_converged": bool(row["constrained_all_converged"]),
        "constrained_max_iterations": int(row["constrained_max_iterations"]),
        "raw_file": raw_file.name,
        "summary_file": summary_file.name,
    }
    (RESULTS_DIRECTORY / "within_sample_kernel_full_size_memory_smoke.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


if __name__ == "__main__":
    print(json.dumps(run_smoke_benchmarks(), indent=2, sort_keys=True))
