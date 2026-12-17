"""Apply the existing GroupSort analysis to the replacement NHANES releases.

The generator, release seed, folds, target coefficients, network settings,
two-start selection and stopping decisions are all taken from saved sources.
No generator training or hyperparameter search is performed here.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch
from sklearn.model_selection import KFold

from Simulations.groupsort_full import run as native
from Simulations.nhanes_design.context import atomic_json, seed

SIM = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run_v1"
ORIGINAL = SIM / "groupsort_full/results"
REVISION = SIM / "observed_revision/run_v1"
ORIGINAL_RELEASE = native.release


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    # The requested cleanup saves the exact original source files under
    # deprecated/code. Verify that frozen evidence rather than treating an
    # import-only reorganization as a new statistical specification.
    if (RUN / "protocol.json").exists():
        from .source_paths import resolve_saved_source
        protocol = read(RUN / "protocol.json")
        for path, expected in protocol["original_source_sha256"].items():
            resolve_saved_source(path, expected)
        for filename in ["selections_frozen.json", "stopping_decision.json"]:
            assert (RUN / filename).read_bytes() == (ORIGINAL / filename).read_bytes()
        return
    for folder in ["fits", "cells", "tables"]:
        (RUN / folder).mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), SIM / "groupsort_full/run.py",
               SIM / "groupsort_full/model.py", SIM / "groupsort_pilot/model.py",
               ORIGINAL / "selections_frozen.json", ORIGINAL / "stopping_decision.json",
               REVISION / "selections_frozen.json"]
    protocol = dict(
        scope="Observed Housing and NHANES, m=20n, 30 replications",
        changed_groups=[[o, n] for o in [0, 1] for n in [500, 2000]],
        changed_cases=120, folds=5, starts=2,
        analysis="Unmodified groupsort_full.run.evaluate and groupsort_full.model.fit; replace only the release reader and output folder.",
        selection="Reuse existing frozen GroupSort choices and stopping decisions. No retuning.",
        unchanged="Housing and NHANES n=8000 GroupSort estimates are reused.",
        uncertainty="Leave-one-replication-out jackknife coefficient MCSE, as specified in the supplied working draft.",
        original_source_sha256={str(p): sha(p) for p in sources})
    file = RUN / "protocol.json"
    if file.exists():
        assert read(file) == protocol, "Current-run protocol or source changed"
    else:
        atomic_json(file, protocol)
    for filename in ["selections_frozen.json", "stopping_decision.json"]:
        source = ORIGINAL / filename
        dest = RUN / filename
        if dest.exists():
            assert dest.read_bytes() == source.read_bytes()
        else:
            dest.write_bytes(source.read_bytes())


def replacement_release(args):
    dataset, outcome, n, rep = args
    assert dataset == "nhanes" and n in [500, 2000]
    m = 20 * n
    folder = REVISION / "nhanes_cases" / f"observed_{outcome}_n{n}_r{rep}"
    updated = read(folder / f"m{m}.json")
    model_path = folder / "joint.joblib"
    assert sha(model_path) == updated["model_sha256"]
    generator = joblib.load(model_path)
    matrix = generator.generate(m, updated["release_seed"])
    assert native.digest(matrix) == updated["release_sha256"], "Replacement release mismatch"
    assert updated["fold_seed"] == seed(311, rep, n, m)
    old = dict(target_beta=updated["target_beta"],
               estimate=updated["estimates"]["constrained_nn"],
               baseline={**{k: updated["estimates"][k] for k in ["ordinary", "conditional", "calibrated"]},
                         "constrained": updated["estimates"]["constrained_spline"]})
    return matrix, old, updated["fold_seed"], ["bmi", "waist", "hdl" if outcome == 0 else "sbp"], str(model_path), sha(model_path)


def initialize():
    native.initialize("cpu")
    native.RUN = RUN
    native.release = replacement_release


def evaluate(args):
    return native.evaluate(args)


def replay():
    """Replay an existing CPU GroupSort fit before computing new coefficients."""
    native.initialize("cpu")
    args = ("nhanes", 0, 2000, 0)
    matrix, old, fold_seed, targets, *_ = ORIGINAL_RELEASE(args)
    a, b = next(KFold(5, shuffle=True, random_state=fold_seed).split(matrix))
    name = native.case_name(args) + "_f0_t2_s0"
    saved = read(ORIGINAL / "fits" / f"{name}.json")
    assert saved["device"] == "cpu"
    choice = read(ORIGINAL / "selections_frozen.json")["choices"]["hdl"]
    stopping = read(ORIGINAL / "stopping_decision.json")["decisions"]["hdl"]["enabled"]
    net, diag = native.fit(matrix[a, 3:], matrix[a, 2], choice["config"],
                           seed(2820, fold_seed, 0, 2, 0), choice["frozen_updates"],
                           device="cpu", automatic=stopping)
    predicted = native.predict(net, matrix[b, 3:])
    expected = np.load(ORIGINAL / "fits" / f"{name}.npz")
    np.testing.assert_array_equal(b, expected["indices"])
    np.testing.assert_array_equal(predicted, expected["predictions"])
    for key in ["training_mse", "selected_update", "executed_updates", "row_norms", "certified_lipschitz"]:
        assert diag[key] == saved["diagnostics"][key], key
    for outcome in [0, 1]:
        for n in [500, 2000]:
            release, _, _, _, _, _ = replacement_release(("nhanes", outcome, n, 0))
            assert len(release) == 20 * n
    result = dict(status="passed", original_cpu_fit=name,
                  exact_original_predictions=True, exact_original_constraints_and_stopping=True,
                  updated_release_hash_crosschecks=4)
    atomic_json(RUN / "replay_checks.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.replay:
        replay()
    else:
        from .cpu_pool import main as cooperative_main
        cooperative_main()


if __name__ == "__main__":
    main()
