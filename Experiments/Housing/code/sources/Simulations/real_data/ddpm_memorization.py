"""Evaluate saved housing DDPMs on training records and untouched test records.

No fitting, checkpoint selection, or changes to publication outputs. The metric is
epsilon MSE, not likelihood or a test of literal duplication of generated rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from .data import TabularSample, draw_training_sample, load_california_housing_split

BASE = 2026112107  # New diagnostic namespace, separate from fitting/fidelity seeds.
BANDS = {"all": (0, 200), "t000_019": (0, 20), "t020_049": (20, 50),
         "t050_099": (50, 100), "t100_199": (100, 200)}


def fingerprint(matrix):
    return hashlib.sha256(np.asarray(matrix, dtype=np.float64).tobytes()).hexdigest()


def assert_disjoint(train, test):
    # Check whole records; repeated Z in the semisynthetic population is allowed.
    rows = {tuple(row) for row in train}
    if any(tuple(row) in rows for row in test):
        raise ValueError("training and test sets share complete records")


@torch.no_grad()
def epsilon_losses(model, matrix, location, scale, alpha_bars, *, draws, seed,
                   batch_size=4096, steps=None):
    """Return [noise draw, timestep, record] MSE, averaged over five coordinates.

    Every record gets every selected timestep. Fresh Gaussian noise is drawn for
    each evaluation; only the saved TRAINING transformation is applied to test.
    A private RNG leaves training/global random streams untouched.
    """
    device = alpha_bars.device
    data = torch.as_tensor((matrix - location) / scale, dtype=torch.float32, device=device)
    if steps is None:
        steps = np.arange(len(alpha_bars))
    steps = np.asarray(steps, dtype=int)
    rng = torch.Generator(device=device).manual_seed(seed)
    losses = np.empty((draws, len(steps), len(data)), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        # Flatten timestep x record to avoid thousands of small GPU calls.
        for draw in range(draws):
            output = losses[draw].reshape(-1)
            for start in range(0, len(steps) * len(data), batch_size):
                flat = torch.arange(start, min(start + batch_size, len(output)), device=device)
                timestep = torch.as_tensor(steps, device=device)[flat // len(data)]
                clean = data[flat % len(data)]
                noise = torch.randn(clean.shape, generator=rng, device=device)
                alpha = alpha_bars[timestep, None]
                noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
                loss = ((model(noisy, timestep) - noise) ** 2).mean(1)
                output[start:start + len(flat)] = loss.cpu().numpy()
    finally:
        model.train(was_training)
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite diagnostic loss")
    return losses


def summarize(train, test, selection):
    a = train[:, selection, :].astype(np.float64)
    b = test[:, selection, :].astype(np.float64)
    train_rows, test_rows = a.mean((0, 1)), b.mean((0, 1))
    train_mean, test_mean = float(train_rows.mean()), float(test_rows.mean())
    draw_gaps = b.mean((1, 2)) - a.mean((1, 2))
    return dict(train_loss=train_mean, test_loss=test_mean,
                gap_test_minus_train=test_mean - train_mean,
                relative_gap=(test_mean - train_mean) / train_mean,
                # Descriptive row variability conditional on this fitted model.
                # Not a confidence interval over fitted training samples.
                row_se_gap=float(np.sqrt(train_rows.var(ddof=1) / len(train_rows)
                                         + test_rows.var(ddof=1) / len(test_rows))),
                noise_mc_se_gap=float(draw_gaps.std(ddof=1) / np.sqrt(len(draw_gaps))),
                noise_draw_gaps=draw_gaps.tolist())


def load_case(experiment, n, rep, test_size, device):
    test_seed = k._seed(BASE, 1 if experiment == 'housing' else 2, n, rep, 1)
    if experiment == 'housing':
        model_file = k.RESULTS_DIRECTORY / 'within_sample_ddpm_models' / f'n{n}_rep{rep}.pt'
        full = load_california_housing_split(save_artifacts=False).full
        train = draw_training_sample(full, n, np.random.default_rng(k._seed(k.BASE_SEED, n, rep, 1)))
        remaining = np.setdiff1d(full.row_indices, train.row_indices)
        if test_size > len(remaining):
            raise ValueError('test size exceeds unused housing records')
        indices = np.random.default_rng(test_seed).choice(remaining, test_size, replace=False)
        test = TabularSample(full.x[indices], full.y[indices], full.z[indices], indices)
        assert not np.intersect1d(train.row_indices, test.row_indices).size
        provenance = dict(source='housing records excluded from this model training sample',
                          train_indices=train.row_indices.tolist(), test_indices=indices.tolist())
    else:
        root = k.RESULTS_DIRECTORY / 'semisynthetic_ddpm_full'
        model_file = root / 'models' / f'n{n}_rep{rep}.pt'
        context = torch.load(root / 'contexts' / f'n{n}_rep{rep}.pt', weights_only=False, map_location='cpu')
        train = context.real
        pop = torch.load(root / 'population.pt', weights_only=False, map_location='cpu')
        reconstructed = pop.generate(max(s.NS), s.seed(rep, 20)).matrix_xy_z()[:n]
        np.testing.assert_array_equal(train.matrix_xy_z(), reconstructed)
        test = pop.generate(test_size, test_seed)
        provenance = dict(source='fresh independent draws from the saved frozen population',
                          population_sha256=hashlib.sha256((root / 'population.pt').read_bytes()).hexdigest())
    state = torch.load(model_file, weights_only=False, map_location=device)
    generator = state['generator']
    generator.settings = replace(generator.settings, device=device)
    a, b = train.matrix_xy_z(), test.matrix_xy_z()
    np.testing.assert_allclose(generator.location, a.mean(0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(generator.scale, a.std(0), rtol=0, atol=1e-12)
    if experiment != 'housing':
        assert_disjoint(a, b)
    # Housing rows are identified by source row IDs, checked above. Distinct
    # source rows can have identical values and remain valid held-out records.
    train_values = {tuple(row) for row in a}
    provenance['test_records_matching_training_values'] = sum(tuple(row) in train_values for row in b)
    provenance.update(test_seed=test_seed, train_sha256=fingerprint(a), test_sha256=fingerprint(b),
                      model_path=str(model_file), model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                      optimization_updates=len(generator.training_losses),
                      stopping='fixed update budget; no early stopping or validation selection')
    return generator, a, b, provenance


def write_csv(file, rows):
    with file.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+', choices=['housing', 'semisynthetic'], default=['housing', 'semisynthetic'])
    parser.add_argument('--ns', nargs='+', type=int, default=[500, 2000, 8000])
    parser.add_argument('--reps', nargs='+', type=int, default=[0])
    parser.add_argument('--test-size', type=int, default=4096)
    parser.add_argument('--draws', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=k.RESULTS_DIRECTORY / 'ddpm_memorization_pilot')
    args = parser.parse_args()
    if args.draws < 2 or args.test_size < 2 or args.batch_size < 1 or any(n < 2 for n in args.ns):
        parser.error('need at least two noise draws, two records per split, and positive batch size')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(1)
    started = time.perf_counter()
    rows, timestep_rows, manifests = [], [], []
    config = dict(vars(args), output=str(args.output), torch_version=torch.__version__,
                  metric='mean squared epsilon prediction error over five coordinates; uniform mean over all 200 timesteps',
                  interpretation='positive test-minus-train gap indicates denoising overfitting; does not establish literal sample copying; small gap does not rule out memorization',
                  uncertainty='noise_mc_se_gap is noise integration error conditional on fixed records/model; row_se_gap is descriptive, not inference across fitted models',
                  test_use='evaluation only; never training, early stopping, or checkpoint/configuration selection')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    with threadpool_limits(limits=1):
        for experiment in args.experiments:
            for n in args.ns:
                for rep in args.reps:
                    generator, a, b, provenance = load_case(experiment, n, rep, args.test_size, args.device)
                    identity = dict(experiment=experiment, n=n, replication=rep)
                    values = []
                    for split, matrix in enumerate((a, b)):
                        seed = k._seed(BASE, n, rep, 10 + split)
                        provenance[f'noise_seed_{split}'] = seed
                        values.append(epsilon_losses(generator.model, matrix, generator.location, generator.scale,
                                                     generator.alpha_bars, draws=args.draws, seed=seed, batch_size=args.batch_size))
                    for band, (lo, hi) in BANDS.items():
                        rows.append(dict(**identity, band=band, train_records=len(a), test_records=len(b),
                                         **summarize(*values, slice(lo, hi))))
                    for step in range(len(generator.alpha_bars)):
                        timestep_rows.append(dict(**identity, timestep=step, **summarize(*values, slice(step, step + 1))))
                    manifests.append(dict(**identity, **provenance))
                    write_csv(args.output / 'summary.csv', rows)
                    write_csv(args.output / 'timesteps.csv', timestep_rows)
                    (args.output / 'manifest.json').write_text(json.dumps(manifests, indent=2))
                    print(json.dumps(dict(**identity, **summarize(*values, slice(None)))), flush=True)
    (args.output / 'complete.json').write_text(json.dumps(dict(cases=len(manifests), wall_seconds=time.perf_counter() - started), indent=2))


if __name__ == '__main__':
    main()
