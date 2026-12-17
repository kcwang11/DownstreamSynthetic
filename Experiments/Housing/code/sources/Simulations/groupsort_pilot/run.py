"""Prediction-tuned, paired GroupSort pilot and CPU/GPU throughput comparison."""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import psutil
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from Simulations.nhanes_design.context import atomic_json, seed, development
from Simulations.real_data.data import load_california_housing_split
from .model import B, Network, GroupSort, certificate, fit, predict

ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent
RUN = ROOT / 'run_v1'
H = SIM / 'real_data/results'
N = SIM / 'nhanes_design/run_v1'
TARGETS = [('housing', 0, 'income'), ('housing', 1, 'house_value'),
           ('nhanes', 0, 'bmi'), ('nhanes', 1, 'waist'),
           ('nhanes', 2, 'hdl'), ('nhanes', 3, 'sbp')]
GRID = [dict(depth=d, width=w, L=l, lr=.003, batch_size=512)
        for d in [2, 4] for w in [32, 64] for l in [4., 16., 64.]]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def initialize():
    global LIMITS
    LIMITS = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def status(stage, **extra):
    atomic_json(RUN / 'status.json', dict(stage=stage, pid=os.getpid(), updated_unix=time.time(), **extra))


def warm(_):
    return os.getpid()


def target_data(name):
    data = np.load(RUN / 'development' / f'{name}.npz')
    return tuple(data[k] for k in ['fit_z', 'fit_y', 'stop_z', 'stop_y', 'valid_z', 'valid_y'])


def prepare():
    for sub in ['development', 'screen', 'finalists', 'evaluation_fits', 'releases', 'cells', 'models']:
        (RUN / sub).mkdir(parents=True, exist_ok=True)
    reserve_file = H / 'nn_remedy_v2_corrected/protocol.json'
    reserve = read(reserve_file)['reserve_by_replication']['rep0']
    full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    order = np.random.default_rng(seed(1400, 0)).permutation(reserve)
    housing = (full[order[:3000]], full[order[3000:]])
    dev_sources = [reserve_file, SIM / 'nhanes_design/cohort.npz', SIM / 'nhanes_design/context.py',
                   SIM / 'real_data/data.py']
    for dataset, target, name in TARGETS:
        path = RUN / 'development' / f'{name}.npz'
        if path.exists():
            continue
        if dataset == 'housing':
            outer, valid = housing
            z_start, column = 2, target
        else:
            outcome = 1 if name == 'sbp' else 0
            outer, valid = development('observed', outcome, 0)
            z_start, column = 3, (2 if name in ['hdl', 'sbp'] else target)
        assert np.max(np.abs(outer[:, column])) <= B and np.max(np.abs(valid[:, column])) <= B
        assert np.all((outer[:, z_start:] >= 0) & (outer[:, z_start:] <= 1))
        np.savez(path, fit_z=outer[:2400, z_start:], fit_y=outer[:2400, column],
                 stop_z=outer[2400:, z_start:], stop_y=outer[2400:, column],
                 valid_z=valid[:, z_start:], valid_y=valid[:, column])
    protocol = dict(pilot=True, datasets=['housing', 'nhanes_hdl', 'nhanes_sbp'],
                    n=[500, 8000], replications=[0], m_multiplier=20, outer_folds=5,
                    tuning_targets=[t[2] for t in TARGETS], candidate_grid=GRID,
                    screen_updates=1000, promoted_per_target=3, finalist_updates=6000,
                    finalist_seeds=[0, 1], evaluation_seeds=[0, 1],
                    fitting='Unpenalized empirical squared loss, projected Adam; restore minimum inner-stopping loss in development and minimum training loss in evaluation. No held-out cross-fit outcome enters fitting.',
                    tuning='Existing real development reserves only:2400 fit/600 stopping/1000 validation. Rank by outer validation prediction MSE; freeze one config per target before any coefficient evaluation. BMI/waist choices shared across outcomes.',
                    evaluation='n500 and8000, replicate0, original m20n releases/folds/real-data coefficient targets; choose restart per fold/target by training loss only.',
                    input_transform='clip Z coordinatewise to [0,1] inside regression; record rates. Fixed 1-Lipschitz extension; source matrices unchanged.',
                    B=B, output_bound=2 * B,
                    construction='Pairwise GroupSort. First row Euclidean norm<=1; all later row L1 norms<=1 including output. Output=L*network followed by clipping. Bias cap K=max(depth,width/2,2).',
                    class_scope='Finite members of the corollary class; no claim that the numerical optimizer certifies a vanishing global gap or that observed-population Lipschitz assumptions are verified.',
                    source_sha256={str(p): sha(p) for p in list(ROOT.glob('*.py')) + dev_sources})
    if (RUN / 'protocol.json').exists():
        assert read(RUN / 'protocol.json') == protocol, 'Pilot specification changed; use a new version.'
    else:
        atomic_json(RUN / 'protocol.json', protocol)


def preflight():
    config = dict(depth=3, width=16, L=4., lr=.003, batch_size=64)
    net = Network(3, config, 71)
    x = torch.tensor([[3., -1., 4., 2.], [1., 1., -2., 5.]])
    expected = torch.tensor([[-1., 3., 2., 4.], [1., 1., -2., 5.]])
    assert torch.equal(GroupSort()(x), expected)
    with torch.no_grad():
        for layer in net.layers:
            layer.weight.mul_(50)
            layer.bias.fill_(100)
    net.project()
    cert = certificate(net)
    rng = np.random.default_rng(711)
    z = rng.uniform(-.5, 1.5, (1000, 3))
    a, b = z[:500], z[500:]
    lhs = np.abs(predict(net, a) - predict(net, b))
    rhs = config['L'] * np.linalg.norm(a - b, axis=1)
    assert np.all(lhs <= rhs + 2e-5)
    # Check actual nonconstant fits, not only saturated projected parameters.
    z = rng.uniform(0, 1, (640, 3))
    y = 1.5 * (z[:, 0] - .5) - .6 * z[:, 1]
    fitted, diag = fit(z[:512], y[:512], config, 719, 1000, stop=(z[512:], y[512:]))
    assert diag['training_mse'] < .25 * float(np.var(y[:512])), diag
    p_cpu = predict(fitted, z)
    gpu_difference = None
    if torch.cuda.is_available():
        p_gpu = predict(fitted.to('cuda'), z)
        gpu_difference = float(np.max(np.abs(p_cpu - p_gpu)))
        assert gpu_difference < 2e-5
        certificate(fitted)
    record = dict(status='passed', pair_sort_exact=True, deliberately_violating_parameters_repaired=True,
                  clipping_and_lipschitz_checks=True, synthetic_linear_learning=diag,
                  cpu_gpu_prediction_max_difference=gpu_difference, certificate=cert)
    atomic_json(RUN / 'preflight.json', record)


def benchmark_job(args):
    task, device = args
    z, y, *_ = target_data('bmi')
    size = 8000 if task % 2 == 0 else 128000
    ix = np.arange(size) % len(y)
    config = dict(depth=2 if task % 3 else 4, width=32 if task % 3 else 64,
                  L=16., lr=.003, batch_size=512)
    net, diag = fit(z[ix], y[ix], config, seed(2801, task), 400, device=device, check_every=400)
    del net
    return dict(task=task, n=size, config=config, seconds=diag['seconds'],
                training_mse=diag['training_mse'], constraints_passed=True)


def benchmark(pool):
    path = RUN / 'benchmark.json'
    if path.exists():
        return read(path)
    results = {}
    for name, device in [('cpu_1', 'cpu'), ('cpu_12', 'cpu'), ('gpu_1', 'cuda')]:
        if device == 'cuda' and not torch.cuda.is_available():
            continue
        status('benchmark', backend=name)
        # Untimed warm-up includes a full optimizer step and CUDA initialization.
        benchmark_job((99, device))
        started = time.perf_counter()
        if name == 'cpu_12':
            rows = list(pool.map(benchmark_job, [(t, 'cpu') for t in range(12)]))
        else:
            rows = [benchmark_job((t, device)) for t in range(12)]
        results[name] = dict(wall_seconds=time.perf_counter() - started, fits=12, rows=rows)
    selected = min(['cpu_12'] + (['gpu_1'] if 'gpu_1' in results else []), key=lambda k: results[k]['wall_seconds'])
    result = dict(selected=selected, results=results, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  physical_cpus=psutil.cpu_count(logical=False), logical_cpus=psutil.cpu_count(),
                  comparison='Identical12 tasks,400 updates, batch512;8k and128k observations;small2x32 andlarge4x64 models. Data transfer, projections and start/end training-loss evaluation included. Process/CUDA startup excluded after explicit warmup. GPU uses sequential fits, not a vectorized ensemble.')
    atomic_json(path, result)
    return result


def tuning_job(args):
    stage, target, candidate, start, device = args
    path = RUN / stage / f'{target}_c{candidate}_s{start}.json'
    if path.exists():
        return read(path)
    z, y, sz, sy, vz, vy = target_data(target)
    updates = 1000 if stage == 'screen' else 6000
    net, diag = fit(z, y, GRID[candidate], seed(2810, start), updates, device=device, stop=(sz, sy))
    row = dict(target=target, candidate=candidate, start=start, config=GRID[candidate],
               validation_mse=float(np.mean((predict(net, vz) - vy) ** 2)),
               constant_validation_mse=float(np.mean((np.mean(y) - vy) ** 2)), diagnostics=diag)
    atomic_json(path, row)
    return row


def execute(pool, function, tasks, stage, backend):
    status(stage, completed=0, total=len(tasks), backend=backend)
    if backend == 'gpu_1':
        rows = []
        for j, task in enumerate(tasks):
            rows.append(function(task))
            status(stage, completed=j + 1, total=len(tasks), backend=backend)
        return rows
    futures = {pool.submit(function, task): task for task in tasks}
    rows = []
    for future in cf.as_completed(futures):
        rows.append(future.result())
        status(stage, completed=len(rows), total=len(tasks), backend=backend)
    return rows


def freeze(screen, finalists):
    choices = {}
    for _, _, target in TARGETS:
        candidates = sorted({r['candidate'] for r in finalists if r['target'] == target})
        scores = [(np.mean([r['validation_mse'] for r in finalists if r['target'] == target and r['candidate'] == c]), c) for c in candidates]
        score, chosen = min(scores)
        records = [r for r in finalists if r['target'] == target and r['candidate'] == chosen]
        count = max(1000, int(np.median([r['diagnostics']['selected_update'] for r in records])))
        choices[target] = dict(candidate=chosen, config=GRID[chosen], frozen_updates=count,
                               validation_mse=float(score), constant_validation_mse=records[0]['constant_validation_mse'],
                               finalist_validation_mse=[r['validation_mse'] for r in records],
                               finalist_selected_updates=[r['diagnostics']['selected_update'] for r in records],
                               at_budget_boundary=any(r['diagnostics']['selected_update'] == 6000 for r in records))
    record = dict(choices=choices, coefficient_results_used=False, frozen_before_coefficient_evaluation=True,
                  protocol_sha256=sha(RUN / 'protocol.json'), frozen_unix=time.time())
    atomic_json(RUN / 'selections_frozen.json', record)
    return record


def release_name(dataset, outcome, n):
    return f'{dataset}_o{outcome}_n{n}_r0_m{20*n}'


def prepare_release(task):
    dataset, outcome, n = task
    name = release_name(*task)
    path = RUN / 'releases' / f'{name}.npy'
    metadata_path = path.with_suffix('.json')
    if path.exists() and metadata_path.exists():
        row = read(metadata_path)
        assert array_sha(np.load(path, mmap_mode='r')) == row['release_sha256']
        return row
    old_file = SIM / 'nn_frozen_extension/run_v1/cells' / f'{name}.json'
    old = read(old_file)
    if dataset == 'housing':
        release_file = H / 'nn_remedy_v1/releases' / f'observed_n{n}_r0_m{20*n}.npz'
        matrix = np.load(release_file)['matrix']
        source = H / 'paired_calibration_old_grid/cells' / f'observed_ddpm_n{n}_rep0_m{20*n}.json'
        fold_seed = int(read(source)['ordinary_analysis_seed'])
        source_files = [old_file, release_file, source]
        names, targets = ['income', 'house_value'], 2
    else:
        folder = N / 'cases' / f'observed_{outcome}_n{n}_r0'
        generator_file = folder / 'joint.joblib'
        generator = joblib.load(generator_file)
        matrix = generator.generate(20 * n, seed(310, 0, n, 20 * n, outcome))
        del generator
        fold_seed = seed(311, 0, n, 20 * n)
        source_files = [old_file, generator_file, folder / f'm{20*n}.json']
        names, targets = ['bmi', 'waist', 'hdl' if outcome == 0 else 'sbp'], 3
    assert array_sha(matrix) == old['release_sha256'], f'Original release mismatch: {name}'
    assert np.max(np.abs(matrix[:, :targets])) <= B, 'Response outside predeclared B'
    np.save(path, matrix)
    out_of_cube = (matrix[:, targets:] < 0) | (matrix[:, targets:] > 1)
    row = dict(name=name, dataset=dataset, outcome=outcome, n=n, m=20 * n, target_names=names,
               targets=targets, fold_seed=fold_seed, release_sha256=array_sha(matrix),
               original_release_hash_verified=True, target_beta=old['target_beta'],
               comparison_estimates=dict(old['baseline'], frozen_relu=old['estimate']),
               input_coordinates_clipped_fraction=float(np.mean(out_of_cube)),
               input_rows_clipped_fraction=float(np.mean(np.any(out_of_cube, axis=1))),
               input_min=matrix[:, targets:].min(0).tolist(), input_max=matrix[:, targets:].max(0).tolist(),
               response_max_abs=float(np.max(np.abs(matrix[:, :targets]))),
               source_sha256={str(p): sha(p) for p in source_files})
    atomic_json(metadata_path, row)
    return row


def evaluation_job(args):
    name, fold, target, start, device = args
    path = RUN / 'evaluation_fits' / f'{name}_f{fold}_t{target}_s{start}.json'
    if path.exists():
        return read(path)
    metadata = read(RUN / 'releases' / f'{name}.json')
    matrix = np.load(RUN / 'releases' / f'{name}.npy', mmap_mode='r')
    targets = metadata['targets']
    a, b = list(KFold(5, shuffle=True, random_state=metadata['fold_seed']).split(matrix))[fold]
    choice = read(RUN / 'selections_frozen.json')['choices'][metadata['target_names'][target]]
    net, diag = fit(matrix[a, targets:], matrix[a, target], choice['config'],
                    seed(2820, metadata['fold_seed'], fold, target, start), choice['frozen_updates'],
                    device=device, select_training=True)
    predicted = predict(net, matrix[b, targets:])
    prediction_path = path.with_suffix('.npz')
    np.savez(prediction_path, indices=b, predictions=predicted)
    model_file = RUN / 'models' / f'{path.stem}.pt'
    torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, config=choice['config'],
                    input_dimension=matrix.shape[1] - targets, seed=seed(2820, metadata['fold_seed'], fold, target, start)), model_file)
    row = dict(name=name, fold=fold, target=target, start=start, diagnostics=diag,
               heldout_prediction_mse=float(np.mean((predicted - matrix[b, target]) ** 2)),
               heldout_n=len(b), predictions_sha256=sha(prediction_path), model_sha256=sha(model_file),
               selection_sha256=sha(RUN / 'selections_frozen.json'))
    atomic_json(path, row)
    return row


def coefficient(matrix, prediction, targets):
    residual = matrix[:, :targets] - prediction
    x, y = residual[:, :-1], residual[:, -1]
    gram = x.T @ x / len(x)
    eigen = np.linalg.eigvalsh(gram)
    assert eigen[0] > 1e-9 and eigen[-1] / eigen[0] < 1e10
    return np.linalg.solve(gram, x.T @ y / len(x)), eigen


def report(releases):
    rows = []
    for meta in releases:
        name, targets = meta['name'], meta['targets']
        matrix = np.load(RUN / 'releases' / f'{name}.npy', mmap_mode='r')
        assert array_sha(matrix) == meta['release_sha256']
        predictions = [np.empty((len(matrix), targets)) for _ in range(3)]
        coverage = np.zeros((len(matrix), targets), dtype=np.int8)
        diagnostics = []
        for fold in range(5):
            for target in range(targets):
                records = [read(RUN / 'evaluation_fits' / f'{name}_f{fold}_t{target}_s{s}.json') for s in [0, 1]]
                chosen = min(records, key=lambda r: (r['diagnostics']['training_mse'], r['start']))
                for row in records:
                    path = RUN / 'evaluation_fits' / f'{name}_f{fold}_t{target}_s{row["start"]}.npz'
                    assert sha(path) == row['predictions_sha256']
                    p = np.load(path)
                    predictions[row['start']][p['indices'], target] = p['predictions']
                    if row['start'] == chosen['start']:
                        predictions[2][p['indices'], target] = p['predictions']
                        coverage[p['indices'], target] += 1
                diagnostics.append(dict(fold=fold, target=target, selected_start=chosen['start'],
                                        training_mse=[r['diagnostics']['training_mse'] for r in records],
                                        heldout_mse=[r['heldout_prediction_mse'] for r in records]))
        assert np.all(coverage == 1)
        beta, eigen = coefficient(matrix, predictions[2], targets)
        starts = [coefficient(matrix, p, targets)[0].tolist() for p in predictions[:2]]
        estimates = dict(meta['comparison_estimates'], groupsort=beta.tolist())
        target = np.asarray(meta['target_beta'])
        errors = {k: float(np.sqrt(np.mean((np.asarray(v) - target) ** 2))) for k, v in estimates.items()}
        row = dict(**meta, estimates=estimates, coefficient_rms_difference=errors,
                   restart_estimates=starts, restart_max_coordinate_difference=float(np.max(np.abs(np.subtract(*starts)))),
                   heldout_nuisance_mse=np.mean((predictions[2] - matrix[:, :targets]) ** 2, axis=0).tolist(),
                   gram_eigenvalues=eigen.tolist(), fit_diagnostics=diagnostics,
                   source_hashes_unchanged=all(sha(p) == h for p, h in meta['source_sha256'].items()))
        assert row['source_hashes_unchanged']
        atomic_json(RUN / 'cells' / f'{name}.json', row)
        rows.append(row)
    with (RUN / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['dataset', 'outcome', 'n', 'm', 'ordinary', 'frozen_relu', 'groupsort', 'restart_max_coordinate_difference']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in fields[:4]},
                             **{k: row['coefficient_rms_difference'][k] for k in fields[4:7]},
                             fields[7]: row[fields[7]]})
    frozen = read(RUN / 'selections_frozen.json')
    protocol = read(RUN / 'protocol.json')
    assert all(sha(p) == h for p, h in protocol['source_sha256'].items())
    atomic_json(RUN / 'report.json', dict(status='complete', cells=len(rows), fitted_restarts=sum(r['targets'] * 10 for r in releases),
                all_source_hashes_unchanged=True, all_release_hashes_verified=True, all_fitted_constraints_verified=True,
                coefficient_target_used_for_tuning=False, selections=frozen, benchmark=read(RUN / 'benchmark.json'),
                scope='Six paired observed-data cells, one replication. Descriptive pilot; not a replacement for30-replication tables.',
                interpretation='Agreement with original boosted-tree real-data estimate, not population coefficient accuracy. Finite numerical fits; global optimization gap and population assumptions not certified.'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--benchmark-only', action='store_true')
    options = parser.parse_args()
    initialize()
    prepare()
    started = time.time()
    try:
        preflight()
        if options.preflight_only:
            status('preflight_complete')
            return
        status('worker_warmup', workers=12)
        with cf.ProcessPoolExecutor(max_workers=12, initializer=initialize) as pool:
            warm_started = time.perf_counter()
            list(pool.map(warm, range(24)))
            atomic_json(RUN / 'resources.json', dict(workers=12, threads_per_worker=1,
                        worker_startup_seconds=time.perf_counter() - warm_started,
                        available_ram_bytes=psutil.virtual_memory().available))
            timing = benchmark(pool)
            if options.benchmark_only:
                status('benchmark_complete', selected=timing['selected'])
                return
            backend = timing['selected']
            device = 'cuda' if backend == 'gpu_1' else 'cpu'
            screen_tasks = [('screen', t[2], c, 0, device) for t in TARGETS for c in range(len(GRID))]
            screen = execute(pool, tuning_job, screen_tasks, 'prediction_screen', backend)
            promotions = {}
            for _, _, target in TARGETS:
                rr = sorted([r for r in screen if r['target'] == target], key=lambda r: (r['validation_mse'], r['candidate']))
                promotions[target] = [r['candidate'] for r in rr[:3]]
            atomic_json(RUN / 'promotions.json', promotions)
            final_tasks = [('finalists', t[2], c, s, device) for t in TARGETS for c in promotions[t[2]] for s in [0, 1]]
            finalists = execute(pool, tuning_job, final_tasks, 'prediction_finalists', backend)
            if not (RUN / 'selections_frozen.json').exists():
                freeze(screen, finalists)
            else:
                assert read(RUN / 'selections_frozen.json')['protocol_sha256'] == sha(RUN / 'protocol.json')
            release_tasks = [(d, o, n) for d, o in [('housing', 0), ('nhanes', 0), ('nhanes', 1)] for n in [500, 8000]]
            releases = execute(pool, prepare_release, release_tasks, 'original_release_replay', 'cpu_12')
            eval_tasks = [(r['name'], f, t, s, device) for r in releases for f in range(5) for t in range(r['targets']) for s in [0, 1]]
            execute(pool, evaluation_job, eval_tasks, 'cross_fitted_evaluation', backend)
            report(releases)
        status('complete', cells=6, elapsed_seconds=time.time() - started)
    except BaseException as error:
        status('failed', error=repr(error), elapsed_seconds=time.time() - started)
        raise


if __name__ == '__main__':
    main()
