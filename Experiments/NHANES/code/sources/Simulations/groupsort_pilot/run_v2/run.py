"""Prediction-only extension: step size, AdamW decay, and bracketing L bounds."""
import concurrent.futures as cf
import json
from pathlib import Path
import shutil
import time
import numpy as np

from Simulations.groupsort_pilot import run as original
from Simulations.groupsort_pilot.run_v1.finish import normalize
from Simulations.nhanes_design.context import atomic_json, seed
from .model import fit

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'run_v1'
RUN = ROOT / 'results'
TARGETS = original.TARGETS
PREVIOUS = original.read(BASE / 'selections_frozen.json')['choices']
GRID = []
CANDIDATES = {}
for dataset, _, target in TARGETS:
    architecture = PREVIOUS[target]['config']
    candidates = []
    for L in ([16., 64., 256.] if dataset == 'housing' else [1., 4., 16.]):
        for lr in [.0003, .001, .003]:
            for decay in [0., 1e-6, 1e-4, .01]:
                config = dict(depth=architecture['depth'], width=architecture['width'],
                              L=L, lr=lr, weight_decay=decay, batch_size=512)
                if config not in GRID:
                    GRID.append(config)
                candidates.append(GRID.index(config))
    CANDIDATES[target] = candidates


def initialize():
    original.RUN = RUN
    original.GRID = GRID
    original.fit = fit
    original.initialize()


def prepare():
    for sub in ['development', 'screen', 'finalists', 'evaluation_fits', 'releases', 'cells', 'models']:
        (RUN / sub).mkdir(parents=True, exist_ok=True)
    for folder, pattern in [('development', '*.npz'), ('releases', '*.npy'), ('releases', '*.json')]:
        for source in (BASE / folder).glob(pattern):
            destination = RUN / folder / source.name
            if destination.exists():
                assert original.sha(destination) == original.sha(source)
            else:
                shutil.copy2(source, destination)
    shutil.copy2(BASE / 'benchmark.json', RUN / 'benchmark.json')
    files = list(ROOT.glob('*.py')) + list(ROOT.parent.glob('*.py'))
    files += [BASE / 'protocol.json', BASE / 'selections_frozen.json', BASE / 'audit.py', BASE / 'finish.py']
    files += sorted((RUN / 'development').glob('*.npz'))
    protocol = dict(pilot=True, purpose='Add weight decay and vary step size; all selection by held-out real-development prediction MSE.',
                    candidate_grid=GRID, candidates_by_target=CANDIDATES,
                    architectures='Fix each target to its v1 selected architecture; isolate optimizer settings and L. No dropout.',
                    learning_rates=[.0003,.001,.003], weight_decay=[0.,1e-6,1e-4,.01],
                    L_housing=[16.,64.,256.], L_nhanes=[1.,4.,16.],
                    optimizer='AdamW, decay applied to all trainable parameters; hard row-norm and bias constraints projected after every update.',
                    screen_updates=1000, finalist_updates=12000,
                    promotion='Top3 overall plus best zero-decay and best positive-decay configurations per target; deduplicate; score by mean validation MSE across two starts.',
                    splits='Reuse v1 2400 fitting/600 stopping/1000 validation real reserves exactly.',
                    evaluation='Same six paired cells and160 final restart fits as v1. Starts/checkpoints selected by training MSE only.',
                    frozen_updates='Median selected inner-stopping update across two finalist starts, minimum1000.',
                    release_reuse='Copy verified v1 raw sample caches; no sample generation, generator training, or changes to original results.',
                    limitations='Pilot search, architecture fixed. Positive decay is a numerical fitting heuristic; no global empirical least-squares gap is certified. Validation scores are tuning scores.',
                    source_sha256={str(p):original.sha(p) for p in files})
    path = RUN / 'protocol.json'
    if path.exists():
        assert original.read(path) == protocol, 'Extension sources changed after freezing'
    else:
        atomic_json(path, protocol)


def tune(args):
    stage, target, candidate, start, device = args
    path = RUN / stage / f'{target}_c{candidate}_s{start}.json'
    if path.exists():
        return original.read(path)
    z, y, sz, sy, vz, vy = original.target_data(target)
    net, diag = fit(z, y, GRID[candidate], seed(2810, start),
                    1000 if stage == 'screen' else 12000, device=device, stop=(sz, sy))
    row = dict(target=target, candidate=candidate, start=start, config=GRID[candidate],
               validation_mse=float(np.mean((original.predict(net, vz)-vy)**2)),
               constant_validation_mse=float(np.mean((np.mean(y)-vy)**2)), diagnostics=diag)
    atomic_json(path, row)
    return row


def freeze(rows):
    choices = {}
    for _, _, target in TARGETS:
        rr = [r for r in rows if r['target'] == target]
        candidates = sorted({r['candidate'] for r in rr})
        scored = [(float(np.mean([r['validation_mse'] for r in rr if r['candidate'] == c])), c) for c in candidates]
        score, chosen = min(scored)
        selected = [r for r in rr if r['candidate'] == chosen]
        counts = [r['diagnostics']['selected_update'] for r in selected]
        choices[target] = dict(candidate=chosen, config=GRID[chosen], frozen_updates=max(1000,int(np.median(counts))),
                               validation_mse=score, constant_validation_mse=selected[0]['constant_validation_mse'],
                               finalist_selected_updates=counts, finalist_validation_mse=[r['validation_mse'] for r in selected],
                               at_budget_boundary=any(u==12000 for u in counts),
                               prior_validation_mse=PREVIOUS[target]['validation_mse'],
                               all_finalists=[dict(candidate=c,validation_mse=s,config=GRID[c]) for s,c in sorted(scored)])
    record = dict(choices=choices, coefficient_results_used=False, frozen_before_coefficient_evaluation=True,
                  protocol_sha256=original.sha(RUN/'protocol.json'), frozen_unix=time.time())
    atomic_json(RUN/'selections_frozen.json', record)
    return record


def main():
    initialize()
    prepare()
    started = time.time()
    try:
        with cf.ProcessPoolExecutor(max_workers=12, initializer=initialize) as pool:
            tasks = [('screen',t[2],c,0,'cpu') for t in TARGETS for c in CANDIDATES[t[2]]]
            screen = original.execute(pool,tune,tasks,'prediction_screen','cpu_12')
            promotions = {}
            for _, _, target in TARGETS:
                rr = sorted([r for r in screen if r['target']==target],key=lambda r:(r['validation_mse'],r['candidate']))
                chosen = [r['candidate'] for r in rr[:3]]
                for positive in [False,True]:
                    chosen.append(next(r['candidate'] for r in rr if (r['config']['weight_decay']>0)==positive))
                promotions[target] = list(dict.fromkeys(chosen))
            atomic_json(RUN/'promotions.json',promotions)
            tasks = [('finalists',t[2],c,s,'cpu') for t in TARGETS for c in promotions[t[2]] for s in [0,1]]
            finalists = original.execute(pool,tune,tasks,'prediction_finalists','cpu_12')
            if not (RUN/'selections_frozen.json').exists():
                freeze(finalists)
            else:
                assert original.read(RUN/'selections_frozen.json')['protocol_sha256']==original.sha(RUN/'protocol.json')
            releases = [original.read(p) for p in sorted((RUN/'releases').glob('*.json'))]
            assert len(releases)==6
            tasks = [(r['name'],f,t,s,'cpu') for r in releases for f in range(5) for t in range(r['targets']) for s in [0,1]]
            original.execute(pool,original.evaluation_job,tasks,'cross_fitted_evaluation','cpu_12')
            original.report(normalize(releases))
        original.status('complete',cells=6,elapsed_seconds=time.time()-started)
        # Import after binding original.RUN, so the existing independent audit
        # reads this extension's results while preserving its separate outputs.
        from Simulations.groupsort_pilot.run_v1.audit import main as audit
        audit()
    except BaseException as error:
        original.status('failed',error=repr(error),elapsed_seconds=time.time()-started)
        raise


if __name__=='__main__':
    main()
