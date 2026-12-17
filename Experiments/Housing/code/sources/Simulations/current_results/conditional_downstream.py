"""Regenerate and analyze revised Remedy 1 releases at n, 5n and 20n."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from . import conditional_retune as run
from . import conditional_memorization as diag
from Simulations.nhanes_design import context as nc
from Simulations.nhanes_design.models import oof_means, coefficient
from Simulations.real_data.data import TabularSample
from Simulations.real_data.nuisance import cross_fitted_nuisance_predictions, PRIMARY_NUISANCE_SETTINGS


def task_name(t):
    g,n,rep,m = t
    return f'{run.key(g,n,rep)}_m{m}'


def evaluate(task):
    g,n,rep,m = task
    path = run.RUN/'cells'/f'{task_name(task)}.json'
    if path.exists(): return run.read(path)
    started = time.time()
    dataset,outcome = run.GROUPS[g]
    model = run.RUN/'models'/run.key(g,n,rep)/'conditional.joblib'
    generator = joblib.load(model)
    if dataset == 'housing':
        context = torch.load(diag.OLD/f'remedy1_ar_full/contexts/observed_n{n}_rep{rep}.pt',map_location='cpu',weights_only=False)
        spec = next(s for s in context['release_specs'] if s['m']==m)
        release_seed,analysis_seed = spec['release_seed'],spec['analysis_seed']
        target = [float(context['beta_hat_real'])]
        np.testing.assert_array_equal(context['real'].matrix_xy_z(),diag.arrays(dataset,outcome,n,rep)[0])
    else:
        release_seed,analysis_seed = nc.seed(310,rep,n,m,int(outcome=='sbp')),nc.seed(311,rep,n,m)
        context = joblib.load(nc.RUN/f'cases/observed_{int(outcome=="sbp")}_n{n}_r{rep}/context.joblib')
        target = context['beta_real'].tolist()
    release = diag.draw(generator,dataset,m,release_seed)
    if dataset == 'housing':
        sample = TabularSample.from_matrix_xy_z(release)
        px,py = cross_fitted_nuisance_predictions(sample,learner='hist_gradient_boosting',settings=PRIMARY_NUISANCE_SETTINGS,
                                                  fold_seed=analysis_seed,learner_seed=analysis_seed,folds=5)
        prediction = np.column_stack((px,py))
        rx,ry = sample.x-px,sample.y-py
        estimate = [float((rx@ry)/(rx@rx))]
        checks = dict(residual_predictor_variance=float((rx@rx)/m))
    else:
        original_selection = run.read(nc.RUN/f'selection/observed_{int(outcome=="sbp")}.json')
        prediction = oof_means(release,original_selection['means'],analysis_seed)[0]
        beta,checks = coefficient(release,None,analysis_seed,prediction=prediction)
        estimate = beta.tolist()
    assert np.isfinite(estimate).all()
    path.parent.mkdir(parents=True,exist_ok=True)
    saved = path.with_suffix('.npz')
    np.savez_compressed(saved,matrix=release,predictions=prediction)
    record = dict(dataset=dataset,outcome=0 if dataset=='housing' else int(outcome=='sbp'),g=g,n=n,replication=rep,m=m,
        estimate=estimate,target_beta=target,method='conditional',
        mean_squared_coordinate_error=float(np.mean((np.asarray(estimate)-target)**2)),
        release_seed=release_seed,analysis_seed=analysis_seed,model_source=str(model),model_sha256=run.sha(model),
        selection_sha256=run.sha(run.RUN/'selections_frozen.json'),
        release_sha256=diag.fingerprint(release),samples_sha256=run.sha(saved),
        downstream_settings='Original five-fold HGB nuisance regressions, unchanged settings and seeds',
        diagnostics=checks,seconds=time.time()-started)
    nc.atomic_json(path,record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=['pilot','run'])
    p.add_argument('--workers',type=int,default=10)
    args = p.parse_args()
    run.initialize()
    assert (run.RUN/'selections_frozen.json').exists()
    if args.command == 'pilot':
        print(json.dumps(evaluate((0,500,0,10000))),flush=True)
    else:
        tasks = [(g,n,r,k*n) for g,n in run.group_tasks() for r in range(30) for k in (1,5,20)]
        run.batch(3,tasks,evaluate,args.workers,lambda t:run.RUN/'cells'/f'{task_name(t)}.json')
        nc.atomic_json(run.RUN/'downstream_complete.json',dict(cells=540,release_sizes='n,5n,20n',paired_real_targets=True))


if __name__ == '__main__': main()
