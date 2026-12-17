"""Construction-only selection and saved-model refits for observed Remedy 1."""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from Simulations.nhanes_design import context as nc
from Simulations.nhanes_design.models import Conditional, Factor
from Simulations.real_data.conditional_mean_tuning import BoostedMeans
from Simulations.real_data.conditional_rough_benchmark import ConditionalAr
from Simulations.real_data.conditional_improvement_benchmark import ResidualPairGenerator
from Simulations.real_data.data import load_california_housing_split
from .conditional_networks import RegularizedMixture
from . import conditional_memorization as diagnostic

ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent
RUN = ROOT/'conditional_revision/run_v1'
GROUPS = diagnostic.GROUPS
CHECKPOINTS = [250, 500, 1000, 2000, 4000]
MEANS = [dict(name='original'),
         dict(name='regularized', max_iter=300, learning_rate=.03, max_leaf_nodes=7, min_samples_leaf=50, l2_regularization=10.),
         dict(name='smooth', max_iter=150, learning_rate=.03, max_leaf_nodes=3, min_samples_leaf=100, l2_regularization=10.),
         dict(name='strong', max_iter=100, learning_rate=.02, max_leaf_nodes=3, min_samples_leaf=100, l2_regularization=100.)]
DENSITIES = [dict(name='original_duration', dropout=0., minimum_scale=.025, weight_decay=1e-4),
             dict(name='dropout10', width=64, components=5, dropout=.1, minimum_scale=.05, weight_decay=.001),
             dict(name='dropout20', width=64, components=3, dropout=.2, minimum_scale=.1, weight_decay=.001),
             dict(name='small_dropout30', width=32, components=3, dropout=.3, minimum_scale=.1, weight_decay=.01),
             dict(name='single_gaussian', width=32, components=1, dropout=.2, minimum_scale=.1, weight_decay=.01),
             dict(name='small_scale20', width=32, components=3, dropout=.3, minimum_scale=.2, weight_decay=.01)]
STAGES = [('Mean-regression development', .12), ('Mixture-density development', .33),
          ('Final conditional-model refits', .20), ('Remedy 1 downstream analyses', .23),
          ('Final memorization diagnostics', .10), ('Tables and verification', .02)]


def seed(*parts):
    return int(np.random.SeedSequence([2026112217, *parts]).generate_state(1)[0] % (2**31-1))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def initialize():
    torch.set_num_threads(1)
    global LIMITS
    LIMITS = threadpool_limits(1)


def group_tasks():
    return [(g, n) for g in range(3) for n in [500, 2000]]


def key(g, n, rep):
    return f'g{g}_n{n}_r{rep}'


def stage_status(stage, completed, total, started, initial=0, state='running'):
    elapsed = time.time()-started
    rate = elapsed/(completed-initial) if completed > initial else None
    remaining = (total-completed)*rate if rate is not None else None
    before = sum(w for _, w in STAGES[:stage])
    weight = STAGES[stage][1]
    fraction = completed/max(total, 1)
    overall = before+weight*fraction
    # Overall ETA extrapolates remaining planned stage weights from this stage's
    # measured throughput. It is an estimate, not a promise about runtime.
    overall_eta = (1-overall)*total*rate/weight if rate is not None else None
    nc.atomic_json(RUN/'status.json', dict(state=state, stage=STAGES[stage][0], completed=completed, total=total,
        percent=100*fraction, eta_seconds=remaining, overall_percent=100*overall,
        overall_eta_seconds=overall_eta, elapsed_seconds=elapsed, updated_unix=time.time()))


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    before = RUN/'before'
    before.mkdir(exist_ok=True)
    paths = [ROOT/'run_v1/tables/main_results.csv', ROOT/'run_v1/tables/coefficient_raw.csv',
             ROOT/'run_v1/tables/housing_observed.tex', ROOT/'run_v1/tables/nhanes_observed.tex',
             ROOT/'run_v1/tables/memorization_observed.tex',
             ROOT/'run_v1/tables/conditional_memorization_observed.tex',
             ROOT/'run_v1/tables/conditional_memorization_summary.csv', SIM.parent/'current_working_draft.tex']
    for path in paths:
        target = before/path.name
        if not target.exists():
            shutil.copy2(path, target)
    full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    housing_ids = np.random.default_rng(seed(1)).choice(len(full), 4000, replace=False)
    data = nc.load_data()
    reserved = dict(housing_development_indices=housing_ids.tolist(),
                    nhanes_development_indices=data['construction'].tolist(),
                    housing_total_rows=len(full))
    spec = dict(scope='Observed Housing and NHANES HDL/SBP; conditional Remedy 1 only',
        changed_n=[500, 2000], unchanged_n=[8000], replications=30, final_models=180,
        downstream_release_sizes='n,5n,20n; paired original training samples, target estimates and analysis settings/seeds',
        development='Three seeded partitions of 4000 construction records: n fit, 1000 validation and 1000 independent C_T reference',
        housing_development='Fixed 4000-record reserve from the published cohort. It can overlap final real training samples; exclude the entire reserve from all final conditional diagnostic real references. Preserve paired training samples and real coefficient targets.',
        nhanes_development='Original construction reserve, disjoint from final training pool and reporting holdout',
        mean_candidates=MEANS, density_candidates=DENSITIES, checkpoints=CHECKPOINTS,
        mean_selection='Common response-standardized validation MSE at most 10% above best; among eligible choose smallest absolute train-validation MSE gap, then validation MSE. This 10% allowance is our tuning convention.',
        density_selection='Common response-standardized validation factor MSE at most 10% above best. Keep validation native NLL within one descriptive across-split SE of best eligible NLL. Among these select smallest absolute common-MSE gap, then validation NLL, then validation W1. No C_T=0 target because Z is resampled by design. These are tuning conventions, not published acceptance thresholds.',
        selection_unit='A whole pipeline/candidate/update averaged over all three overlapping development splits. Freeze one mean specification, density architecture, dropout, floor, decay and common update per group before coefficient evaluation.',
        residual_construction='Five-fold OOF residuals to fit densities; full training means used for generation and real-record scoring',
        schedule='AdamW lr .001, batch512, per-factor gradient norm cap5. Fixed cosine horizon4000 for regularized candidates; original-duration baseline horizon8000 Housing/4000 NHANES. Freeze checkpoint AND horizon for refits. Dropout off during evaluation and generation.',
        diagnostics='Unmodified published C_T, exact matched-size block W1, factor prediction MSE plus native conditional NLL, recording-based tolerance lookup; no literal-exact-match column',
        reserved=reserved,
        original_model_sha256=read(diagnostic.RUN/'protocol.json')['model_sha256'],
        source_inputs={str(p):sha(p) for p in [nc.ROOT/'cohort.npz', Path(__file__), ROOT/'conditional_networks.py']},
        software=dict(torch=torch.__version__, numpy=np.__version__))
    path = RUN/'protocol.json'
    if path.exists():
        previous = read(path)
        # A later development-only extension preserves the initial source and
        # records its reason. Source changes do not rewrite the frozen design.
        for source, expected in previous['source_inputs'].items():
            if sha(source) != expected:
                assert source == str(Path(__file__))
                assert sha(RUN/'source_snapshot/conditional_retune_initial.py') == expected
                assert (RUN/'mean_amendment.json').exists()
        spec['source_inputs'] = previous['source_inputs']
        assert previous == spec, 'Frozen development protocol changed'
    else:
        nc.atomic_json(path, spec)
        stage_status(0, 0, 72, time.time())
    return spec


def development(g, n, split):
    dataset, outcome = GROUPS[g]
    spec = read(RUN/'protocol.json')['reserved']
    reserve = np.array(spec['housing_development_indices'] if dataset == 'housing' else spec['nhanes_development_indices'])
    order = np.random.default_rng(seed(2, split)).permutation(reserve)
    ids = [order[:n], order[n:n+1000], order[n+1000:n+2000]]
    assert list(map(len, ids)) == [n, 1000, 1000]
    if dataset == 'housing':
        full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
        values = [full[i] for i in ids]
    else:
        data = nc.load_data()
        values = [nc.values(data, i, int(outcome == 'sbp')) for i in ids]
    return values, dict(fit_indices=ids[0].tolist(), validation_indices=ids[1].tolist(), ct_reference_indices=ids[2].tolist())


def mean_config(g, candidate):
    dataset, outcome = GROUPS[g]
    if candidate >= len(MEANS):
        config = read(RUN/'mean_amendment.json')['additional_mean_candidates'][candidate-len(MEANS)]
        return {k:v for k,v in config.items() if k != 'name'}
    config = MEANS[candidate]
    if candidate:
        return {k:v for k,v in config.items() if k != 'name'}
    if dataset == 'housing':
        return dict(max_iter=4000, learning_rate=.01, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.)
    return read(nc.RUN/f'selection/observed_{int(outcome=="sbp")}.json')['means'][0]


def fit_means(train, g, candidate, random_seed):
    k = 2 if g == 0 else 3
    z, target = train[:, k:], train[:, :k]
    pred = np.empty_like(target)
    config = mean_config(g, candidate)
    coverage = np.zeros(len(train), int)
    for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=random_seed).split(z)):
        for j in range(k):
            m = HistGradientBoostingRegressor(**config, early_stopping=False, random_state=seed(random_seed, fold, j)).fit(z[a], target[a, j])
            pred[b, j] = m.predict(z[b])
        coverage[b] += 1
    assert (coverage == 1).all()
    means = [HistGradientBoostingRegressor(**config, early_stopping=False, random_state=seed(random_seed, 9, j)).fit(z, target[:, j]) for j in range(k)]
    return means, target-pred


def mean_task(task):
    g, n, split, candidate = task
    folder = RUN/'means'/f'g{g}_n{n}_s{split}_c{candidate}'
    folder.mkdir(parents=True, exist_ok=True)
    done = folder/'metrics.json'
    if done.exists(): return read(done)
    start = time.time()
    (train, valid, reference), indices = development(g, n, split)
    k = 2 if g == 0 else 3
    means, residual = fit_means(train, g, candidate, seed(3, g, n, split))
    scale = train[:, :k].std(0)
    errors = []
    for matrix in [train, valid]:
        prediction = np.column_stack([m.predict(matrix[:, k:]) for m in means])
        errors.append(float(np.mean(((prediction-matrix[:, :k])/scale)**2)))
    context = dict(means=means, residual=residual, train=train, valid=valid, reference=reference,
                   indices=indices, candidate=candidate, training_sha256=diagnostic.fingerprint(train))
    nc.save(folder/'context.joblib', context)
    result = dict(g=g, n=n, split=split, candidate=candidate, train_mse=errors[0], validation_mse=errors[1],
                  gap=abs(errors[1]-errors[0]), config=mean_config(g, candidate),
                  context_sha256=sha(folder/'context.joblib'), seconds=time.time()-start)
    nc.atomic_json(done, result)
    return result


def select_means():
    choices = {}
    summary = []
    for g, n in group_tasks():
        rows = []
        for c in range(len(MEANS)):
            rr = [read(RUN/'means'/f'g{g}_n{n}_s{s}_c{c}/metrics.json') for s in range(3)]
            rows.append(dict(candidate=c, train_mse=float(np.mean([r['train_mse'] for r in rr])),
                             validation_mse=float(np.mean([r['validation_mse'] for r in rr]))))
        best = min(r['validation_mse'] for r in rows)
        eligible = [r for r in rows if r['validation_mse'] <= 1.10*best]
        chosen = min(eligible, key=lambda r:(abs(r['validation_mse']-r['train_mse']), r['validation_mse']))
        choices[f'g{g}_n{n}'] = dict(**chosen, config=mean_config(g, chosen['candidate']), all_candidates=rows)
        summary += [dict(g=g, n=n, **r, selected=r['candidate']==chosen['candidate']) for r in rows]
    nc.atomic_json(RUN/'mean_selections.json', choices)
    diagnostic.write_csv(RUN/'mean_development_summary.csv', summary)
    return choices


def density_config(g, candidate):
    config = dict(DENSITIES[candidate])
    if candidate == 0:
        config.update(width=128 if g == 0 else 64, components=10 if g == 0 else 5, horizon=8000 if g == 0 else 4000)
    else:
        config['horizon'] = 4000
    config['lr'] = .001
    return config


def make_generator(g, means, residual, train, nets):
    k = 2 if g == 0 else 3
    z = train[:, k:]
    if g == 0:
        values = np.column_stack((z, residual))
        loc, scale = values.mean(0), values.std(0)
        scale = np.where(scale > 1e-8, scale, 1.)
        ar = ConditionalAr(torch.nn.ModuleList(nets), loc, scale, None, z.copy(), [])
        return ResidualPairGenerator(BoostedMeans(means), ar, z.copy())
    factors = []
    for j, net in enumerate(nets):
        inputs = np.column_stack((z, residual[:, :j]))
        loc, scale = inputs.mean(0), inputs.std(0)
        scale = np.where(scale > 1e-8, scale, 1.)
        factors.append(Factor(net, loc, scale, float(residual[:, j].mean()), max(float(residual[:, j].std()), 1e-6)))
    return Conditional(means, factors, z.copy())


def fit_networks(g, train, residual, config, random_seed, updates):
    """Independent per-factor optimizers and private batch/dropout RNG streams."""
    k = 2 if g == 0 else 3
    z = train[:, k:]
    snapshots = {u:[] for u in updates}
    for j in range(k):
        inputs = np.column_stack((z, residual[:, :j]))
        loc, scale = inputs.mean(0), inputs.std(0)
        scale = np.where(scale > 1e-8, scale, 1.)
        yl, ys = float(residual[:, j].mean()), max(float(residual[:, j].std()), 1e-6)
        x = torch.tensor((inputs-loc)/scale, dtype=torch.float32)
        y = torch.tensor((residual[:, j]-yl)/ys, dtype=torch.float32)
        with torch.random.fork_rng():
            torch.manual_seed(seed(random_seed, j, 0))
            net = RegularizedMixture(inputs.shape[1], config['width'], config['components'], config['dropout'], config['minimum_scale'])
            optimizer = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
            rng = torch.Generator().manual_seed(seed(random_seed, j, 1))
            for update in range(1, max(updates)+1):
                net.train()
                indices = torch.randint(len(x), (512,), generator=rng)
                logits, centers, widths = net(x[indices])
                density = -.5*((y[indices, None]-centers)/widths)**2-torch.log(widths)-.5*np.log(2*np.pi)
                loss = -torch.logsumexp(torch.log_softmax(logits, -1)+density, -1).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.param_groups[0]['lr'] = config['lr']*.5*(1+math.cos(math.pi*(update-1)/max(config['horizon']-1, 1)))
                optimizer.step()
                if update in snapshots:
                    snapshots[update].append(copy.deepcopy(net).cpu().eval())
    return snapshots


def density_task(task):
    g, n, split, candidate = task
    folder = RUN/'development'/f'g{g}_n{n}_s{split}_c{candidate}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'complete.json').exists(): return read(folder/'complete.json')
    start = time.time()
    mean_c = 0 if candidate == 0 else read(RUN/'mean_selections.json')[f'g{g}_n{n}']['candidate']
    context = joblib.load(RUN/'means'/f'g{g}_n{n}_s{split}_c{mean_c}/context.joblib')
    train, valid, reference = [context[k] for k in ['train', 'valid', 'reference']]
    config = density_config(g, candidate)
    updates = CHECKPOINTS+([8000] if config['horizon'] == 8000 else [])
    snapshots = fit_networks(g, train, context['residual'], config, seed(4, g, n, split), updates)
    dataset, outcome = GROUPS[g]
    k = 2 if g == 0 else 3
    response_scale = train[:, :k].std(0)
    from Simulations.real_data.observed_memorization_w1 import exact_w1
    from Simulations.real_data.published_copying import partition, reference_score
    from Simulations.real_data.recording_precision_lookup import physical, interval_mask
    loc, scale = train.mean(0), train.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    a, b = (train-loc)/scale, (reference-loc)/scale
    km, tl, pl, _ = partition(a, b, seed(5, g, n, split))
    for update in updates:
        generator = make_generator(g, context['means'], context['residual'], train, snapshots[update])
        rows = []
        target_scale = generator.residual_model.scale[3:] if g == 0 else np.array([f.target_scale for f in generator.factors])
        for matrix in [train, valid]:
            mse, nll = diagnostic.losses(generator, dataset, matrix)
            rows.append(dict(factor_mse=float(mse.mean()), common_mse=float(np.mean(mse*(target_scale/response_scale)**2)), nll=float(nll.mean())))
        q = diagnostic.draw(generator, dataset, 4000, seed(6, g, n, split))
        cq = (q-loc)/scale
        ct = [reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(cq,2)]
        wd = []
        for draw in range(3):
            rng = np.random.default_rng(seed(7, g, n, split, draw))
            tq = q[rng.choice(len(q), 500, replace=False)]
            wd.append([exact_w1(train[rng.choice(len(train),500,replace=False)],tq,dataset),
                       exact_w1(valid[rng.choice(len(valid),500,replace=False)],tq,dataset)])
        count = int(interval_mask(physical(train,dataset,outcome), physical(q,dataset,outcome),dataset,outcome).sum())
        nc.save(folder/f'u{update}.joblib', generator)
        record = dict(g=g, n=n, split=split, candidate=candidate, updates=update, mean_candidate=mean_c,
                      train_mse=rows[0]['factor_mse'], validation_mse=rows[1]['factor_mse'],
                      train_common_mse=rows[0]['common_mse'], validation_common_mse=rows[1]['common_mse'],
                      train_nll=rows[0]['nll'], validation_nll=rows[1]['nll'],
                      train_w1=float(np.mean(wd,axis=0)[0]), validation_w1=float(np.mean(wd,axis=0)[1]),
                      ct_mean=float(np.mean(ct)), tolerance_matches=count, generated_records=4000,
                      model_sha256=sha(folder/f'u{update}.joblib'), config=config)
        nc.atomic_json(folder/f'u{update}.json', record)
    result = dict(g=g,n=n,split=split,candidate=candidate,seconds=time.time()-start)
    nc.atomic_json(folder/'complete.json',result)
    return result


def select_densities():
    summary = []
    choices = {}
    for g,n in group_tasks():
        rows = []
        for candidate in range(len(DENSITIES)):
            updates = CHECKPOINTS+([8000] if g==0 and candidate==0 else [])
            for update in updates:
                rr = [read(RUN/'development'/f'g{g}_n{n}_s{s}_c{candidate}/u{update}.json') for s in range(3)]
                row = dict(g=g,n=n,candidate=candidate,updates=update,mean_candidate=rr[0]['mean_candidate'])
                for name in ['train_common_mse','validation_common_mse','train_nll','validation_nll','validation_w1','ct_mean']:
                    row[name] = float(np.mean([r[name] for r in rr]))
                    row[name+'_split_se'] = float(np.std([r[name] for r in rr],ddof=1)/np.sqrt(3))
                row['mse_gap'] = abs(row['validation_common_mse']-row['train_common_mse'])
                rows.append(row)
        best_mse = min(r['validation_common_mse'] for r in rows)
        eligible = [r for r in rows if r['validation_common_mse'] <= best_mse*1.10]
        best_nll = min(eligible,key=lambda r:r['validation_nll'])
        nll_limit = best_nll['validation_nll']+best_nll['validation_nll_split_se']
        eligible = [r for r in eligible if r['validation_nll'] <= nll_limit]
        chosen = min(eligible,key=lambda r:(r['mse_gap'],r['validation_nll'],r['validation_w1']))
        choices[f'g{g}_n{n}'] = dict(**chosen, mean_config=mean_config(g,chosen['mean_candidate']),
            density_config=density_config(g,chosen['candidate']), mse_limit=best_mse*1.10, nll_limit=nll_limit)
        summary += [dict(**r,selected=(r['candidate'],r['updates'])==(chosen['candidate'],chosen['updates'])) for r in rows]
    diagnostic.write_csv(RUN/'development_summary.csv',summary)
    raw = [read(p) for p in (RUN/'development').glob('*/u*.json')]
    diagnostic.write_csv(RUN/'development_raw.csv', [{k:v for k,v in r.items() if k!='config'} for r in raw])
    frozen = dict(choices=choices,protocol_sha256=sha(RUN/'protocol.json'),
                  development_sources={str(p):sha(p) for p in (RUN/'development').glob('*/u*.json')},
                  selection_before_final_coefficients=not bool(list((RUN/'cells').glob('*.json'))),
                  frozen_unix=time.time())
    path = RUN/'selections_frozen.json'
    if path.exists():
        assert read(path)['choices'] == choices
    else: nc.atomic_json(path,frozen)
    return choices


def refit_task(task):
    g,n,rep = task
    folder = RUN/'models'/key(g,n,rep)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'complete.json').exists(): return read(folder/'complete.json')
    start = time.time()
    dataset,outcome = GROUPS[g]
    train = diagnostic.arrays(dataset,outcome,n,rep)[0]
    selected = read(RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}']
    means,residual = fit_means(train,g,selected['mean_candidate'],seed(20,g,n,rep))
    snapshots = fit_networks(g,train,residual,selected['density_config'],seed(21,g,n,rep),[selected['updates']])
    generator = make_generator(g,means,residual,train,snapshots[selected['updates']])
    nc.save(folder/'conditional.joblib',generator)
    np.savez_compressed(folder/'residuals.npz',oof_residuals=residual)
    result = dict(g=g,n=n,replication=rep,training_sha256=diagnostic.fingerprint(train),
        model_sha256=sha(folder/'conditional.joblib'),residuals_sha256=sha(folder/'residuals.npz'),
        selection_sha256=sha(RUN/'selections_frozen.json'),mean_candidate=selected['mean_candidate'],
        density_candidate=selected['candidate'],updates=selected['updates'],backend='cpu',
        mean_seed=seed(20,g,n,rep),density_seed=seed(21,g,n,rep),seconds=time.time()-start)
    nc.atomic_json(folder/'complete.json',result)
    return result


def batch(stage, tasks, function, workers, completed_path):
    started = time.time()
    pending = [t for t in tasks if not completed_path(t).exists()]
    done = len(tasks)-len(pending)
    initial = done
    stage_status(stage,done,len(tasks),started,initial)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        futures = {pool.submit(function,t):t for t in pending}
        for future in concurrent.futures.as_completed(futures):
            try: result = future.result()
            except Exception as exc:
                nc.atomic_json(RUN/'failure.json',dict(stage=stage,task=futures[future],error=repr(exc)))
                stage_status(stage,done,len(tasks),started,initial,state='failed')
                raise
            done += 1
            stage_status(stage,done,len(tasks),started,initial)
            print(json.dumps(dict(stage=STAGES[stage][0],completed=done,total=len(tasks),task=futures[future],seconds=result.get('seconds'))),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','pilot','means','densities','refit'])
    p.add_argument('--workers',type=int,default=10)
    args = p.parse_args()
    initialize()
    if args.command in ['prepare','pilot','means']: prepare()
    if args.command == 'pilot':
        for g in range(3):
            print(json.dumps(mean_task((g,500,0,1))),flush=True)
    if args.command == 'means':
        tasks = [(g,n,s,c) for g,n in group_tasks() for s in range(3) for c in range(len(MEANS))]
        batch(0,tasks,mean_task,args.workers,lambda t:RUN/'means'/f'g{t[0]}_n{t[1]}_s{t[2]}_c{t[3]}/metrics.json')
        print(json.dumps(select_means()),flush=True)
    if args.command == 'densities':
        tasks = [(g,n,s,c) for g,n in group_tasks() for s in range(3) for c in range(len(DENSITIES))]
        batch(1,tasks,density_task,args.workers,lambda t:RUN/'development'/f'g{t[0]}_n{t[1]}_s{t[2]}_c{t[3]}/complete.json')
        print(json.dumps(select_densities()),flush=True)
    if args.command == 'refit':
        while (RUN/'development_review_pending.json').exists():
            time.sleep(2)
        tasks = [(g,n,r) for g,n in group_tasks() for r in range(30)]
        batch(2,tasks,refit_task,args.workers,lambda t:RUN/'models'/key(*t)/'complete.json')


if __name__ == '__main__': main()
