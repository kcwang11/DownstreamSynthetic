"""HISTORICAL modified copying tests; not the published reference procedure.

Use published_copying.py for current copying assessment. This module is kept
only to reproduce prior exploratory outputs; its rejection counts and custom
thresholds must not be presented as the authors' C_T procedure.

References and interpretation are in DDPM_COPYING.txt. Existing models are
loaded read-only. No results are used for checkpoint or hyperparameter selection.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import fisher_exact, mannwhitneyu, norm, beta
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from .data import load_california_housing_split
from .ddpm_memorization import load_case, fingerprint, write_csv

BASE = 2026112203


def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def rank_test(real_distances, generated_distances):
    """Negative Z and delta<.5 indicate generated points closer to training.

    Tie-corrected normal approximation; no continuity correction. Delta counts
    half of ties, a necessary extension for exact copying/discrete housing data.
    """
    a, b = np.asarray(real_distances), np.asarray(generated_distances)
    if min(len(a), len(b)) < 21:
        raise ValueError('normal rank test requires >20 observations per group')
    u = float(mannwhitneyu(b, a, alternative='less', method='asymptotic', use_continuity=False).statistic)
    _, counts = np.unique(np.r_[a, b], return_counts=True)
    total = len(a) + len(b)
    variance = len(a) * len(b) / 12 * (total + 1 - np.sum(counts.astype(float)**3 - counts) / (total * (total - 1)))
    z = (u - len(a) * len(b) / 2) / np.sqrt(variance) if variance > 0 else 0.
    return dict(delta=u / (len(a) * len(b)), z=float(z), p=float(norm.cdf(z)))


def three_sample(test_distances, generated_distances, test_labels, generated_labels, cells):
    global_result = rank_test(test_distances, generated_distances)
    local = []
    for cell in range(cells):
        a = test_distances[test_labels == cell]
        b = generated_distances[generated_labels == cell]
        if len(a) < 21 or len(b) < 21 or len(b) / len(generated_distances) < .01:
            continue
        local.append(dict(cell=cell, test_records=len(a), generated_records=len(b),
                          weight=len(a) / len(test_distances), **rank_test(a, b)))
    if not local:
        raise ValueError('no cells with enough records')
    weights = np.array([r['weight'] for r in local])
    weights /= weights.sum()
    zs = np.array([r['z'] for r in local])
    ct = float(weights @ zs)  # Meehan et al. Eq. (5); NOT a standard normal Z.
    # Supplementary inference: conditional on training partition and cell counts,
    # disjoint cell rank sums have asymptotically independent standard normals.
    z_stratified = ct / float(np.sqrt(np.sum(weights**2)))
    return dict(global_delta=global_result['delta'], global_z=global_result['z'], global_p=global_result['p'],
                ct=ct, stratified_z=z_stratified, stratified_p=float(norm.cdf(z_stratified)),
                eligible_cells=len(local), test_mass_covered=float(sum(r['weight'] for r in local))), local


def nearest_details(tree, values, local_scale):
    distances, indices = tree.query(values, k=2, workers=1)
    d = distances[:, 0]
    return dict(distance=d, index=indices[:, 0], ratio=d / local_scale[indices[:, 0]],
                nndr=np.divide(d, distances[:, 1], out=np.ones_like(d), where=distances[:, 1] > 0))


def exact_matches(train_raw, query_raw):
    lookup = {tuple(row) for row in train_raw}
    return np.array([tuple(row) in lookup for row in query_raw])


def rate_comparison(generated_hits, real_hits):
    a, b = int(np.sum(generated_hits)), int(np.sum(real_hits))
    m, n = len(generated_hits), len(real_hits)
    # One-sided: synthetic hit probability greater than independent real baseline.
    p = fisher_exact([[a, m - a], [b, n - b]], alternative='greater').pvalue
    upper = float(beta.ppf(.95, a + 1, m - a)) if a < m else 1.
    return dict(generated_hits=a, test_hits=b, generated_rate=a/m, test_rate=b/n,
                excess_rate=a/m-b/n, p=float(p), rate_upper_95=upper)


def evaluate(train_raw, test_raw, calibration_raw, generated_raw, location, scale, partition, tree, local_scale):
    arrays = [(x-location)/scale for x in (test_raw, calibration_raw, generated_raw)]
    test, calibration, generated = [nearest_details(tree, x, local_scale) for x in arrays]
    metrics, local = three_sample(test['distance'], generated['distance'], partition.predict(arrays[0]),
                                  partition.predict(arrays[2]), partition.n_clusters)
    extraction = []
    hit_definitions = [('exact', exact_matches(train_raw, generated_raw), exact_matches(train_raw, test_raw), 0.),
                       # This is an image-paper heuristic, not an accepted tabular tolerance.
                       ('carlini_ratio_0.5', generated['ratio'] < .5, test['ratio'] < .5, .5)]
    for tail in (.001, .01):
        cutoff = float(np.quantile(calibration['ratio'], tail, method='linear'))
        hit_definitions.append((f'calibrated_ratio_q{tail}', generated['ratio'] <= cutoff, test['ratio'] <= cutoff, cutoff))
    for name, a, b, cutoff in hit_definitions:
        extraction.append(dict(definition=name, cutoff=cutoff, unique_training_targets=int(len(np.unique(generated['index'][a]))),
                               **rate_comparison(a, b)))
    metrics.update(min_generated_distance=float(generated['distance'].min()),
                   median_generated_distance=float(np.median(generated['distance'])),
                   median_test_distance=float(np.median(test['distance'])),
                   min_generated_local_ratio=float(generated['ratio'].min()))
    return metrics, local, extraction, (test, calibration, generated)


def independent_sets(experiment, n, rep, provenance, size):
    seeds = [k._seed(BASE, 1 if experiment == 'housing' else 2, n, rep, stage) for stage in (1, 2, 3)]
    if experiment == 'housing':
        full = load_california_housing_split(save_artifacts=False).full
        remaining = np.setdiff1d(full.row_indices, provenance['train_indices'])
        if 3 * size > len(remaining):
            raise ValueError('need three disjoint sets outside housing training data')
        indices = np.random.default_rng(seeds[0]).permutation(remaining)[:3*size].reshape(3, size)
        sets = [full.matrix_xy_z()[ids] for ids in indices]
        info = dict(split_seed=seeds[0], test_indices=indices[0].tolist(),
                    calibration_indices=indices[1].tolist(), negative_control_indices=indices[2].tolist())
    else:
        pop = torch.load(k.RESULTS_DIRECTORY / 'semisynthetic_ddpm_full' / 'population.pt', weights_only=False, map_location='cpu')
        sets = [pop.generate(size, seed).matrix_xy_z() for seed in seeds]
        info = dict(test_seed=seeds[0], calibration_seed=seeds[1], negative_control_seed=seeds[2])
    return sets, info


def summarize_run(root, cases, tests, extraction, config):
    # A single family across both experiments, all n, all models, global,
    # stratified, and all eligible individual-cell tests. Controls kept separate.
    for group in ('ddpm', 'negative_control', 'exact_control', 'near_control'):
        selected = [r for r in tests if r['source'] == group]
        for row, p in zip(selected, holm([r['p'] for r in selected])):
            row['p_holm'] = float(p)
        selected = [r for r in extraction if r['source'] == group]
        for row, p in zip(selected, holm([r['p'] for r in selected])):
            row['p_holm'] = float(p)
    write_csv(root / 'three_sample_tests.csv', tests)
    write_csv(root / 'extraction.csv', extraction)
    write_csv(root / 'models.csv', cases)
    aggregates = []
    for experiment in config['experiments']:
        for n in config['ns']:
            group = [r for r in cases if r['experiment'] == experiment and r['n'] == n]
            ids = {(r['experiment'], r['n'], r['replication']) for r in group}
            t = [r for r in tests if (r['experiment'],r['n'],r['replication']) in ids and r['source']=='ddpm']
            e = [r for r in extraction if (r['experiment'],r['n'],r['replication']) in ids and r['source']=='ddpm']
            result = dict(experiment=experiment, n=n, models=len(group),
                mean_delta=float(np.mean([r['global_delta'] for r in group])), mean_ct=float(np.mean([r['ct'] for r in group])),
                global_rejections=sum(r['test']=='global' and r['p_holm']<.05 for r in t),
                stratified_rejections=sum(r['test']=='stratified' and r['p_holm']<.05 for r in t),
                models_with_local_rejection=len({r['replication'] for r in t if r['test'].startswith('cell_') and r['p_holm']<.05}))
            for definition in ('exact', 'calibrated_ratio_q0.001', 'calibrated_ratio_q0.01', 'carlini_ratio_0.5'):
                selected = [r for r in e if r['definition'] == definition]
                prefix = definition.replace('.', '_')
                result.update({prefix+'_generated_rate': float(np.mean([r['generated_rate'] for r in selected])),
                               prefix+'_test_rate': float(np.mean([r['test_rate'] for r in selected])),
                               prefix+'_rejections':sum(r['p_holm']<.05 for r in selected),
                               prefix+'_hits':sum(r['generated_hits'] for r in selected)})
            aggregates.append(result)
    write_csv(root / 'across_replications.csv', aggregates)
    expected = {(e,n,r) for e in config['experiments'] for n in config['ns'] for r in config['reps']}
    actual = {(r['experiment'],r['n'],r['replication']) for r in cases}
    assert actual == expected and len(cases) == len(expected)
    assert len(extraction) == len(cases)*4*4
    assert all(np.isfinite(r['p']) for r in tests+extraction)
    validation = dict(status='passed', models=len(cases), ddpm_generated_records=len(cases)*config['generated_size'],
                      complete_unique_coverage=True, finite_pvalues=True,
                      ddpm_test_family_size=sum(r['source']=='ddpm' for r in tests),
                      ddpm_extraction_family_size=sum(r['source']=='ddpm' for r in extraction))
    (root/'validation.json').write_text(json.dumps(validation, indent=2))
    report = ['DDPM copying diagnostics', '',
              'All rejection counts below use one-sided Holm-adjusted p < 0.05.',
              'Non-rejection is not proof of no copying; large positive Z can indicate underfitting.',
              'Delta < .5 indicates synthetic records systematically closer to training than independent test records.',
              'The weighted CT statistic is descriptive; it is not itself standard normal.', '',
              json.dumps(validation), '']
    for row in aggregates:
        report.append(json.dumps(row))
        print(json.dumps(row), flush=True)
    report += ['', 'Near-copy thresholds at calibration quantiles 0.001 and 0.01 are diagnostic choices, not literature acceptance limits.',
               'The Carlini ratio cutoff .5 is an image-paper heuristic; its real-data baseline is reported to avoid labeling ordinary proximity as copying.',
               'Exact means numerical equality of all five original coordinates, without rounding. Zero hits limits this sampling attack, not all possible extraction attacks.',
               'See DDPM_COPYING.txt for methods, sources, and the acceptance interpretation.']
    (root/'report.txt').write_text('\n'.join(report)+'\n')
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+', choices=['housing','semisynthetic'], default=['housing','semisynthetic'])
    parser.add_argument('--ns', nargs='+', type=int, default=[500,2000,8000])
    parser.add_argument('--reps', nargs='+', type=int, default=list(range(30)))
    parser.add_argument('--generated-size', type=int, default=20000)
    parser.add_argument('--reference-size', type=int, default=4096)
    parser.add_argument('--cells', type=int, default=10)
    parser.add_argument('--generation-batch', type=int, default=4096)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=k.RESULTS_DIRECTORY/'ddpm_copying_full')
    args = parser.parse_args()
    if args.reference_size < 100 or args.generated_size < 100 or args.cells < 1 or args.generation_batch < 1:
        parser.error('need >=100 reference/generated records, positive cells and batch size')
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root/'cases').mkdir()
    config = dict(vars(args), output=str(root), base_seed=BASE, torch_version=torch.__version__,
                  metric='Euclidean distance in saved training-standardized five coordinates',
                  multiple_testing='Holm separately for three-sample family and four extraction definitions; all 180 models within each family',
                  local_eligibility='>=21 real and generated points; >=1% generated mass; k-means fit on training only',
                  near_copy_calibration='independent reference set; never DDPM outputs',
                  thresholds='fixed before evaluating models; q=.001,.01; Carlini local ratio<.5 with 50 neighbors excluding self',
                  exact='all five original coordinate values equal, no rounding')
    (root/'config.json').write_text(json.dumps(config, indent=2))
    started = time.perf_counter()
    cases, tests, extraction, manifests = [], [], [], []
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    with threadpool_limits(limits=1):
        for experiment in args.experiments:
            for n in args.ns:
                for rep in args.reps:
                    t = time.perf_counter()
                    generator, train, _, provenance = load_case(experiment,n,rep,args.reference_size,args.device)
                    (test, calibration, negative), split_info = independent_sets(experiment,n,rep,provenance,args.reference_size)
                    # load_case also constructs the earlier loss diagnostic's test
                    # set. Its provenance must not describe these new splits.
                    provenance = {key:value for key,value in provenance.items() if key not in
                                  ('test_indices','test_seed','test_sha256','test_records_matching_training_values')}
                    identity = dict(experiment=experiment,n=n,replication=rep)
                    stem = f'{experiment}_n{n}_rep{rep}'
                    clean = (train-generator.location)/generator.scale
                    tree = cKDTree(clean)
                    local_scale = tree.query(clean,k=min(51,len(clean)),workers=1)[0][:,1:].mean(1)
                    assert (local_scale>0).all()
                    cluster_seed = k._seed(BASE,n,rep,4)
                    partition = KMeans(n_clusters=args.cells,n_init=10,random_state=cluster_seed).fit(clean)
                    synthetic, generation_seeds = [], []
                    for batch, start in enumerate(range(0,args.generated_size,args.generation_batch)):
                        seed = k._seed(BASE,n,rep,5,batch)
                        generation_seeds.append(seed)
                        synthetic.append(generator.generate(min(args.generation_batch,args.generated_size-start),seed).matrix_xy_z())
                    synthetic = np.concatenate(synthetic)
                    control_seed = k._seed(BASE,n,rep,6)
                    rng = np.random.default_rng(control_seed)
                    exact = train[rng.integers(n,size=args.reference_size)].copy()
                    near = exact + .001*rng.normal(size=exact.shape)*generator.scale
                    candidates = []
                    for source, values in (('ddpm',synthetic),('negative_control',negative),('exact_control',exact),('near_control',near)):
                        metrics, local, copies, details = evaluate(train,test,calibration,values,generator.location,generator.scale,
                                                                 partition,tree,local_scale)
                        tests.extend([dict(**identity,source=source,test='global',cell=-1,p=metrics['global_p'],z=metrics['global_z'],delta=metrics['global_delta']),
                                      dict(**identity,source=source,test='stratified',cell=-1,p=metrics['stratified_p'],z=metrics['stratified_z'],delta=None)])
                        tests.extend(dict(**identity,source=source,test=f"cell_{r['cell']}",cell=r['cell'],p=r['p'],z=r['z'],delta=r['delta']) for r in local)
                        extraction.extend(dict(**identity,source=source,**r) for r in copies)
                        if source=='ddpm':
                            cases.append(dict(**identity,generated_records=len(values),test_records=len(test),**metrics))
                            g = details[2]
                            order = np.argsort(g['ratio'])[:20]
                            for index in order:
                                target = int(g['index'][index])
                                row = dict(generated_index=int(index),training_index=target,
                                           training_source_row_id=provenance.get('train_indices',[-1]*n)[target],
                                           distance=float(g['distance'][index]),local_ratio=float(g['ratio'][index]),
                                           nndr=float(g['nndr'][index]),exact=bool(np.array_equal(values[index],train[target])))
                                row.update({f'generated_{j}':float(v) for j,v in enumerate(values[index])})
                                row.update({f'training_{j}':float(v) for j,v in enumerate(train[target])})
                                candidates.append(row)
                            np.savez_compressed(root/'cases'/f'{stem}_draws.npz',synthetic=synthetic,test=test,calibration=calibration,
                                                negative_control=negative,train=train,location=generator.location,scale=generator.scale,
                                                generated_distance=g['distance'],generated_ratio=g['ratio'],generated_training_index=g['index'],
                                                test_distance=details[0]['distance'],test_ratio=details[0]['ratio'],
                                                cluster_centers=partition.cluster_centers_)
                    write_csv(root/'cases'/f'{stem}_nearest.csv',candidates)
                    manifests.append(dict(**identity,**provenance,**split_info,cluster_seed=cluster_seed,
                                          generation_seeds=generation_seeds,control_seed=control_seed,
                                          synthetic_sha256=fingerprint(synthetic),new_test_sha256=fingerprint(test),
                                          calibration_sha256=fingerprint(calibration),negative_control_sha256=fingerprint(negative)))
                    write_csv(root/'models.csv',cases)
                    write_csv(root/'three_sample_tests_unadjusted.csv',tests)
                    write_csv(root/'extraction_unadjusted.csv',extraction)
                    (root/'manifest.json').write_text(json.dumps(manifests,indent=2))
                    print(json.dumps(dict(**identity,completed=len(cases),ct=cases[-1]['ct'],delta=cases[-1]['global_delta'],
                                          seconds=time.perf_counter()-t)),flush=True)
    validation = summarize_run(root,cases,tests,extraction,config)
    (root/'complete.json').write_text(json.dumps(dict(**validation,wall_seconds=time.perf_counter()-started),indent=2))


if __name__=='__main__':
    main()
