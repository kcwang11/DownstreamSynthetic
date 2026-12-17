"""Observed-only evaluation using Meehan et al.'s unmodified C_T code.

No rejection counts, custom p-values, or custom C_T normalization. Saved draws
are reused. See PUBLISHED_COPYING_METHOD.txt for the input choices and changes.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
import numpy as np
import scipy
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from .vendor.meehan_data_copying import data_copying_tests as authors
from .vendor.meehan_data_copying import baselines as author_baselines

ROOT=Path(__file__).with_name('results')
VENDOR=Path(__file__).with_name('vendor')/'meehan_data_copying'
BASE=2026112309


def seed(*parts):return int(np.random.SeedSequence([BASE,*parts]).generate_state(1)[0])


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def verify_reference():
    manifest=json.loads((VENDOR/'source_manifest.json').read_text())
    for file,record in manifest['files'].items():
        assert hashlib.sha256((VENDOR/file).read_bytes()).hexdigest()==record['sha256']
    return manifest


def partition(train,test,random_state):
    """Fit on T only; reduce cells if the paper's occupancy requirement fails.

    Start at k=5, used in the authors' moons experiment. Neither generated
    records nor C_T scores influence this input-preparation choice.
    """
    history=[]
    for cells in range(5,0,-1):
        km=KMeans(n_clusters=cells,n_init=10,random_state=random_state).fit(train)
        tlabels=km.labels_;plabels=km.predict(test)
        tcounts=np.bincount(tlabels,minlength=cells);pcounts=np.bincount(plabels,minlength=cells)
        history.append(dict(cells=cells,train_counts=tcounts.tolist(),test_counts=pcounts.tolist()))
        if min(tcounts.min(),pcounts.min())>=21:
            return km,tlabels,plabels,history
    raise ValueError('not enough records for populated reference partition')


def reference_score(train,test,generated,tlabels,plabels,qlabels):
    """Call the authors' implementation, including its continuity correction."""
    tau=20/len(generated)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Conversion of an array with ndim > 0',category=DeprecationWarning)
        warnings.filterwarnings('ignore',message='.*product.*deprecated',category=DeprecationWarning)
        score=float(authors.C_T(test,plabels,generated,qlabels,train,tlabels,tau))
        # The reference baseline assumes all labels appear in Q. Do not modify
        # it to repair that assumption: record missing-bin cases explicitly.
        if len(np.unique(qlabels))==len(np.unique(plabels)):
            over,under=author_baselines.binning_test(generated,qlabels,test,plabels)
        else:
            over=under=None
    if not np.isfinite(score):raise ValueError('nonfinite authors C_T')
    return dict(ct=score,ndb_over_fraction=None if over is None else float(over),
                ndb_under_fraction=None if under is None else float(under),
                represented_cells=int(np.sum(np.bincount(qlabels,minlength=int(tlabels.max())+1)>20)))


def sources():
    for dataset,outcome in [('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')]:
        for n in (500,2000,8000):
            for rep in range(30):
                if dataset=='housing':
                    file=ROOT/'ddpm_copying_full'/'cases'/f'housing_n{n}_rep{rep}_draws.npz'
                else:
                    file=ROOT/'observed_ddpm_diagnostics'/'nhanes_cases'/f'{outcome}_n{n}_rep{rep}.npz'
                yield dict(stage='original',dataset=dataset,outcome=outcome,n=n,replication=rep,path=file)
    # Existing confirmation candidates are rescored, not relabeled as choices
    # originally selected with the published procedure.
    for dataset,outcome,n in [('housing','medhouseval',500),('nhanes','hdl',500),('nhanes','hdl',2000),
                               ('nhanes','sbp',500),('nhanes','sbp',2000)]:
        for rep in range(3):
            file=ROOT/'observed_ddpm_retuning_v3'/'arrays'/f'{dataset}_{outcome}_n{n}_rep{rep}.npz'
            for stage in ('candidate_v3','paired_original_v3'):
                yield dict(stage=stage,dataset=dataset,outcome=outcome,n=n,replication=rep,path=file)
    for rep in range(3):
        for stage in ('housing_low_capacity','paired_original_low_capacity'):
            yield dict(stage=stage,dataset='housing',outcome='medhouseval',n=500,replication=rep,
                       path=ROOT/'housing_low_capacity_confirmation'/f'rep{rep}.npz')


def load_arrays(case):
    dataset,outcome,n,rep,stage=(case[k] for k in ('dataset','outcome','n','replication','stage'))
    with np.load(case['path']) as data:
        train=data['train'].copy()
        if stage=='original':
            if dataset=='housing':
                test=data['test'].copy();generated=data['synthetic'].copy();negative=data['negative_control'][:2000].copy()
            else:
                test=data['holdout'][:2000].copy();generated=data['generated'].copy();negative=data['holdout'][2000:].copy()
        else:
            test=data['holdout'][:2000].copy();negative=None
            generated=data['generated'].copy()
            if stage=='paired_original_low_capacity':generated=data['baseline_generated'].copy()
        location=data['location'].copy() if 'location' in data else train.mean(0)
        scale=data['scale'].copy() if 'scale' in data else np.where(train.std(0)>1e-8,train.std(0),1.)
    if stage=='paired_original_v3':
        if dataset=='housing':
            file=ROOT/'ddpm_copying_full'/'cases'/f'housing_n{n}_rep{rep}_draws.npz';key='synthetic'
        else:
            file=ROOT/'observed_ddpm_diagnostics'/'nhanes_cases'/f'{outcome}_n{n}_rep{rep}.npz';key='generated'
        with np.load(file) as original:
            np.testing.assert_array_equal(train,original['train'])
            generated=original[key].copy()
    return [(a-location)/scale if a is not None else None for a in (train,test,generated,negative)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'published_copying_observed')
    parser.add_argument('--limit',type=int,help='Optional number of source cases for a smoke run')
    args=parser.parse_args()
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    manifest=verify_reference()
    config=dict(scope='observed Housing and NHANES only; beta_hat_real',
                method='Direct calls to unmodified authors.C_T',reference=manifest,
                generated_trials=10,generated_records_per_trial=2000,
                trial_sampling='Ten disjoint consecutive blocks of the 20000 saved iid generated records',
                partition='K-means on training only, starting k=5 (authors moons experiment); reduce k only until training/test cells each have >=21 records',
                generated_eligibility='tau=20/m and strict > tau, exactly as authors code',
                metric='Euclidean in saved training-standardized coordinates; explicit tabular input representation',
                no_added_inference='No normalized C_T Z, no aggregate p-value, no any-cell rejection, no Holm decision, no acceptable-gap cutoff',
                summaries='C_T mean/SD across ten draws per fitted model; separately mean/SD across fitted models',
                std_ddof=0,std_reference='authors plot_utils.py uses trace.std(axis=1)',
                ndb='Unmodified authors binning_test against heldout reference per paper Sec2.3; omitted if generated labels missing (reference code assumption)',
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (root/'config.json').write_text(json.dumps(config,indent=2))
    draws=[];models=[];controls=[];partitions=[];started=time.perf_counter()
    cases=list(sources())
    if args.limit:cases=cases[:args.limit]
    with threadpool_limits(limits=1):
        for index,case in enumerate(cases):
            identity={k:case[k] for k in ('stage','dataset','outcome','n','replication')}
            train,test,generated,negative=load_arrays(case)
            assert len(generated)==20000 and len(train)==case['n']
            random_state=seed(1 if case['dataset']=='housing' else 2,0 if case['outcome']!='sbp' else 1,case['n'],case['replication'])
            km,tlabels,plabels,history=partition(train,test,random_state)
            partitions.append(dict(**identity,seed=random_state,cells=km.n_clusters,history=history,
                                   source_path=str(case['path']),source_sha256=hashlib.sha256(case['path'].read_bytes()).hexdigest()))
            current=[]
            for trial in range(10):
                q=generated[trial*2000:(trial+1)*2000]
                row=dict(**identity,trial=trial,train_records=len(train),test_records=len(test),generated_records=2000,
                         cells=km.n_clusters,**reference_score(train,test,q,tlabels,plabels,km.predict(q)))
                draws.append(row);current.append(row)
            ct=np.array([row['ct'] for row in current])
            over=[r['ndb_over_fraction'] for r in current if r['ndb_over_fraction'] is not None]
            under=[r['ndb_under_fraction'] for r in current if r['ndb_under_fraction'] is not None]
            models.append(dict(**identity,cells=km.n_clusters,ct_mean=float(ct.mean()),ct_draw_sd=float(ct.std(ddof=0)),
                               ct_min=float(ct.min()),ct_max=float(ct.max()),
                               ndb_over_mean=float(np.mean(over)) if over else None,ndb_under_mean=float(np.mean(under)) if under else None))
            if case['stage']=='original':
                rng=np.random.default_rng(seed(random_state,3))
                exact=train[rng.integers(len(train),size=2000)].copy()
                near=exact.copy();columns=5 if case['dataset']=='housing' else 7
                near[:,:columns]+=.001*rng.normal(size=(2000,columns))
                for source,q in [('independent_real',negative[:2000]),('exact_copy',exact),('near_copy',near)]:
                    controls.append(dict(**identity,source=source,**reference_score(train,test,q,tlabels,plabels,km.predict(q))))
            write_csv(root/'models.csv',models)
            write_csv(root/'draws.csv',draws)
            if controls:write_csv(root/'controls.csv',controls)
            (root/'partitions.json').write_text(json.dumps(partitions,indent=2))
            print(json.dumps(dict(**identity,completed=index+1,total=len(cases),ct_mean=models[-1]['ct_mean'],cells=km.n_clusters)),flush=True)
    summaries=[]
    keys=list(dict.fromkeys((r['stage'],r['dataset'],r['outcome'],r['n']) for r in models))
    for stage,dataset,outcome,n in keys:
        group=[r for r in models if (r['stage'],r['dataset'],r['outcome'],r['n'])==(stage,dataset,outcome,n)]
        scores=np.array([r['ct_mean'] for r in group])
        summaries.append(dict(stage=stage,dataset=dataset,outcome=outcome,n=n,models=len(group),
                              ct_mean=float(scores.mean()),ct_between_fit_sd=float(scores.std(ddof=0)) if len(group)>1 else None,
                              mean_ct_draw_sd=float(np.mean([r['ct_draw_sd'] for r in group])),
                              ct_min_model=float(scores.min()),ct_max_model=float(scores.max()),
                              ndb_over_mean=float(np.mean([r['ndb_over_mean'] for r in group if r['ndb_over_mean'] is not None])),
                              ndb_under_mean=float(np.mean([r['ndb_under_mean'] for r in group if r['ndb_under_mean'] is not None]))))
    write_csv(root/'summary.csv',summaries)
    control_summary=[]
    for dataset,outcome,n in list(dict.fromkeys((r['dataset'],r['outcome'],r['n']) for r in controls)):
        for source in ('independent_real','exact_copy','near_copy'):
            scores=[r['ct'] for r in controls if (r['dataset'],r['outcome'],r['n'],r['source'])==(dataset,outcome,n,source)]
            control_summary.append(dict(dataset=dataset,outcome=outcome,n=n,source=source,models=len(scores),
                                        ct_mean=float(np.mean(scores)),ct_between_fit_sd=float(np.std(scores,ddof=0)) if len(scores)>1 else None))
    if control_summary:write_csv(root/'control_summary.csv',control_summary)
    assert len(draws)==10*len(cases) and len(models)==len(cases)
    assert len({(r['stage'],r['dataset'],r['outcome'],r['n'],r['replication']) for r in models})==len(cases)
    report=['Observed Housing and NHANES: published C_T procedure','',
            'Computed by calling the pinned, unmodified authors code. No added rejection rule.',
            'Negative C_T: generated records closer to within-cell training records than heldout records.',
            'Positive C_T: generated records farther away; this can indicate underfitting.',
            'Zero is the reference. C_T is not assigned a standard-normal p-value.',
            'Between-fit SD and within-fit draw SD are distinct quantities.', '',
            'stage / dataset / outcome / n / models / mean C_T / between-fit SD / mean within-fit draw SD']
    for r in summaries:
        report.append(f"{r['stage']} / {r['dataset']} / {r['outcome']} / {r['n']} / {r['models']} / {r['ct_mean']:.4f} / {r['ct_between_fit_sd']} / {r['mean_ct_draw_sd']:.4f}")
    report+=['','Prior any-cell rejection counts, custom stratified p-values, and pass/fail tuning claims are superseded for copying assessment.',
             'Candidate rescoring does not turn the earlier custom-screen tuning into a search originally performed using C_T. These are post-hoc comparisons of saved candidates.',
             'No original model, loss evaluation, or coefficient result was changed.']
    (root/'report.txt').write_text('\n'.join(report)+'\n')
    validation=dict(status='passed',source_commit=manifest['commit'],source_hashes_verified=True,cases=len(cases),
                    draws=len(draws),controls=len(controls),unique_case_coverage=True,finite_ct_scores=True,
                    wall_seconds=time.perf_counter()-started)
    (root/'complete.json').write_text(json.dumps(validation,indent=2))
    print(json.dumps(validation),flush=True)


if __name__=='__main__':main()
