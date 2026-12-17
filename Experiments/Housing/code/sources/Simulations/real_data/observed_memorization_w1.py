"""Add matched-size training/test empirical W1 to the four-metric summary.

Observed Housing and NHANES original models only. No fitting or generation;
reuse saved records and each experiment's existing ground distance.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import ot
import scipy
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from .data import TabularSample
from .wasserstein import california_ground_cost

ROOT=Path(__file__).with_name('results')
BASE=2026112313
SIZE=500
DRAWS=3


def seed(*parts):return int(np.random.SeedSequence([BASE,*parts]).generate_state(1)[0])


def read_csv(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def cost_matrix(first,second,dataset):
    if dataset=='housing':
        return california_ground_cost(TabularSample.from_matrix_xy_z(first),TabularSample.from_matrix_xy_z(second))
    if dataset=='nhanes':
        # Same block ground distance as nhanes_design.models.w1. Cohort arrays
        # already contain the frozen reserve-based XY and Z transformations.
        return cdist(first[:,:2],second[:,:2])+cdist(first[:,2:3],second[:,2:3])+cdist(first[:,3:],second[:,3:])
    raise ValueError(dataset)


def exact_w1(first,second,dataset):
    if len(first)!=len(second):raise ValueError('matched record counts required')
    cost=cost_matrix(first,second,dataset)
    if not np.isfinite(cost).all():raise ValueError('nonfinite ground cost')
    mass=np.full(len(first),1/len(first))
    value,info=ot.emd2(mass,mass,cost,numThreads=1,numItermax=1000000,log=True)
    if info['result_code']!=1 or info['warning'] is not None:
        raise ValueError(f"transport failed: {info}")
    return float(value)


def arrays(dataset,outcome,n,rep):
    if dataset=='housing':
        path=ROOT/'ddpm_copying_full'/'cases'/f'housing_n{n}_rep{rep}_draws.npz'
        with np.load(path) as data:
            result=[data[name].copy() for name in ('train','test','synthetic','negative_control')]
    else:
        path=ROOT/'observed_ddpm_diagnostics'/'nhanes_cases'/f'{outcome}_n{n}_rep{rep}.npz'
        with np.load(path) as data:
            result=[data['train'].copy(),data['holdout'][:2000].copy(),data['generated'].copy(),data['holdout'][2000:].copy()]
    return (*result,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'observed_memorization_four_metrics')
    args=parser.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=False)
    config=dict(scope='original observed Housing and NHANES; beta_hat_real only',sample_sizes=[500,2000,8000],
                replications=30,evaluation_records_per_side=SIZE,w1_draws_per_model=DRAWS,
                pairing='identical generated500 sample for training500 and test500 within each draw',
                references='without-replacement selections from original training and independent heldout records',
                housing_ground_distance='abs(X-Xprime)+abs(Y-Yprime)+Euclidean(Z-Zprime); original housing units and range-scaled Z',
                nhanes_ground_distance='Euclidean(X-Xprime)+abs(Y-Yprime)+Euclidean(Z-Zprime); existing cohort reserve-based scaling and released categorical coding',
                additional_standardization=False,
                solver='POT exact balanced network simplex, uniform masses; numThreads=1; numItermax=1000000; require optimality code1 and no warning',
                interpretation='Descriptive train/test empirical W1 comparison. No invented W1-gap acceptance threshold. All entries use500 records per measure, not full-n training measures.',
                distinct_from_fidelity='Does not replace prior larger-reference W1 estimates. Real-real reference is stored separately as a finite-sample diagnostic, not a strict lower bound.',
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,POT=ot.__version__))
    (root/'config.json').write_text(json.dumps(config,indent=2))
    draw_rows=[];model_rows=[];manifests=[];started=time.perf_counter()
    with threadpool_limits(limits=1):
        for dataset,outcome in [('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')]:
            for n in (500,2000,8000):
                for rep in range(30):
                    train,test,generated,other,path=arrays(dataset,outcome,n,rep)
                    assert len(train)==n and min(len(test),len(generated),len(other))>=SIZE
                    identity=dict(dataset=dataset,outcome=outcome,n=n,replication=rep)
                    selections=[];current=[]
                    for draw in range(DRAWS):
                        parts=(1 if dataset=='housing' else 2,0 if outcome!='sbp' else 1,n,rep,draw)
                        chosen=[];seeds=[]
                        for stage,values in enumerate((train,test,generated,other)):
                            draw_seed=seed(*parts,stage);seeds.append(draw_seed)
                            chosen.append(np.random.default_rng(draw_seed).choice(len(values),SIZE,replace=False))
                        a,b,q,c=[values[index] for values,index in zip((train,test,generated,other),chosen)]
                        wtrain=exact_w1(a,q,dataset);wtest=exact_w1(b,q,dataset);baseline=exact_w1(b,c,dataset)
                        row=dict(**identity,draw=draw,records_per_side=SIZE,train_w1=wtrain,test_w1=wtest,
                                 w1_gap_test_minus_train=wtest-wtrain,relative_w1_gap_percent=100*(wtest/wtrain-1),
                                 real_real_w1=baseline)
                        # A different exact transport algorithm verifies a real
                        # first-draw calculation in each of the nine groups.
                        if rep==0 and draw==0:
                            for first,value in ((a,wtrain),(b,wtest)):
                                cost=cost_matrix(first,q,dataset);i,j=linear_sum_assignment(cost)
                                np.testing.assert_allclose(value,cost[i,j].mean(),rtol=1e-10,atol=1e-12)
                        current.append(row);draw_rows.append(row)
                        selections.append(dict(draw=draw,seeds=seeds,training_indices=chosen[0].tolist(),test_indices=chosen[1].tolist(),
                                               generated_indices=chosen[2].tolist(),other_real_indices=chosen[3].tolist()))
                    model_rows.append(dict(**identity,records_per_side=SIZE,draws=DRAWS,
                        train_w1=float(np.mean([r['train_w1'] for r in current])),test_w1=float(np.mean([r['test_w1'] for r in current])),
                        w1_gap_test_minus_train=float(np.mean([r['w1_gap_test_minus_train'] for r in current])),
                        real_real_w1=float(np.mean([r['real_real_w1'] for r in current]))))
                    manifests.append(dict(**identity,source_path=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),selections=selections))
                    write_csv(root/'w1_draws.csv',draw_rows);write_csv(root/'w1_models.csv',model_rows)
                    (root/'sampling_manifest.json').write_text(json.dumps(manifests,indent=2))
                    print(json.dumps(dict(**identity,completed=len(model_rows),train_w1=model_rows[-1]['train_w1'],test_w1=model_rows[-1]['test_w1'])),flush=True)
    mse=read_csv(ROOT/'observed_ddpm_diagnostics'/'across_replications.csv')
    ct=[r for r in read_csv(ROOT/'published_copying_observed'/'summary.csv') if r['stage']=='original']
    summary=[]
    for old in mse:
        dataset,outcome,n=old['dataset'],old['outcome'],int(old['n'])
        group=[r for r in model_rows if (r['dataset'],r['outcome'],r['n'])==(dataset,outcome,n)]
        assert len(group)==30
        c=[r for r in ct if (r['dataset'],r['outcome'],int(r['n']))==(dataset,outcome,n)]
        assert len(c)==1
        summary.append(dict(dataset=dataset,outcome=outcome,n=n,fitted_models=30,
                            train_mse=float(old['mean_train_loss']),test_mse=float(old['mean_test_loss']),
                            mean_relative_mse_gap_percent=float(old['mean_relative_loss_gap_percent']),
                            train_w1=float(np.mean([r['train_w1'] for r in group])),
                            test_w1=float(np.mean([r['test_w1'] for r in group])),
                            mean_w1_gap=float(np.mean([r['w1_gap_test_minus_train'] for r in group])),
                            sd_w1_gap_across_fits=float(np.std([r['w1_gap_test_minus_train'] for r in group],ddof=1)),
                            real_real_w1=float(np.mean([r['real_real_w1'] for r in group])),
                            w1_records_per_side=SIZE,w1_draws=DRAWS,
                            ct_mean=float(c[0]['ct_mean']),ct_sd_across_fits=float(c[0]['ct_between_fit_sd']),
                            literal_exact_matches_no_rounding=int(old['exact_hits']),generated_records_searched=600000))
    write_csv(root/'summary.csv',summary)
    expected={(d,o,n,r) for d,o in [('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')] for n in (500,2000,8000) for r in range(30)}
    assert len(model_rows)==270 and {(r['dataset'],r['outcome'],r['n'],r['replication']) for r in model_rows}==expected
    assert len(draw_rows)==810
    report=['Observed Housing and NHANES: four memorization diagnostics','',
            'Original models only; 30 replications per row. Comparison remains beta_hat_real.',
            'MSE is epsilon prediction MSE. W1 is exact empirical transport using500 records on each side, averaged over3 draws per fit.',
            'Within each W1 draw, the SAME generated records are compared with training and heldout records. The ground distance is the existing experiment-specific distance.',
            'C_T comes from the unmodified published authors code. Literal exact matches require equality of all released coordinates, without rounding.',
            'No near-copy percentile metric or modified global/local rejection rule is included.', '',
            'dataset / outcome / n / train MSE / test MSE / train W1 / test W1 / C_T / Literal exact matches--no rounding']
    for r in summary:
        report.append(f"{r['dataset']} / {r['outcome']} / {r['n']} / {r['train_mse']:.4f} / {r['test_mse']:.4f} / {r['train_w1']:.4f} / {r['test_w1']:.4f} / {r['ct_mean']:+.2f} / {r['literal_exact_matches_no_rounding']}")
        print(json.dumps(r),flush=True)
    report+=['','W1 values depend on their ground distance and finite evaluation size; do not compare absolute Housing and NHANES values as if their units and dimensions were equal.',
             'A smaller training W1 is descriptive evidence of greater agreement with training data, not by itself a published copying test or a certified memorization rate.',
             'The real-real finite-sample reference and variability across fits are in summary.csv. Existing larger-sample fidelity W1 results are not replaced.',
             'All original models, previous MSE/C_T/exact results, coefficient results and manuscript files are unchanged.']
    (root/'report.txt').write_text('\n'.join(report)+'\n')
    complete=dict(status='passed',models=270,w1_draws=810,transport_solves=2430,records_per_side=SIZE,
                  matched_generated_draws=True,all_solves_certified=True,independent_assignment_crosschecks=18,
                  full_unique_coverage=True,wall_seconds=time.perf_counter()-started)
    (root/'complete.json').write_text(json.dumps(complete,indent=2))


if __name__=='__main__':main()
