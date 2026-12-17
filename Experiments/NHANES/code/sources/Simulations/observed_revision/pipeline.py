"""Recompute every joint-DDPM-dependent observed result; reuse unaffected cells."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.model_selection import KFold

from .tune import RUN, ROOT, sha, initialize, fit_checkpoints
from Simulations.nhanes_design import context as nc
from Simulations.nhanes_design.models import oof_means, coefficient, outcome_oof, w1
from Simulations.nn_frozen_extension.run import fixed_fit
from Simulations.nn_component_tuning.model import predict
from Simulations.spline_frozen_extension.model import fit_fold as spline_fit

SIM=ROOT.parent
HOUSING=SIM/'real_data/results'
NHANES=nc.RUN
NN=SIM/'nn_frozen_extension/run_v1'
SPLINE=SIM/'spline_frozen_extension/run_v1'


def original_cell(dataset,outcome,n,rep,m):
    """Read precisely the saved observed table sources, never any other experiment."""
    suffix=f'{dataset}_o{outcome}_n{n}_r{rep}_m{m}.json'
    neural_path=NN/'cells'/suffix;spline_path=SPLINE/'cells'/suffix
    neural=json.loads(neural_path.read_text());spline=json.loads(spline_path.read_text())
    if dataset=='housing':
        b=neural['baseline']
        target=[float(b['beta_real'])]
        estimates=dict(ordinary=[float(b['beta_no_remedy'])],conditional=[float(b['beta_remedy1'])],calibrated=[float(b['beta_calibrated'])])
        original=HOUSING/'paired_calibration_old_grid/cells'/f'observed_ddpm_n{n}_rep{rep}_m{m}.json'
    else:
        original=NHANES/'cases'/f'observed_{outcome}_n{n}_r{rep}'/f'm{m}.json'
        row=json.loads(original.read_text());target=row['target_beta']
        estimates={k:row['estimates'][k] for k in ['ordinary','conditional','calibrated']}
    np.testing.assert_array_equal(neural['target_beta'],target)
    np.testing.assert_array_equal(spline['target_beta'],target)
    estimates.update(constrained_spline=spline['estimate'],constrained_nn=neural['estimate'])
    sources={str(p.resolve()):sha(p) for p in [original,neural_path,spline_path]}
    return dict(dataset=dataset,outcome=outcome,n=n,replication=rep,m=m,target_beta=target,estimates=estimates,
                source_files_sha256=sources,release_sha256=neural['release_sha256'])


def constrained(matrix,outcome,fold_seed,method):
    source=NN if method=='nn' else SPLINE
    configurations=json.loads((source/'selections_frozen.json').read_text())['selections'][f'nhanes_r0_o{outcome}']
    configurations=[r['config'] for r in configurations]
    prediction=np.empty((len(matrix),3));diagnostics=[]
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for target in range(3):
            model,d=(fixed_fit if method=='nn' else spline_fit)(matrix[a,3:],matrix[a,target],configurations[target],nc.seed(1510,fold_seed,fold,target))
            prediction[b,target]=predict(model,matrix[b,3:],d)
            diagnostics.append(dict(fold=fold,target=target,**d))
    beta,gram=coefficient(matrix,None,fold_seed,prediction=prediction)
    return beta,dict(regression_fits=diagnostics,**gram)


def changed_task(args):
    outcome,n,rep=args
    start=time.time();folder=RUN/'nhanes_cases'/f'observed_{outcome}_n{n}_r{rep}'
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'complete.json'
    if done.exists():return json.loads(done.read_text())
    frozen=RUN/'selections_frozen.json'
    selection=json.loads(frozen.read_text())['groups'][f'o{outcome}_n{n}']
    oldfolder=NHANES/'cases'/folder.name
    real=nc.training('observed',outcome,n,rep)
    context=joblib.load(oldfolder/'context.joblib')
    assert nc.fingerprint(real)==context['training_sha256']
    mean_configs=json.loads((NHANES/'selection'/f'observed_{outcome}.json').read_text())['means']
    path=folder/'joint.joblib'
    if path.exists():generator=joblib.load(path)
    else:
        generator=fit_checkpoints(real,selection['config'],nc.seed(302,rep,n,outcome,0),[selection['updates']])
        nc.save(path,generator)
    for multiple in [1,5,20]:
        m=multiple*n;dest=folder/f'm{m}.json'
        if dest.exists():continue
        old=original_cell('nhanes',outcome,n,rep,m)
        np.testing.assert_array_equal(context['beta_real'],old['target_beta'])
        estimate_seed=nc.seed(311,rep,n,m)
        release=generator.generate(m,nc.seed(310,rep,n,m,outcome))
        prediction,_=oof_means(release,mean_configs,estimate_seed)
        ordinary,ordinary_d=coefficient(release,None,estimate_seed,prediction=prediction)
        pilot=generator.generate(m,nc.seed(312,rep,n,m,outcome))
        pilot_beta,_=coefficient(pilot,mean_configs,nc.seed(313,rep,n,m))
        adjustment=np.asarray(context['beta_real'])-pilot_beta
        calibrated_release=release.copy();calibrated_release[:,2]+=release[:,:2]@adjustment
        calibrated_pred=prediction.copy()
        calibrated_pred[:,2]=outcome_oof(calibrated_release,mean_configs[2],estimate_seed)
        calibrated,calibrated_d=coefficient(calibrated_release,None,estimate_seed,prediction=calibrated_pred)
        del pilot,calibrated_release,calibrated_pred,prediction
        spline,spline_d=constrained(release,outcome,estimate_seed,'spline')
        neural,neural_d=constrained(release,outcome,estimate_seed,'nn')
        estimates=dict(ordinary=ordinary.tolist(),conditional=old['estimates']['conditional'],calibrated=calibrated.tolist(),
                       constrained_spline=spline.tolist(),constrained_nn=neural.tolist())
        assert all(np.isfinite(a).all() for a in estimates.values())
        record=dict(dataset='nhanes',outcome=outcome,n=n,replication=rep,m=m,target_beta=old['target_beta'],estimates=estimates,
                    pilot_beta=pilot_beta.tolist(),adjustment=adjustment.tolist(),
                    release_seed=nc.seed(310,rep,n,m,outcome),pilot_seed=nc.seed(312,rep,n,m,outcome),fold_seed=estimate_seed,
                    release_sha256=nc.fingerprint(release),model_sha256=sha(path),selection_sha256=sha(frozen),
                    training_sha256=nc.fingerprint(real),conditional_reused=True,original_sources=old['source_files_sha256'],
                    calibration_outcome_nuisance_refit=True,independent_pilot=True,
                    diagnostics=dict(ordinary=ordinary_d,calibrated=calibrated_d,constrained_spline=spline_d,constrained_nn=neural_d))
        nc.atomic_json(dest,record)
        print(json.dumps(dict(event='release_complete',outcome=outcome,n=n,replication=rep,m=m)),flush=True)
    fidelity=folder/'fidelity.json'
    if not fidelity.exists():
        data=nc.load_data();reference=nc.values(data,data['holdout'],outcome)
        baseline=json.loads((oldfolder/'fidelity.json').read_text())
        scores=[]
        for draw in range(3):
            q=generator.generate(len(reference),nc.seed(324,rep,n,draw,outcome))
            scores.append(w1(reference,q))
        nc.atomic_json(fidelity,dict(w1=float(np.mean(scores)),draws=scores,real_real_w1=baseline['real_real_w1'],
                                     real_real_draws=baseline['real_real_draws'],records_per_side=len(reference),
                                     reference_sha256=nc.fingerprint(reference),model_sha256=sha(path)))
    result=dict(outcome=outcome,n=n,replication=rep,seconds=time.time()-start,model_sha256=sha(path),selection_sha256=sha(frozen))
    nc.atomic_json(done,result);return result


def collect():
    """A uniform observed-only dataset, explicitly identifying reused cells."""
    records=[];manifest=[]
    for dataset,outcome in [('housing',0),('nhanes',0),('nhanes',1)]:
        for n in [500,2000,8000]:
            for rep in range(30):
                for multiple in [1,5,20]:
                    m=n*multiple
                    if dataset=='nhanes' and n in [500,2000]:
                        path=RUN/'nhanes_cases'/f'observed_{outcome}_n{n}_r{rep}'/f'm{m}.json'
                        if not path.exists():continue
                        row=json.loads(path.read_text());row['reused']=False
                    else:
                        row=original_cell(dataset,outcome,n,rep,m);row['reused']=True
                    records.append(row)
    nc.atomic_json(RUN/'coefficient_cells.json',records)
    assert len(records)==810
    assert len({(r['dataset'],r['outcome'],r['n'],r['replication'],r['m']) for r in records})==810
    assert sum(not r['reused'] for r in records)==360
    nc.atomic_json(RUN/'pipeline_complete.json',dict(cells=810,recomputed_joint_dependent_cells=360,reused_cells=450,
                                                   methods=5,changed_models=120,selection_sha256=sha(RUN/'selections_frozen.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--collect-only',action='store_true')
    args=parser.parse_args()
    assert (RUN/'selections_frozen.json').exists(),'All DDPM settings must freeze before coefficient estimation'
    for path,expected in json.loads((RUN/'selections_frozen.json').read_text())['source_sha256'].items():
        assert sha(path)==expected,f'Frozen source changed: {path}'
    if args.collect_only:collect();return
    tasks=[(o,n,r) for o in range(2) for n in [500,2000] for r in range(30)]
    if args.pilot:
        initialize();print(json.dumps(changed_task(tasks[0])),flush=True);return
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
            futures={pool.submit(changed_task,t):t for t in tasks}
            for f in concurrent.futures.as_completed(futures):
                print(json.dumps(dict(event='model_complete',**f.result())),flush=True)
                nc.atomic_json(RUN/'pipeline_status.json',dict(completed=len(list((RUN/'nhanes_cases').glob('*/complete.json'))),total=120,updated_unix=time.time()))
    except BaseException as exc:
        nc.atomic_json(RUN/'pipeline_failure.json',dict(error=repr(exc)));raise
    collect()


if __name__=='__main__':main()
