"""Evaluate saved conditional models against the paper's A5a criterion.

Integrate conditional pair W1 over the actual learned Z law (training-Z
resampling). Exact population conditional draws in semisynthetic evaluation;
explicitly approximate held-out-neighbor conditionals for observed data.
No fitting, no downstream beta-based model selection, and no joint W1 ranking.
"""
from pathlib import Path
import csv,json,time,hashlib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from .conditional_rough_benchmark import ROOT as SAVED, fingerprint
from .data import load_california_housing_split

ROOT=SAVED/'conditional_accuracy'
METHODS=('conditional_ddpm','conditional_ar','conditional_ar_rank')
REPS=(0,1)
ANCHORS=128
DRAWS=2
SIZES={'observed':128,'semisynthetic':512}
BASE=2026102808
def seed(*parts):return k._seed(BASE,*parts)
def w1(a,b):
    assert a.shape==b.shape and a.shape[1]==2
    costs=cdist(a,b,metric='cityblock')
    i,j=linear_sum_assignment(costs)
    return float(costs[i,j].mean())
def truth(pop,z,rng,count):
    f,g=pop.functions(z)
    x=f[:,None]+rng.uniform(-1.5,1.5,(len(z),count))
    y=.25*x+g[:,None]+rng.uniform(-.75,.75,(len(z),count))
    return np.stack((x,y),axis=-1)
def summarize(rows,proxy):
    summary=[]
    for experiment in ('observed','semisynthetic'):
        neighborhoods=(64,128,256) if experiment=='observed' else (0,)
        for neighborhood in neighborhoods:
            for method in METHODS:
                rr=[r for r in rows if r['experiment']==experiment and r['neighbors']==neighborhood and r['method']==method]
                if not rr:continue
                per_rep=[np.mean([r['w1'] for r in rr if r['replication']==rep]) for rep in REPS]
                summary.append(dict(experiment=experiment,method=method,neighbors=neighborhood,
                    mean_conditional_w1=float(np.mean(per_rep)),rep0_conditional_w1=float(per_rep[0]),
                    rep1_conditional_w1=float(per_rep[1]),reference_pair_w1=float(np.mean([r['reference_pair_w1'] for r in rr])),
                    replications=2,anchors=ANCHORS,draws=DRAWS,conditional_records=SIZES[experiment],
                    reference='held-out-neighbor empirical proxy' if experiment=='observed' else 'exact population conditional draws'))
    return summary

def main():
    assert torch.cuda.is_available()
    torch.set_default_dtype(torch.float32);torch.set_float32_matmul_precision('high')
    ROOT.mkdir(exist_ok=True);(ROOT/'cells').mkdir(exist_ok=True)
    config=dict(base_seed=BASE,methods=METHODS,replications=REPS,anchors=ANCHORS,draws=DRAWS,conditional_sample_sizes=SIZES,
        metric='E_{Z~learned P_Z} W1(P0_XY|Z, learned P_XY|Z), with |dx|+|dy|; empirical equal-weight exact assignment within each Z; never pool Z',
        z_measure='Actual generated Z law: uniform resampling of saved training-Z rows, with replacement; same anchors across candidates',
        observed='Proxy only: 64/128/256 nearest held-out records in normalized Euclidean Z, resampled to 128 pairs. Same references for every model. Neighborhood bias and finite-sample error remain.',
        semisynthetic='Exact frozen population functions/noise used only to draw reference conditionals at fixed Z; no fitting or tuning',
        uncertainty='Two training replications; anchor variability does not replace training replication uncertainty',
        validation='Same exact Z values within every conditional comparison; separate reference-reference empirical W1; no model fitting')
    if (ROOT/'config.json').exists():assert json.loads((ROOT/'config.json').read_text())==json.loads(json.dumps(config))
    else:k._write_json_atomic(ROOT/'config.json',config)
    started=time.time();rows=[];times=[]
    full=load_california_housing_split(save_artifacts=False).full
    indices=np.load(k.RESULTS_DIRECTORY/'original_ddpm_heldout/evaluation_indices.npz')
    pop=s.population()
    print(json.dumps(dict(event='start',config=config)),flush=True)
    for exp_i,experiment in enumerate(('observed','semisynthetic')):
        count=SIZES[experiment]
        for rep in REPS:
            training=(full.z[indices[f'train_n8000_rep{rep}']] if experiment=='observed' else
                torch.load(k.RESULTS_DIRECTORY/'semisynthetic_ddpm_full/contexts'/f'n8000_rep{rep}.pt',weights_only=False).real.z)
            anchor_indices=np.random.default_rng(seed(exp_i,rep,1)).integers(8000,size=ANCHORS)
            z=training[anchor_indices]
            # These draws exactly match how each saved conditional generator obtains Z.
            np.savez_compressed(ROOT/f'{experiment}_rep{rep}_anchors.npz',training_indices=anchor_indices,z=z)
            neighborhoods=(64,128,256) if experiment=='observed' else (0,)
            if experiment=='observed':
                pool=indices[f'heldout_rep{rep}']
                assert not set(pool)&set(indices[f'train_n8000_rep{rep}'])
                distances=cdist(z,full.z[pool])
                order=np.argsort(distances,axis=1)[:,:256]
                pairs=np.column_stack((full.x[pool],full.y[pool]))
            refs={};others={};reference_metrics={}
            for neighbors in neighborhoods:
                for draw in range(DRAWS):
                    rng=np.random.default_rng(seed(exp_i,rep,neighbors,draw,2))
                    if experiment=='semisynthetic':
                        real=truth(pop,z,rng,count);other=truth(pop,z,rng,count)
                    else:
                        # Identical local-reference draws for every candidate;
                        # match reference size across neighborhoods.
                        a=rng.integers(neighbors,size=(ANCHORS,count))
                        b=rng.integers(neighbors,size=(ANCHORS,count))
                        real=pairs[np.take_along_axis(order,a,axis=1)]
                        other=pairs[np.take_along_axis(order,b,axis=1)]
                    refs[neighbors,draw]=real;others[neighbors,draw]=other
                    reference_metrics[neighbors,draw]=[w1(a,b) for a,b in zip(real,other)]
            for method in METHODS:
                file=ROOT/'cells'/f'{experiment}_{method}_rep{rep}.json'
                if file.exists():
                    saved=json.loads(file.read_text());rows.extend(saved['rows']);times.append(saved['seconds']);continue
                t=time.perf_counter()
                model_file=SAVED/'models'/f'{experiment}_{method}_rep{rep}.pt'
                before=hashlib.sha256(model_file.read_bytes()).hexdigest()
                model=torch.load(model_file,weights_only=False)['generator']
                assert np.array_equal(model.training_z,training)
                model_rows=[]
                for draw in range(DRAWS):
                    repeated=np.repeat(z,count,axis=0)
                    generated=model.given_z(repeated,seed(exp_i,rep,draw,3))
                    assert np.array_equal(generated.z,repeated)
                    xy=np.column_stack((generated.x,generated.y)).reshape(ANCHORS,count,2)
                    assert np.isfinite(xy).all()
                    for neighbors in neighborhoods:
                        values=[w1(a,b) for a,b in zip(refs[neighbors,draw],xy)]
                        for anchor,(value,baseline) in enumerate(zip(values,reference_metrics[neighbors,draw])):
                            model_rows.append(dict(experiment=experiment,replication=rep,method=method,neighbors=neighbors,
                                draw=draw,anchor=anchor,w1=value,reference_pair_w1=baseline))
                assert hashlib.sha256(model_file.read_bytes()).hexdigest()==before
                seconds=time.perf_counter()-t
                k._write_json_atomic(file,dict(seconds=seconds,model_sha256=before,rows=model_rows))
                rows.extend(model_rows);times.append(seconds)
                print(json.dumps(dict(event='conditional_evaluation_complete',experiment=experiment,replication=rep,method=method,seconds=seconds)),flush=True)
                del model
    expected=2*len(METHODS)*ANCHORS*DRAWS*4
    assert len(rows)==expected and len({(r['experiment'],r['replication'],r['method'],r['neighbors'],r['draw'],r['anchor']) for r in rows})==expected
    summary=summarize(rows,True)
    k._write_csv_atomic(ROOT/'conditional_w1_raw.csv',rows)
    k._write_csv_atomic(ROOT/'summary.csv',summary)
    report=dict(status='complete',wall_seconds=time.time()-started,new_fits=0,models_evaluated=12,comparisons=len(rows),
        all_finite=all(np.isfinite(r['w1']) for r in rows),models_unchanged=True,summary=summary,
        caveat='Semisynthetic scores estimate A5a with exact reference draws; observed scores use local heldout approximations and cannot establish true conditional accuracy. No finite benchmark proves an asymptotic guarantee.')
    k._write_json_atomic(ROOT/'report.json',report)
    print(json.dumps(dict(event='complete',wall_seconds=report['wall_seconds'],summary=summary)),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
