"""Paired original/revised conditional diagnostics with selection-excluded tests."""
from __future__ import annotations
import argparse
import json
import time
import joblib
import numpy as np

from . import conditional_retune as run
from . import conditional_memorization as old
from Simulations.real_data.data import load_california_housing_split
from Simulations.real_data.observed_memorization_w1 import exact_w1
from Simulations.real_data.published_copying import partition, reference_score, verify_reference
from Simulations.real_data.recording_precision_lookup import physical, interval_mask, PROFILES

OUTPUT = run.RUN/'diagnostics'


def real_records(g,n,rep):
    dataset,outcome = run.GROUPS[g]
    train,test,_,other,source = old.arrays(dataset,outcome,n,rep)
    if dataset != 'housing':
        return train,test,other,dict(source=str(source),source_sha256=run.sha(source))
    reserve = run.read(run.RUN/'protocol.json')['reserved']['housing_development_indices']
    manifest = run.read(old.OLD/'ddpm_copying_full/manifest.json')
    row = next(r for r in manifest if (r['experiment'],r['n'],r['replication'])==('housing',n,rep))
    full = load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    excluded = np.union1d(reserve,row['train_indices'])
    pool = np.setdiff1d(np.arange(len(full)),excluded)
    ids = np.random.default_rng(run.seed(40,n,rep)).choice(pool,8192,replace=False)
    assert not set(ids)&set(excluded)
    return train,full[ids[:4096]],full[ids[4096:]],dict(source='Published Housing cohort; exclude real training IDs and entire development reserve',
        test_indices=ids.tolist(),train_indices=row['train_indices'],development_indices=reserve)


def load_model(g,n,rep,baseline,train):
    dataset,outcome = run.GROUPS[g]
    if baseline or n==8000:
        return old.load_generator(dataset,outcome,n,rep,train)
    path = run.RUN/'models'/run.key(g,n,rep)/'conditional.joblib'
    return joblib.load(path),path


def evaluate(task):
    g,n,rep = task
    dataset,outcome = run.GROUPS[g]
    folder = OUTPUT/'cases'/old.label((dataset,outcome,n,rep))
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists(): return run.read(folder/'metrics.json')
    start = time.time()
    train,test,other,provenance = real_records(g,n,rep)
    heldout = np.concatenate((test,other))
    loc,scale = train.mean(0),train.std(0)
    scale = np.where(scale>1e-8,scale,1.)
    a,b = (train-loc)/scale,(test-loc)/scale
    partitions = run.read(old.OLD/'published_copying_observed/partitions.json')
    previous = next(r for r in partitions if (r['stage'],r['dataset'],r['outcome'],r['n'],r['replication'])==('original',dataset,outcome,n,rep))
    km,tl,pl,history = partition(a,b,previous['seed'])
    generation_seed = old.seed(g,n,rep,0)
    records = []
    for baseline in [True,False]:
        target = folder/'baseline' if baseline else folder
        target.mkdir(exist_ok=True)
        if (target/'metrics.json').exists():
            records.append(run.read(target/'metrics.json')); continue
        if not baseline and n==8000:
            record = dict(records[0],baseline=False,reused_model=True)
            nc = old.nc
            # Identical models/data/seeds: reuse already computed diagnostics.
            record['samples_source'] = str(folder/'baseline/samples.npz')
            nc.atomic_json(target/'metrics.json',record)
            records.append(record);continue
        generator,path = load_model(g,n,rep,baseline,train)
        q = old.draw(generator,dataset,20000,generation_seed)
        tm,tn = old.losses(generator,dataset,train)
        vm,vn = old.losses(generator,dataset,heldout)
        c = (q-loc)/scale
        ct = [reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(c,10)]
        w = []
        for j in range(3):
            ix = [np.random.default_rng(old.seed(g,n,rep,10+j,i)).choice(len(x),500,replace=False) for i,x in enumerate((train,test,q))]
            t,p,z = [x[i] for x,i in zip((train,test,q),ix)]
            w.append(dict(train_w1=exact_w1(t,z,dataset),test_w1=exact_w1(p,z,dataset),indices=[i.tolist() for i in ix]))
        tp,hp,qp = [physical(x,dataset,outcome) for x in (train,heldout,q)]
        counts = {key:dict(generated=int(interval_mask(tp,qp,dataset,outcome,factor).sum()),
                            heldout=int(interval_mask(tp,hp,dataset,outcome,factor).sum())) for key,factor in PROFILES.items()}
        k = 2 if dataset=='housing' else 3
        zset = set(map(tuple,train[:,k:]))
        assert all(tuple(z) in zset for z in q[:,k:])
        sample = target/'samples.npz'
        np.savez_compressed(sample,generated=q,train_mse=tm,test_mse=vm,train_nll=tn,test_nll=vn)
        record = dict(dataset=dataset,outcome=outcome,n=n,replication=rep,baseline=baseline,reused_model=n==8000,
            train_mse=float(tm.mean()),test_mse=float(vm.mean()),relative_mse_gap_percent=float(100*(vm.mean()/tm.mean()-1)),
            train_nll=float(tn.mean()),test_nll=float(vn.mean()),nll_gap=float(vn.mean()-tn.mean()),
            train_mse_by_factor=tm.mean(0).tolist(),test_mse_by_factor=vm.mean(0).tolist(),
            train_nll_by_factor=tn.mean(0).tolist(),test_nll_by_factor=vn.mean(0).tolist(),
            train_w1=float(np.mean([r['train_w1'] for r in w])),test_w1=float(np.mean([r['test_w1'] for r in w])),
            ct_mean=float(np.mean(ct)),ct_draws=ct,partition_seed=previous['seed'],partition_cells=km.n_clusters,partition_history=history,
            tolerance_matches=counts['primary']['generated'],generated_records_searched=len(q),
            heldout_tolerance_matches=counts['primary']['heldout'],heldout_records_searched=len(heldout),tolerance_sensitivity=counts,
            generated_training_z_fraction=1.,heldout_training_z_fraction=float(np.mean([tuple(z) in zset for z in heldout[:,k:]])),
            model_path=str(path),model_sha256=run.sha(path),training_sha256=old.fingerprint(train),test_sha256=old.fingerprint(heldout),
            samples_sha256=run.sha(sample),samples_source=str(sample),generation_seed=generation_seed,w1_sampling=w,
            selection_sha256=run.sha(run.RUN/'selections_frozen.json'),real_reference_provenance=provenance,seconds=time.time()-start)
        old.nc.atomic_json(target/'metrics.json',record)
        records.append(record)
    return records[-1]


def report():
    # Reuse the previously checked formatting and pooling definitions verbatim.
    old.RUN = OUTPUT
    summary = old.summarize()
    before_after = []
    for g,(dataset,outcome) in enumerate(run.GROUPS):
        for n in [500,2000,8000]:
            b = [run.read(OUTPUT/'cases'/old.label((dataset,outcome,n,r))/'baseline/metrics.json') for r in range(30)]
            a = next(x for x in summary if (x['dataset'],x['outcome'],x['n'])==(dataset,outcome,n))
            row = dict(dataset=dataset,outcome=outcome,n=n,models=30)
            for name in ['train_mse','test_mse','relative_mse_gap_percent','train_nll','test_nll','train_w1','test_w1','ct_mean']:
                row['before_'+name] = float(np.mean([r[name] for r in b]))
                row['after_'+name] = a[name]
            row['before_tolerance_matches'] = sum(r['tolerance_matches'] for r in b)
            row['after_tolerance_matches'] = a['tolerance_matches']
            before_after.append(row)
    old.write_csv(OUTPUT/'tables/conditional_memorization_before_after.csv',before_after)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command',choices=['pilot','run','report'])
    p.add_argument('--workers',type=int,default=10)
    args = p.parse_args()
    run.initialize();verify_reference()
    if args.command=='pilot': print(json.dumps(evaluate((0,500,0))),flush=True)
    elif args.command=='run':
        tasks = [(g,n,r) for g in range(3) for n in [500,2000,8000] for r in range(30)]
        run.batch(4,tasks,evaluate,args.workers,lambda t:OUTPUT/'cases'/old.label((*run.GROUPS[t[0]],t[1],t[2]))/'metrics.json')
        report()
        old.nc.atomic_json(OUTPUT/'complete.json',dict(models=270,new_models=180,paired_baselines=270,summary_rows=9,status='complete'))
    else: report()


if __name__=='__main__': main()
