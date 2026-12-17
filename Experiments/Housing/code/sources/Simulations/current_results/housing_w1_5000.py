"""Housing full-size empirical transport, without changing fitted models or coefficients."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
from pathlib import Path
import subprocess
import time
import numpy as np
from . import conditional_diffusion_common as c
from . import housing_ddpm_full30 as original

RUN=c.ROOT/'housing_w1_5000_20261124/run_v1'
SOURCE=original.RUN
BASE=original.BASE
CASES=original.CASES


def key(n,r):return original.key(n,r)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'protocol.json').exists():return
    sources=[Path(__file__),c.ROOT/'housing_w1_5000_report.py']
    protected=[SOURCE/x for x in ['summary.json','selections_frozen.json','result_overrides.json','verification.json']]
    protected += [c.ROOT/'current_nhanes_remedy1_manifest.json']
    inputs=[BASE/'fidelity_references'/f'{key(n,r)}.npz' for n,r in CASES]
    inputs += [SOURCE/'analysis'/f'{key(n,r)}.json' for n,r in CASES]
    inputs += [BASE/'diagnostics/joint_ddpm'/f'{key(n,r)}.json' for n,r in CASES]
    for path in [RUN/'before',RUN/'source_snapshot',RUN/'cases',RUN/'logs']:path.mkdir(exist_ok=True)
    for path in sources:
        import shutil
        shutil.copy2(path,RUN/'source_snapshot'/path.name)
    c.atomic(RUN/'protocol.json',dict(scope='Housing only,90 original paired fits,30 per n500/2000/8000. Recompute W1 for baseline joint DDPM,selected original residual conditional DDPM,and its marginalZ DDPM. No fitting or new sampling.',
        reference='Existing full5000-record reference from conditional_autonomous/full30_v16/fidelity_references. Identical real reference for all three model components and all three generated subsamples within each fit. Main Housing W1 column now uses exactly the same joint-test values.',
        sampling='Three5000-record subsets of each saved20000-record diagnostic sample. First subset exactly reuses the preexisting full-test fidelity indices. Other subsets use fixed fresh index seeds,shared across the three components. All5000reference records are used in every comparison.',
        training='Use every distinct training record when n<5000;otherwise use5000distinct training records,with the same real-training indices across generators/components in each draw. Uniform mass1/n_train and1/5000. Never inflate the real training sample by resampling.',
        metric='Exact POT balanced optimal transport with uniform empirical weights;full-record cost abs(X-Xprime)+abs(Y-Yprime)+Euclidean normalizedZ;Z-only costEuclidean normalizedZ. numThreads1,numItermax10000000.',
        interpretation='At n500/2000,the training and test real sample sizes differ. The corresponding differences are descriptive and are not judged using the old matched500W1 gap20percent control. Earlier matched500diagnostics are retained separately. Native denoising,C_T,recording matches,and coefficient results are unchanged.',
        old_main_reference='The old main5000evaluation used an earlier heldout pool and fresh generator draws. Both main and diagnostic tables now use the current full5000reference and the same saved generated subsets. No claim of untouched hyperparameter validation is made.',
        sources_sha256={str(x):c.sha(x) for x in sources},input_sha256={str(x):c.sha(x) for x in inputs},protected_sha256={str(x):c.sha(x) for x in protected if x.exists()},started_unix=time.time()))


def transport(first,second,z_only=False):
    import ot
    from scipy.spatial.distance import cdist
    start=time.perf_counter();cost=cdist(first,second) if z_only else cdist(first[:,2:],second[:,2:])
    if not z_only:
        for j in range(0,len(first),128):
            stop=min(j+128,len(first));cost[j:stop]+=abs(first[j:stop,0,None]-second[None,:,0]);cost[j:stop]+=abs(first[j:stop,1,None]-second[None,:,1])
    assert np.isfinite(cost).all();mass1=np.full(len(first),1/len(first));mass2=np.full(len(second),1/len(second))
    value,info=ot.emd2(mass1,mass2,cost,numThreads=1,numItermax=10000000,log=True)
    assert info['result_code']==1 and info['warning'] is None and np.isfinite(value),info
    return float(value),time.perf_counter()-start


def evaluate(n,r):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        k=key(n,r);out=RUN/'cases'/f'{k}.json'
        if out.exists():return
        started=time.time();anchor=c.read(BASE/'diagnostics/joint_ddpm'/f'{k}.json');train,_,_=c.data(0,n,r);reference=np.load(BASE/'fidelity_references'/f'{k}.npz')['reference'];assert len(reference)==5000
        meta=c.read(BASE/'fidelity_references'/f'{k}.json');assert not set(meta['reference_indices']).intersection(meta['training_indices'])
        with np.load(Path(anchor['source'])) as arrays:joint=arrays['generated'].copy()
        assert c.sha(anchor['source'])==anchor['source_sha256']
        with np.load(SOURCE/'models'/k/'draws.npz') as arrays:conditional=arrays['generated'].copy()
        with np.load(SOURCE/'Z'/k/'draws.npz') as arrays:marginal=arrays['diagnostic'].copy()
        np.testing.assert_array_equal(conditional[:,2:],marginal);assert joint.shape==conditional.shape==(20000,5)
        row=dict(n=n,replication=r,real_test_records=5000,generated_records_per_comparison=5000,real_train_records=min(n,5000),draws=3,components={},source_joint_sha256=c.sha(anchor['source']),source_conditional_sha256=c.sha(SOURCE/'models'/k/'draws.npz'),source_Z_sha256=c.sha(SOURCE/'Z'/k/'draws.npz'))
        selections=[]
        for draw in range(3):
            qi=np.array(anchor['fidelity_generated_indices'],dtype=int) if draw==0 else np.random.default_rng(c.seed(2026112451,n,r,draw)).choice(20000,5000,replace=False)
            ti=np.arange(n) if n<5000 else np.random.default_rng(c.seed(2026112452,n,r,draw)).choice(n,5000,replace=False)
            assert len(qi)==len(set(qi))==5000;selections.append(dict(generated_indices=qi.tolist(),training_indices=ti.tolist()))
            for name,q in [('joint_ddpm',joint),('conditional',conditional),('Z_DDPM',marginal)]:
                destination=row['components'].setdefault(name,dict(train_draws=[],test_draws=[],solve_seconds=0.))
                a,b=train[ti],reference
                if name=='Z_DDPM':a,b=a[:,2:],b[:,2:]
                tw,seconds=transport(a,q[qi],name=='Z_DDPM');destination['train_draws'].append(tw);destination['solve_seconds']+=seconds
                if name=='joint_ddpm' and draw==0:vw=anchor['full_test_w1'];seconds=0.
                else:vw,seconds=transport(b,q[qi],name=='Z_DDPM')
                destination['test_draws'].append(vw);destination['solve_seconds']+=seconds
        for value in row['components'].values():value.update(train_w1=float(np.mean(value['train_draws'])),test_w1=float(np.mean(value['test_draws'])))
        row.update(selections=selections,seconds=time.time()-started);c.atomic(out,row)


def worker(case):
    n,r=case
    with (RUN/'logs'/f'{key(n,r)}.log').open('a',encoding='utf8') as log:subprocess.run([c.CPU,'-u','-m','Simulations.current_results.housing_w1_5000','case',str(n),str(r)],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run():
    prepare();start=time.time()
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        tasks=[pool.submit(worker,t) for t in CASES if not (RUN/'cases'/f'{key(*t)}.json').exists()]
        for future in cf.as_completed(tasks):
            future.result();count=len(list((RUN/'cases').glob('*.json')));elapsed=time.time()-start
            value=dict(completed=count,total=90,percent=100*count/90,elapsed_seconds=elapsed,estimated_remaining_seconds=elapsed*(90-count)/max(count,1),updated_unix=time.time());c.atomic(RUN/'status.json',value);print(value,flush=True)
    assert len(list((RUN/'cases').glob('*.json')))==90
    spec=c.read(RUN/'protocol.json')
    for field in ['sources_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==h for path,h in spec[field].items()),field
    c.atomic(RUN/'computation_complete.json',dict(passed=True,cases=90,replicates_per_n=30,all_test_comparisons_5000vs5000=True,new_fits=0,completed_unix=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','case']);parser.add_argument('values',nargs='*',type=int);args=parser.parse_args();run() if args.phase=='run' else evaluate(*args.values)
