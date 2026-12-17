"""NHANES W1 evaluation on the full4000-record holdout; no model refitting."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from . import conditional_diffusion_common as c
from . import nhanes_balanced_ddpm_full30 as prior

RUN=c.ROOT/'nhanes_w1_4000_20261124/run_v1'
SELECTION=c.ROOT/'current_nhanes_remedy1_manifest.json'
SOURCE=Path(c.read(SELECTION)['run'])
BASE=prior.p.REFERENCE
CASES=[(g,n,r) for g in [1,2] for n in [500,2000,8000] for r in range(30)]
SIZE=4000


def key(*case):return prior.p.key(*case)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'protocol.json').exists():return
    assert SOURCE==prior.RUN and c.read(SOURCE/'final_complete.json')['passed']
    for name in ['cases','logs','source_snapshot']: (RUN/name).mkdir(exist_ok=True)
    sources=[c.ROOT/name for name in ['nhanes_w1_4000.py','nhanes_w1_4000_report.py','nhanes_w1_4000_finalize.py']]
    for f in sources:shutil.copy2(f,RUN/'source_snapshot'/f.name)
    inputs=[SELECTION,SOURCE/'summary.json',SOURCE/'actual_balanced_settings.json',SOURCE/'result_overrides.json',c.SIM/'nhanes_design/cohort_manifest.json']
    inputs += [BASE/'fidelity_references'/f'{key(*case)}.npz' for case in CASES]
    inputs += [SOURCE/'analysis'/f'{key(*case)}.json' for case in CASES]
    inputs += [BASE/'diagnostics/joint_ddpm'/f'{key(*case)}.json' for case in CASES]
    protected=[c.ROOT/'current_housing_w1_manifest.json',c.ROOT/'current_remedy1_manifest.json',c.SIM.parent/'current_working_draft.tex']
    c.atomic(RUN/'protocol.json',dict(scope='NHANES HDL and SBP,30original paired replicates per n500/2000/8000. Use the selected previous balanced Remedy1,not its longer-training experiment.',
        user_choice='4000synthetic versus4000real,after verifying NHANES has only4000dedicated heldout records. Do not use development records or duplicate real rows to claim5000observations.',
        sampling='Use all4000saved heldout records in every test comparison. Average three4000-record subsets of each saved20000-record diagnostic sample. Draw0reuses exact preexisting full-fidelity indices;draws1/2use seeded distinct-row selections. Joint,residual conditional,and marginalZ models share sample-index selections and real references within each case.',
        training='Use all distinct n training rows when n<4000;otherwise use4000distinct rows. The same training indices apply to all components. Uniform empirical weights1/n_train and1/4000;no bootstrap inflation.',
        metric='W1,exact POT balanced optimal transport. Unsquared costEuclidean(BMI,waist)+abs(outcome difference)+Euclidean(normalizedZ). Z-only uses unsquared Euclidean distance. No squaring or square root of the transport objective. ot.emd2 is the cost-returning API,not an order2metric.',
        retained='All generator weights,boosted means,downstream coefficients,native denoisingMSE,publishedCT,andrecording-tolerance matches remain unchanged. No training or new generation. Preserve original500-record matched diagnostics separately.',
        interpretation='At n500/2000,the real training and heldout empirical sample sizes differ. The old matched500gap control is not applied to these full-size values. Main jointW1 is exactly the same value as the diagnostic jointtestW1. No model selection uses the new evaluation.',
        source_sha256={str(x):c.sha(x) for x in sources},input_sha256={str(x):c.sha(x) for x in inputs},protected_sha256={str(x):c.sha(x) for x in protected if x.exists()},started_unix=time.time()))


def transport(first,second,z_only=False):
    import ot
    from scipy.spatial.distance import cdist
    started=time.perf_counter();cost=cdist(first,second) if z_only else cdist(first[:,3:],second[:,3:])
    if not z_only:
        for start in range(0,len(first),128):
            stop=min(start+128,len(first));cost[start:stop]+=cdist(first[start:stop,:2],second[:,:2]);cost[start:stop]+=abs(first[start:stop,2,None]-second[None,:,2])
    assert np.isfinite(cost).all();a=np.full(len(first),1/len(first));b=np.full(len(second),1/len(second))
    value,info=ot.emd2(a,b,cost,numThreads=1,numItermax=10000000,log=True)
    assert info['result_code']==1 and info['warning'] is None and np.isfinite(value),info
    return float(value),time.perf_counter()-started


def evaluate(g,n,r):
    from threadpoolctl import threadpool_limits
    from Simulations.nhanes_design import context as nc
    with threadpool_limits(1):
        k=key(g,n,r);path=RUN/'cases'/f'{k}.json'
        if path.exists():return
        started=time.time();anchor=c.read(BASE/'diagnostics/joint_ddpm'/f'{k}.json');train,test,other=c.data(g,n,r);reference=np.load(BASE/'fidelity_references'/f'{k}.npz')['reference'];np.testing.assert_array_equal(reference,np.vstack((test,other)));assert reference.shape==(4000,21)
        cohort=nc.load_data();order=np.random.default_rng(nc.seed(70,r)).permutation(cohort['pool']);np.testing.assert_array_equal(train,nc.values(cohort,order[:n],g-1));assert not np.intersect1d(order[:n],cohort['holdout']).size
        dtype=np.dtype((np.void,21*8));left=np.sort(np.ascontiguousarray(reference).view(dtype).ravel());right=np.sort(np.ascontiguousarray(nc.values(cohort,cohort['holdout'],g-1)).view(dtype).ravel());np.testing.assert_array_equal(left,right)
        with np.load(anchor['source']) as data:joint=data['generated'].copy()
        assert c.sha(anchor['source'])==anchor['source_sha256']
        with np.load(SOURCE/'models'/k/'draws.npz') as data:conditional=data['generated'].copy()
        zpath=SOURCE/'Z'/prior.p.zkey(n,r)/f'draws_g{g}.npz'
        with np.load(zpath) as data:marginal=data['diagnostic'].copy()
        np.testing.assert_array_equal(conditional[:,3:],marginal);assert joint.shape==conditional.shape==(20000,21)
        result=dict(g=g,outcome=prior.p.OUTCOMES[g],n=n,replication=r,train_records=min(n,SIZE),test_records=SIZE,generated_records_per_comparison=SIZE,draws=3,components={},selections=[],source_conditional_sha256=c.sha(SOURCE/'models'/k/'draws.npz'),source_joint_sha256=anchor['source_sha256'],source_Z_sha256=c.sha(zpath),all_original_holdout_records_verified=True)
        for j in range(3):
            qi=np.array(anchor['fidelity_generated_indices'],dtype=int) if j==0 else np.random.default_rng(c.seed(2026112471,g,n,r,j)).choice(20000,SIZE,replace=False)
            ti=np.arange(n) if n<SIZE else np.random.default_rng(c.seed(2026112472,n,r,j)).choice(n,SIZE,replace=False)
            assert len(qi)==len(set(qi))==SIZE;result['selections'].append(dict(generated_indices=qi.tolist(),training_indices=ti.tolist()))
            for family,q in [('joint_ddpm',joint),('conditional',conditional),('Z_DDPM',marginal)]:
                row=result['components'].setdefault(family,dict(train_draws=[],test_draws=[],solve_seconds=0.));a,b=train[ti],reference
                if family=='Z_DDPM':a,b=a[:,3:],b[:,3:]
                value,seconds=transport(a,q[qi],family=='Z_DDPM');row['train_draws'].append(value);row['solve_seconds']+=seconds
                if family=='joint_ddpm' and j==0:value=anchor['full_test_w1'];seconds=0.
                else:value,seconds=transport(b,q[qi],family=='Z_DDPM')
                row['test_draws'].append(value);row['solve_seconds']+=seconds
        for row in result['components'].values():row.update(train_w1=float(np.mean(row['train_draws'])),test_w1=float(np.mean(row['test_draws'])))
        result['seconds']=time.time()-started;c.atomic(path,result)


def worker(case):
    with (RUN/'logs'/f'{key(*case)}.log').open('a',encoding='utf8') as log:subprocess.run([c.CPU,'-u','-m','Simulations.current_results.nhanes_w1_4000','case',*map(str,case)],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run():
    prepare();started=time.time()
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        futures=[pool.submit(worker,t) for t in CASES if not (RUN/'cases'/f'{key(*t)}.json').exists()]
        for future in cf.as_completed(futures):
            future.result();count=len(list((RUN/'cases').glob('*.json')));elapsed=time.time()-started;status=dict(completed=count,total=180,percent=100*count/180,elapsed_seconds=elapsed,estimated_remaining_seconds=elapsed*(180-count)/max(count,1),updated_unix=time.time());c.atomic(RUN/'status.json',status);print(status,flush=True)
    assert len(list((RUN/'cases').glob('*.json')))==180
    spec=c.read(RUN/'protocol.json')
    for label in ['source_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==h for path,h in spec[label].items()),label
    c.atomic(RUN/'computation_complete.json',dict(passed=True,cases=180,replications_per_outcome_per_n=30,all_test_comparisons_4000vs4000=True,new_fits=0,new_generation=0,completed_unix=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','case']);parser.add_argument('values',nargs='*',type=int);args=parser.parse_args();run() if args.phase=='run' else evaluate(*args.values)
