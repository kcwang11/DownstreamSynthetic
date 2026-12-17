"""Paired housing Remedy-3 extension; original code/models/results are read-only."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
import torch
from sklearn.model_selection import KFold
from Simulations.nhanes_design.context import atomic_json, seed
from Simulations.nhanes_design.nn_remedy import CANDIDATES, fit
from Simulations.real_data.data import RESULTS_DIRECTORY, load_california_housing_split
from Simulations.real_data.nuisance import coefficient_from_predictions
from Simulations.real_data.semisynthetic_housing_pilot import fingerprint

BASE = RESULTS_DIRECTORY
RUN = BASE/'nn_remedy_v1'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))


def tasks():
    result = []
    for row in read_csv(BASE/'paired_calibration_old_grid/paired_results_wide.csv'):
        exp, n, rep, m = row['experiment'], int(row['n']), int(row['replication']), int(row['m'])
        source = BASE/'paired_calibration_old_grid/cells'/f'{exp}_ddpm_n{n}_rep{rep}_m{m}.json'
        result.append(dict(experiment=exp, n=n, replication=rep, m=m, source=str(source), baseline=row))
    for m in [40000, 80000]:
        folder = BASE/f'semisynthetic_paired_m{m}'
        for row in read_csv(folder/'paired_results_wide.csv'):
            n, rep = int(row['n']), int(row['replication'])
            result.append(dict(experiment='semisynthetic', n=n, replication=rep, m=m,
                               source=str(folder/'cells'/f'ddpm_n{n}_rep{rep}.json'), baseline=row))
    assert len(result) == 720
    return result


def key(task):
    return f"{task['experiment']}_n{task['n']}_r{task['replication']}_m{task['m']}"


def prepare():
    RUN.mkdir(exist_ok=True)
    paths = [Path(__file__), Path(__file__).with_name('launch.py'),
             Path(__file__).parents[1]/'nhanes_design/nn_remedy.py']
    # Include the original housing sources, data split, population and baseline tables.
    paths += list((BASE.parent).glob('*.py'))
    paths += [BASE/'split_indices.npz', BASE/'semisynthetic_housing_pilot/population.pt']
    paths += [BASE/'paired_calibration_old_grid/paired_results_wide.csv']
    paths += [BASE/f'semisynthetic_paired_m{m}/paired_results_wide.csv' for m in [40000,80000]]
    protocol = dict(version=1, candidates=CANDIDATES, n=[500,2000,8000], replications=30,
                    observed_m='n,5n,20n', semisynthetic_m=[2000,10000,20000,40000,80000],
                    total_releases=720, targets=['X','Y'], cross_fitting=5,
                    tuning='Separate X/Y prediction MSE on two 3000/1000 splits; same six bounded-weight ReLU candidates as NHANES; no coefficient tuning.',
                    observed_development='First 4000 records in original reference partition, disjoint from all original observed training samples. These records were also available to historical generator fidelity evaluation; no new independent fidelity claim.',
                    semisynthetic_development='Fresh independent draws from the saved frozen population; no truth coefficients passed to fitting.',
                    pairing='Exact saved base-release hash required before NN analysis. Same ordinary analysis KFold seed. Original comparison estimates reused.',
                    unchanged='No generator fitting, calibration recomputation, W1 recomputation, or overwrite of original housing files.',
                    caveats=['Additional analysis after original results were available.',
                             'Finite architectures and projected Adam do not certify asymptotic approximation or global optimization error.'],
                    source_sha256={str(p):sha(p) for p in paths})
    path=RUN/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol: raise RuntimeError('Housing NN protocol changed; use a new run directory')
    else: atomic_json(path, protocol)
    assert len(tasks()) == 720


def initialize(threads):
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(threads)
    global LIMITS
    LIMITS=threadpool_limits(limits=threads)


def development(exp, split):
    if exp == 'observed':
        reference=load_california_housing_split(save_artifacts=False).reference
        order=np.random.default_rng(seed(1000,split)).permutation(4000)
        matrix=reference.matrix_xy_z()[order]
    else:
        population=torch.load(BASE/'semisynthetic_housing_pilot/population.pt', weights_only=False, map_location='cpu')
        matrix=population.generate(4000, seed(1001,split)).matrix_xy_z()
    return matrix[:3000],matrix[3000:]


def profile_worker(threads):
    initialize(threads)
    train,_=development('observed',0)
    index=np.random.default_rng(seed(1002)).integers(len(train),size=160000)
    matrix=train[index]; start=time.time()
    model=fit(matrix[:,2:],matrix[:,0],dict(CANDIDATES[-1],updates=120),seed(1003))
    assert np.isfinite(model.predict(matrix[:,2:])).all()
    print(json.dumps(dict(threads=threads,seconds=time.time()-start)),flush=True)


def profile():
    measurements=[]
    for threads in [1,2,4]:
        with (RUN/f'profile_{threads}.stdout.log').open('w') as out, (RUN/f'profile_{threads}.stderr.log').open('w') as err:
            child=subprocess.Popen([sys.executable,'-m','Simulations.housing_nn.launch','_profile','--threads',str(threads)],stdout=out,stderr=err)
            process=psutil.Process(child.pid); peak=0; cpu=0.
            while child.poll() is None:
                try:
                    tree=[process]+process.children(recursive=True)
                    peak=max(peak,sum(p.memory_info().rss for p in tree))
                    cpu=max(cpu,process.cpu_percent(interval=.1))
                except psutil.Error: pass
                time.sleep(.05)
            if child.returncode: raise RuntimeError(f'Housing NN resource probe failed: profile_{threads}.stderr.log')
        record=json.loads((RUN/f'profile_{threads}.stdout.log').read_text().strip().splitlines()[-1])
        measurements.append(dict(**record,peak_tree_rss_bytes=peak,peak_process_cpu_percent=cpu))
    memory=psutil.virtual_memory().available; physical=psutil.cpu_count(logical=False) or 1
    options=[]
    for record in measurements:
        per_job=math.ceil(1.5*(record['peak_tree_rss_bytes']+256*2**20))
        workers=min(max(1,math.floor(.75*physical)//record['threads']),math.floor(.70*memory/per_job))
        if workers: options.append(dict(threads=record['threads'],workers=workers,per_job_bytes=per_job,
                                       throughput=workers/record['seconds']))
    if not options: raise RuntimeError('Insufficient memory for measured housing NN instance')
    chosen=max(options,key=lambda x:x['throughput'])
    atomic_json(RUN/'resources.json',dict(measurements=measurements,chosen=chosen,measured_unix=time.time()))
    return chosen


def tuning_task(args):
    exp,target,candidate,split=args
    path=RUN/'tuning'/f'{exp}_t{target}_c{candidate}_s{split}.json'
    if path.exists(): return
    train,valid=development(exp,split)
    start=time.time()
    model=fit(train[:,2:],train[:,target],CANDIDATES[candidate],seed(1010,split,target))
    atomic_json(path,dict(experiment=exp,target=target,candidate=candidate,split=split,
                          validation_mse=float(np.mean((model.predict(valid[:,2:])-valid[:,target])**2)),
                          diagnostics=model.diagnostics,seconds=time.time()-start))


def analysis_task(task):
    name=key(task); destination=RUN/'cells'/f'{name}.json'
    if destination.exists(): return
    selected=json.loads((RUN/'selections_frozen.json').read_text())['contexts'][task['experiment']]['selected']
    source=json.loads(Path(task['source']).read_text())
    matrix=np.load(RUN/'releases'/f'{name}.npz')['matrix']
    from Simulations.real_data.data import TabularSample
    sample=TabularSample.from_matrix_xy_z(matrix)
    assert fingerprint(sample)==source['base_sample_sha256']
    predicted=np.empty((len(matrix),2)); diagnostics=[]
    fold_seed=int(source['ordinary_analysis_seed'])
    for fold,(train,valid) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for target in range(2):
            model=fit(matrix[train,2:],matrix[train,target],selected[target],fold_seed+2*fold+target+1)
            predicted[valid,target]=model.predict(matrix[valid,2:])
            diagnostics.append(dict(fold=fold,target=target,**model.diagnostics))
    beta=coefficient_from_predictions(sample,predicted[:,0],predicted[:,1])
    target=.25 if task['experiment']=='semisynthetic' else float(task['baseline']['beta_real'])
    atomic_json(destination,dict(experiment=task['experiment'],n=task['n'],replication=task['replication'],m=task['m'],
                                 estimate=beta,target_beta=target,error=beta-target,baseline=task['baseline'],
                                 base_sample_sha256=source['base_sample_sha256'],diagnostics=diagnostics,
                                 selection_sha256=sha(RUN/'selections_frozen.json')))


def dispatch(task):
    kind,args=task
    return tuning_task(args) if kind=='tune' else analysis_task(args)


def batches(stage, tasks_to_run, resources):
    remaining=list(tasks_to_run)
    while remaining:
        load=psutil.cpu_percent(interval=1)
        cores=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))
        workers=min(resources['workers'],cores//resources['threads'],
                    math.floor(.70*psutil.virtual_memory().available/resources['per_job_bytes']))
        if workers<1: time.sleep(5); continue
        batch,remaining=remaining[:workers],remaining[workers:]
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(batch),initializer=initialize,
                                                   initargs=(resources['threads'],)) as pool:
            list(pool.map(dispatch,batch))
        status(stage,remaining_tasks=len(remaining))


def tune():
    if (RUN/'selections_frozen.json').exists(): return
    resources=profile()
    batches('tuning',[('tune',(exp,t,c,s)) for exp in ['observed','semisynthetic']
                     for t in range(2) for c in range(6) for s in range(2)],resources)
    contexts={}
    for exp in ['observed','semisynthetic']:
        rows=[json.loads(p.read_text()) for p in sorted((RUN/'tuning').glob(f'{exp}_*.json'))]
        choices=[]
        for target in range(2):
            scores=[np.mean([r['validation_mse'] for r in rows if r['target']==target and r['candidate']==c]) for c in range(6)]
            choices.append(int(np.argmin(scores)))
        contexts[exp]=dict(selected_indices=choices,selected=[CANDIDATES[c] for c in choices],rows=rows)
    atomic_json(RUN/'selections_frozen.json',dict(contexts=contexts,protocol_sha256=sha(RUN/'protocol.json'),frozen_unix=time.time()))


def replay(chosen):
    assert torch.cuda.is_available(), 'Use housing_nn.launch with the original CUDA environment'
    torch.set_float32_matmul_precision('high');torch.set_num_threads(1)
    current=None;generator=None
    for index,task in enumerate(sorted(chosen,key=lambda t:(t['experiment'],t['n'],t['replication'],t['m']))):
        name=key(task); target=RUN/'releases'/f'{name}.npz'
        if target.exists(): continue
        group=(task['experiment'],task['n'],task['replication'])
        if group!=current:
            if generator is not None: del generator;torch.cuda.empty_cache()
            folder=BASE/'within_sample_ddpm_models' if task['experiment']=='observed' else BASE/'semisynthetic_ddpm_full/models'
            model_path=folder/f"n{task['n']}_rep{task['replication']}.pt"
            generator=torch.load(model_path,weights_only=False,map_location='cuda')['generator'];current=group
        source=json.loads(Path(task['source']).read_text())
        sample=generator.generate(task['m'],int(source['ordinary_release_seed']))
        digest=fingerprint(sample)
        if digest!=source['base_sample_sha256']:
            raise RuntimeError(f'Original release replay hash mismatch for {name}; refusing an unpaired comparison')
        target.parent.mkdir(exist_ok=True)
        temporary=target.with_suffix('.npz.tmp')
        with temporary.open('wb') as f: np.savez(f,matrix=sample.matrix_xy_z())
        os.replace(temporary,target)
        status('replaying_releases',replayed=len(list((RUN/'releases').glob('*.npz'))),total=720)


def report():
    groups={}
    for p in (RUN/'cells').glob('*.json'):
        row=json.loads(p.read_text()); baseline=row['baseline'];target=row['target_beta']
        estimates={name:float(value) for name,value in baseline.items()
                   if name.startswith('beta_') and name not in ['beta_calibrated_old_unpaired']}
        estimates['beta_constrained_nn']=row['estimate']
        for method,value in estimates.items():
            groups.setdefault((row['experiment'],row['n'],row['m'],method),[]).append(value-target)
    rows=[dict(zip(['experiment','n','m','method'],key),replications=len(errors),rmse=float(np.sqrt(np.mean(np.square(errors)))))
          for key,errors in sorted(groups.items())]
    if rows:
        with (RUN/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def status(stage,**details):
    atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**details))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','preflight','run','_profile'])
    parser.add_argument('--threads',type=int,default=1);args=parser.parse_args()
    if args.stage=='_profile': profile_worker(args.threads);return
    prepare()
    try:
        if args.stage=='prepare': return
        if args.stage=='preflight':
            replay(tasks()[:1]);atomic_json(RUN/'replay_preflight.json',dict(exact_hash_match=True,new_generator_fits=0));return
        status('starting');tune();replay(tasks())
        resources=profile();batches('evaluation',[('case',task) for task in tasks()
                                                if not (RUN/'cells'/f'{key(task)}.json').exists()],resources)
        report();status('complete',completed=720,total=720)
    except BaseException as error:
        status('failed',error=repr(error));raise


if __name__=='__main__': main()
