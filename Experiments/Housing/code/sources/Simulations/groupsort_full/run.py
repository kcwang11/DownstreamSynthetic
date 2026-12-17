"""270 observed-data Remedy3 GroupSort cases; old tuning, new batch1024."""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import joblib
import numpy as np
import psutil
import torch
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from Simulations.nhanes_design.context import atomic_json,seed
from .model import fit,predict,STOP_RULE

ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent
RUN = ROOT/'results'
PRIOR = SIM/'groupsort_pilot/run_v2/results'
HOUSING = SIM/'real_data/results'
NHANES = SIM/'nhanes_design/run_v1'
RELU = SIM/'nn_frozen_extension/run_v1/cells'
DEVICE = 'cpu'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def initialize(device='cpu'):
    global DEVICE,LIMITS
    DEVICE = device
    LIMITS = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def settings():
    choices = read(PRIOR/'selections_frozen.json')['choices']
    for choice in choices.values():
        choice['config'] = dict(choice['config'],batch_size=1024)
    return choices


def preflight(args):
    target,start = args
    path = RUN/'preflight'/f'{target}_s{start}.json'
    if path.exists():
        return read(path)
    choice = settings()[target]
    data = np.load(PRIOR/'development'/f'{target}.npz')
    net,diag = fit(data['fit_z'],data['fit_y'],choice['config'],seed(2810,start),
                   choice['frozen_updates'],validate=True)
    auto_state = diag.pop('_auto_state')
    full_mse = float(np.mean((predict(net,data['valid_z'])-data['valid_y'])**2))
    net.load_state_dict(auto_state)
    auto_mse = float(np.mean((predict(net,data['valid_z'])-data['valid_y'])**2))
    row = dict(target=target,start=start,fixed_budget_mse=full_mse,automatic_mse=auto_mse,
               diagnostics=diag,config=choice['config'])
    atomic_json(path,row)
    return row


def select_stopping(rows):
    selected = {}
    for target in settings():
        rr = [r for r in rows if r['target']==target]
        fixed = float(np.mean([r['fixed_budget_mse'] for r in rr]))
        auto = float(np.mean([r['automatic_mse'] for r in rr]))
        passed = auto<=1.01*fixed and all(r['automatic_mse']<=1.03*r['fixed_budget_mse'] for r in rr)
        selected[target] = dict(enabled=bool(passed),fixed_budget_mse=fixed,automatic_mse=auto,
                                percent_change=100*(auto/fixed-1),
                                executed_updates=[r['diagnostics']['auto_executed_updates'] for r in rr])
    atomic_json(RUN/'stopping_decision.json',dict(rule=STOP_RULE,decisions=selected,
                acceptance='Mean development validation MSE no more than1% worse; neither start more than3% worse.',
                validation='Two starts per response; same2400 fit and1000 development comparison observations.'))
    print('AUTOMATIC STOPPING '+json.dumps(selected),flush=True)
    return selected


def case_name(args):
    dataset,outcome,n,rep = args
    return f'{dataset}_o{outcome}_n{n}_r{rep}_m{20*n}'


def release(args):
    dataset,outcome,n,rep = args
    m = 20*n
    name = case_name(args)
    old = read(RELU/f'{name}.json')
    if dataset=='housing':
        file = HOUSING/'nn_remedy_v1/releases'/f'observed_n{n}_r{rep}_m{m}.npz'
        matrix = np.load(file)['matrix']
        source = HOUSING/'paired_calibration_old_grid/cells'/f'observed_ddpm_n{n}_rep{rep}_m{m}.json'
        fold_seed = int(read(source)['ordinary_analysis_seed'])
        targets = ['income','house_value']
    else:
        # Replay the saved original CPU DDPM; never refit a generator.
        folder = NHANES/'cases'/f'observed_{outcome}_n{n}_r{rep}'
        source = folder/'joint.joblib'
        generator = joblib.load(source)
        matrix = generator.generate(m,seed(310,rep,n,m,outcome))
        del generator
        fold_seed = seed(311,rep,n,m)
        targets = ['bmi','waist','hdl' if outcome==0 else 'sbp']
    assert digest(matrix)==old['release_sha256'],f'Original release mismatch: {name}'
    return matrix,old,fold_seed,targets,str(source),sha(source)


def evaluate(args):
    name = case_name(args)
    path = RUN/'cells'/f'{name}.json'
    if path.exists():
        return read(path)
    before = time.perf_counter()
    matrix,old,fold_seed,targets,source,source_hash = release(args)
    choices = read(RUN/'selections_frozen.json')['choices']
    stopping = read(RUN/'stopping_decision.json')['decisions']
    nt = len(targets)
    prediction = np.empty((len(matrix),nt))
    coverage = np.zeros((len(matrix),nt),dtype=np.int8)
    diagnostic = []
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for target,target_name in enumerate(targets):
            candidates = []
            for start in [0,1]:
                fit_name = f'{name}_f{fold}_t{target}_s{start}'
                fit_path = RUN/'fits'/f'{fit_name}.json'
                pred_path = RUN/'fits'/f'{fit_name}.npz'
                if fit_path.exists():
                    row = read(fit_path)
                else:
                    choice = choices[target_name]
                    net,diag = fit(matrix[a,nt:],matrix[a,target],choice['config'],
                                    seed(2820,fold_seed,fold,target,start),choice['frozen_updates'],
                                    device=DEVICE,automatic=stopping[target_name]['enabled'])
                    predicted = predict(net,matrix[b,nt:])
                    np.savez(pred_path,indices=b,predictions=predicted)
                    row = dict(case=name,fold=fold,target=target_name,start=start,device=DEVICE,
                               diagnostics=diag,heldout_prediction_mse=float(np.mean((predicted-matrix[b,target])**2)),
                               predictions_sha256=sha(pred_path))
                    atomic_json(fit_path,row)
                    del net
                candidates.append(row)
            chosen = min(candidates,key=lambda r:(r['diagnostics']['training_mse'],r['start']))
            chosen_path = RUN/'fits'/f"{name}_f{fold}_t{target}_s{chosen['start']}.npz"
            assert sha(chosen_path)==chosen['predictions_sha256']
            p = np.load(chosen_path)
            assert np.array_equal(p['indices'],b)
            prediction[b,target] = p['predictions']
            coverage[b,target] += 1
            diagnostic.append(dict(fold=fold,target=target_name,selected_start=chosen['start']))
    assert np.all(coverage==1)
    residual = matrix[:,:nt]-prediction
    x,y = residual[:,:-1],residual[:,-1]
    gram = x.T@x/len(x)
    eigen = np.linalg.eigvalsh(gram)
    assert eigen[0]>1e-9 and eigen[-1]/eigen[0]<1e10
    beta = np.linalg.solve(gram,x.T@y/len(x))
    if args[0]=='housing':
        base = old['baseline']
        estimates = {k:[float(base[col])] for k,col in dict(ordinary='beta_no_remedy',conditional='beta_remedy1',
                     calibrated='beta_calibrated',spline='beta_constrained').items()}
    else:
        estimates = {k:old['baseline'][old_key] for k,old_key in dict(ordinary='ordinary',conditional='conditional',
                     calibrated='calibrated',spline='constrained').items()}
    estimates.update(frozen_relu=old['estimate'],groupsort=beta.tolist())
    dataset,outcome,n,rep = args
    row = dict(dataset=dataset,outcome=outcome,n=n,replication=rep,m=20*n,estimate=beta.tolist(),
               target_beta=old['target_beta'],estimates=estimates,diagnostics=diagnostic,
               nuisance_mse=np.mean((matrix[:,:nt]-prediction)**2,axis=0).tolist(),
               release_sha256=digest(matrix),release_source=source,release_source_sha256=source_hash,
               backend=DEVICE,seconds=time.perf_counter()-before,
               selection_sha256=sha(RUN/'selections_frozen.json'))
    atomic_json(path,row)
    return row


def report():
    rows = [read(p) for p in (RUN/'cells').glob('*.json')]
    groups = {}
    for r in rows:
        for method,value in r['estimates'].items():
            loss = float(np.mean((np.asarray(value)-r['target_beta'])**2))
            groups.setdefault((r['dataset'],r['outcome'],r['n'],method),[]).append(loss)
    summary = []
    for (dataset,outcome,n,method),values in sorted(groups.items()):
        values = np.array(values)
        rms = float(np.sqrt(values.mean()))
        # Jackknife Monte Carlo SE for the RMS across replications.
        jack = np.sqrt(np.maximum(0,(values.sum()-values)/(len(values)-1))) if len(values)>1 else np.array([rms])
        se = float(np.sqrt((len(values)-1)/len(values)*np.sum((jack-jack.mean())**2)))
        summary.append(dict(dataset=dataset,outcome=outcome,n=n,m=20*n,method=method,
                            replications=len(values),rms_difference=rms,mcse=se))
    if summary:
        with (RUN/'summary.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(summary[0]))
            writer.writeheader();writer.writerows(summary)
    return len(rows)


def status(stage,**values):
    atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**values))


def prepare():
    for folder in ['preflight','fits','cells']:
        (RUN/folder).mkdir(parents=True,exist_ok=True)
    choices = settings()
    sources = list(ROOT.glob('*.py'))+[SIM/'groupsort_pilot/model.py',PRIOR/'selections_frozen.json']
    protocol = dict(datasets=['housing','nhanes_hdl','nhanes_sbp'],n=[500,2000,8000],replications=30,m='20n',
                    cases=270,folds=5,starts=2,batch_size=1024,optimizer='AdamW',linear_then_nn=False,
                    gradient_clip_norm=None,choices=choices,stopping_rule=STOP_RULE,
                    stopping_validation='Preflight comparison with fixed update budgets before coefficient evaluation.',
                    cpu_workers=8,cpu_threads_per_worker=1,gpu_workers=1,cpu_memory_budget_gib=32,
                    cpu_admission_guard_gib=24,source_sha256={str(p):sha(p) for p in sources},
                    reuse='Exact original releases, folds, and real-data coefficient targets; no generator refitting.')
    if (RUN/'protocol.json').exists():
        assert read(RUN/'protocol.json')==protocol
    else:
        atomic_json(RUN/'protocol.json',protocol)
    atomic_json(RUN/'selections_frozen.json',dict(choices=choices,protocol_sha256=sha(RUN/'protocol.json')))


def wait_for_pilot():
    file = SIM/'groupsort_pilot/run_housing_w1024_b1024/results/status.json'
    while True:
        state = read(file)
        if state['stage']=='complete':
            return
        if state['stage']=='failed':
            raise RuntimeError(f'Preceding pilot failed: {state}')
        status('waiting_for_pilot',pilot_status=state)
        time.sleep(5)


def main():
    prepare()
    initialize()
    try:
        status('stopping_preflight',completed=0,total=12)
        with cf.ProcessPoolExecutor(max_workers=8,initializer=initialize,initargs=('cpu',)) as pool:
            jobs = [pool.submit(preflight,(t,s)) for t in settings() for s in [0,1]]
            rows = []
            for future in cf.as_completed(jobs):
                rows.append(future.result())
                status('stopping_preflight',completed=len(rows),total=12)
        select_stopping(rows)
        wait_for_pilot()
        tasks = [(d,o,n,r) for d,o in [('housing',0),('nhanes',0),('nhanes',1)]
                 for n in [500,2000,8000] for r in range(30)]
        todo = iter([t for t in tasks if not (RUN/'cells'/f'{case_name(t)}.json').exists()])
        active = {};exhausted=False;started=time.time()
        cpu = cf.ProcessPoolExecutor(max_workers=8,initializer=initialize,initargs=('cpu',))
        gpu = cf.ProcessPoolExecutor(max_workers=1,initializer=initialize,initargs=('cuda',))
        with cpu,gpu:
            while active or not exhausted:
                children = psutil.Process().children(recursive=True)
                gpu_pids = {p.pid for p in gpu._processes.values()} if gpu._processes else set()
                cpu_rss = sum(p.memory_info().rss for p in children if p.pid not in gpu_pids and p.is_running())
                if cpu_rss>32*1024**3:
                    raise MemoryError('CPU process working sets exceeded32GiB guard')
                for backend,pool,limit in [('cuda',gpu,1),('cpu',cpu,8)]:
                    count = sum(v[0]==backend for v in active.values())
                    slots = limit-count
                    if backend=='cpu' and (cpu_rss>24*1024**3 or psutil.virtual_memory().available<6*1024**3):
                        slots=0
                    for _ in range(slots):
                        try:
                            task=next(todo)
                        except StopIteration:
                            exhausted=True;break
                        active[pool.submit(evaluate,task)] = (backend,task)
                if active:
                    done,_ = cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
                    for future in done:
                        row=future.result();del active[future]
                        print(f"Completed {row['dataset']} o{row['outcome']} n{row['n']} r{row['replication']} ({row['backend']})",flush=True)
                    completed = len(list((RUN/'cells').glob('*.json')))
                    status('evaluation',completed=completed,total=270,active=len(active),
                           cpu_workers=8,gpu_workers=1,cpu_rss_gib=cpu_rss/1024**3,elapsed_seconds=time.time()-started)
                    if done:
                        report()
        assert report()==270
        protocol=read(RUN/'protocol.json')
        assert all(sha(p)==h for p,h in protocol['source_sha256'].items())
        status('complete',completed=270,total=270)
    except BaseException as error:
        status('failed',error=repr(error));raise


if __name__=='__main__':
    main()
