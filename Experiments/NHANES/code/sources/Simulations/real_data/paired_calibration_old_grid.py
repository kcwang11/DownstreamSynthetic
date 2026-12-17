"""Correct calibration to use the ordinary base release; preserve old grids.

No generator fitting. Ordinary, Remedy1, and constrained results unchanged.
Independent pilot estimates reused; calibration runs on a copy of ordinary's
sample with ordinary's exact fold/learner seed. Old outputs remain untouched.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from threading import RLock,BoundedSemaphore
import csv,json,time,os
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from . import semisynthetic_housing_pilot as s
from . import semisynthetic_ddpm_full as full
from . import remedy1_ar_full as remedy
from .data import TabularSample

ROOT=k.RESULTS_DIRECTORY/'paired_calibration_old_grid'
WORKERS=8
def read(path):
    with Path(path).open(newline='') as file:return list(csv.DictReader(file))
def identity(row):return f"{row['experiment']}_{row['generator']}_n{row['n']}_rep{row['replication']}_m{row['m']}"

def worker(row,base,base_hash,pilot=None):
    with threadpool_limits(limits=1):
        assert s.fingerprint(base)==base_hash
        owner=float(row['beta_hat_real']);pilot_beta=float(row['beta_hat_pilot']);ordinary=float(row['beta_hat_ordinary'])
        seed=int(row['ordinary_analysis_seed']);adjustment=owner-pilot_beta
        zero=TabularSample(base.x.copy(),base.y+0.*base.x,base.z.copy())
        assert s.fingerprint(zero)==base_hash
        zero_estimate=None;pilot_replay_difference=None
        if pilot is not None:
            zero_estimate=k.ordinary_coefficient(zero,seed,k.PRIMARY_NUISANCE_SETTINGS)
            assert abs(zero_estimate-ordinary)<1e-12,(zero_estimate,ordinary)
            replay=k.ordinary_coefficient(pilot,int(row['pilot_analysis_seed']),k.PRIMARY_NUISANCE_SETTINGS)
            pilot_replay_difference=abs(replay-pilot_beta);assert pilot_replay_difference<1e-12
        calibrated=TabularSample(base.x.copy(),base.y+adjustment*base.x,base.z.copy())
        assert np.array_equal(calibrated.x,base.x) and np.array_equal(calibrated.z,base.z)
        start=time.perf_counter();beta=k.ordinary_coefficient(calibrated,seed,k.PRIMARY_NUISANCE_SETTINGS)
        assert np.isfinite(beta) and s.fingerprint(base)==base_hash
        exp=row['experiment'];truth=.25 if exp=='semisynthetic' else None
        return dict(experiment=exp,generator=row['generator'],n=int(row['n']),replication=int(row['replication']),m=int(row['m']),
            beta_hat_real=owner,beta_hat_ordinary=ordinary,beta_hat_constrained=float(row['beta_hat_constrained']),
            beta_hat_calibrated=beta,beta_hat_calibrated_original_unpaired=float(row['beta_hat_calibrated']),beta_hat_pilot=pilot_beta,
            adjustment=adjustment,beta0=truth,delta_ordinary=ordinary-(truth if truth is not None else owner),
            delta_constrained=float(row['beta_hat_constrained'])-(truth if truth is not None else owner),
            delta_calibrated=beta-(truth if truth is not None else owner),delta_train_calibrated=beta-owner,
            ordinary_release_seed=int(row['ordinary_release_seed']),ordinary_analysis_seed=seed,
            calibration_base_release_seed=int(row['ordinary_release_seed']),calibration_analysis_seed=seed,
            pilot_seed=int(row['pilot_seed']),pilot_analysis_seed=int(row['pilot_analysis_seed']),
            base_sample_sha256=base_hash,calibrated_sample_sha256=s.fingerprint(calibrated),
            zero_adjustment_identity=True,zero_adjustment_numeric_replay=zero_estimate,pilot_replay_difference=pilot_replay_difference,
            shared_x_z_and_row_order=True,base_unchanged=True,calibration_seconds=time.perf_counter()-start)

class Progress:
    def __init__(self,started):
        self.started=started;self.lock=RLock();self.rows={};self.errors=[];self.phase='running';self.times={}
        for file in (ROOT/'cells').glob('*.json'):
            row=json.loads(file.read_text());self.rows[identity(row)]=row
    def update(self,event=None,**current):
        with self.lock:
            remaining=0.
            for task in TASKS:
                if identity(task) not in self.rows:
                    m=int(task['m']);hint=float(np.median(self.times[m])) if m in self.times else 2.+m/10000.
                    remaining+=hint
            eta=remaining/WORKERS+20.
            if self.phase=='complete':eta=0.
            payload=dict(status=self.phase,percent_complete=100*len(self.rows)/810,completed_rows=len(self.rows),expected_rows=810,
                started_unix=self.started,updated_unix=time.time(),elapsed_seconds=time.time()-self.started,
                estimated_remaining_seconds=eta,cpu_workers=WORKERS,current=current,errors=self.errors,
                generator_refits=0,ordinary_and_constrained_reused=True,remedy1_reused=True)
            k._write_json_atomic(ROOT/'progress.json',payload)
            if event:print(json.dumps(dict(event=event,rows=len(self.rows),percent=round(payload['percent_complete'],1),eta_minutes=round(eta/60,1),**current)),flush=True)
    def callback(self,future,semaphore):
        try:
            row=future.result();key=identity(row)
            with self.lock:
                assert key not in self.rows;k._write_json_atomic(ROOT/'cells'/f'{key}.json',row)
                self.rows[key]=row;self.times.setdefault(row['m'],[]).append(row['calibration_seconds'])
                with (ROOT/'checkpoint.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                self.update('calibration_complete',case=key)
        except BaseException:
            import traceback
            with self.lock:self.errors.append(traceback.format_exc());self.phase='error';self.update('error')
        finally:semaphore.release()

TASKS=[]
def main(preflight=False):
    global TASKS
    assert torch.cuda.is_available();torch.set_float32_matmul_precision('high');torch.set_default_dtype(torch.float32);torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True);(ROOT/'cells').mkdir(exist_ok=True)
    selection_paths=[k.RESULTS_DIRECTORY/'within_sample_ddpm_raw.csv',full.ROOT/'m20000_extension/combined_raw.csv',remedy.ROOT/'raw.csv']
    config=dict(observed_grid='n,5n,20n',semisynthetic_grid=[2000,10000,20000],replications=30,
        pairing='Ordinary and constrained retain original shared base release. Calibrated outcomes formed from that same base release; independent pilot reused.',
        folds='Ordinary/calibration share fold and learner seed. Original constrained-analysis splits retained unchanged.',
        new_generator_fits=0,new_pilot_estimates=0,workers=WORKERS,source_hashes={str(path):full.sha(path) for path in selection_paths})
    cf=ROOT/'config.json'
    if cf.exists():saved=json.loads(cf.read_text());assert saved['configuration']==config;started=saved['started_unix']
    else:started=time.time();k._write_json_atomic(cf,dict(configuration=config,started_unix=started))
    TASKS=[]
    for exp,path in [('observed',selection_paths[0]),('semisynthetic',selection_paths[1])]:
        for row in read(path):
            task=dict(row,experiment=exp,generator=row.get('generator','ddpm'))
            assert int(task['pilot_seed'])!=int(task['ordinary_release_seed'])
            TASKS.append(task)
    assert len(TASKS)==810 and len({identity(task) for task in TASKS})==810
    progress=Progress(started);progress.update('start')
    chosen=[task for task in TASKS if not preflight or (
        (task['experiment'],task['generator'],int(task['n']),int(task['replication']),int(task['m'])) in
        [('observed','ddpm',500,0,500),('semisynthetic','ddpm',2000,0,10000),('semisynthetic','genuine',8000,0,20000)])]
    pop=s.population();futures=[];semaphore=BoundedSemaphore(24);model_hashes={}
    grouped={}
    for task in chosen:
        if identity(task) not in progress.rows:grouped.setdefault((task['experiment'],task['generator'],int(task['n']),int(task['replication'])),[]).append(task)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for (exp,name,n,rep),group in grouped.items():
            if progress.errors:raise RuntimeError(progress.errors[0])
            if name=='genuine':generator=pop
            else:
                path=(k.RESULTS_DIRECTORY/'within_sample_ddpm_models'/f'n{n}_rep{rep}.pt' if exp=='observed' else full.ROOT/'models'/f'n{n}_rep{rep}.pt')
                model_hashes[str(path)]=full.sha(path);generator=torch.load(path,weights_only=False,map_location='cuda')['generator']
            for task in group:
                m=int(task['m']);base=generator.generate(m,int(task['ordinary_release_seed']));base_hash=s.fingerprint(base)
                pilot=generator.generate(m,int(task['pilot_seed'])) if preflight else None
                semaphore.acquire();future=pool.submit(worker,task,base,base_hash,pilot)
                future.add_done_callback(lambda f:progress.callback(f,semaphore));futures.append(future)
                del base,pilot
            if name!='genuine':del generator
        for future in as_completed(futures):future.result()
    if progress.errors:raise RuntimeError(progress.errors[0])
    assert all(full.sha(Path(path))==digest for path,digest in model_hashes.items())
    if preflight:
        assert len(progress.rows)>=3
        k._write_json_atomic(ROOT/'preflight.json',dict(status='passed',numeric_zero_adjustment_replays=3,pilot_estimates_exactly_reproduced=True,
            shared_samples_verified=True,no_generator_refits=True))
        progress.phase='preflight_passed';progress.update('preflight_passed');return
    output=list(progress.rows.values());assert len(output)==810
    k._write_csv_atomic(ROOT/'raw.csv',output)
    ar=read(remedy.ROOT/'raw.csv');ar_map={(x['experiment'],int(x['n']),int(x['replication']),int(x['m'])):x for x in ar}
    wide=[];normalized=[]
    for row in output:
        owner=row['beta_hat_real'];truth=.25 if row['experiment']=='semisynthetic' else owner
        for method in ('ordinary','constrained','calibrated'):
            value=row[f'beta_hat_{method}']
            normalized.append(dict(experiment=row['experiment'],generator=row['generator'],method=method,n=row['n'],replication=row['replication'],m=row['m'],beta_hat=value,
                beta_hat_real=owner,delta=value-truth,delta_train=value-owner))
        if row['generator']=='ddpm':
            other=ar_map[row['experiment'],row['n'],row['replication'],row['m']];assert float(other['beta_hat_real'])==owner
            wide.append(dict(experiment=row['experiment'],n=row['n'],replication=row['replication'],m=row['m'],beta_real=owner,
                beta_no_remedy=row['beta_hat_ordinary'],beta_remedy1=float(other['beta_hat_ordinary']),beta_constrained=row['beta_hat_constrained'],
                beta_calibrated=row['beta_hat_calibrated'],beta_calibrated_old_unpaired=row['beta_hat_calibrated_original_unpaired'],base_sample_sha256=row['base_sample_sha256']))
    for row in ar:
        owner=float(row['beta_hat_real']);value=float(row['beta_hat_ordinary'])
        normalized.append(dict(experiment=row['experiment'],generator='conditional_ar',method='remedy1',n=int(row['n']),replication=int(row['replication']),m=int(row['m']),
            beta_hat=value,beta_hat_real=owner,delta=value-(.25 if row['experiment']=='semisynthetic' else owner),delta_train=value-owner))
    assert len(wide)==540 and len(normalized)==2970
    k._write_csv_atomic(ROOT/'paired_results_wide.csv',wide);k._write_csv_atomic(ROOT/'combined_analysis_ready.csv',normalized)
    summary=[]
    for exp in ('observed','semisynthetic'):
        for n in (500,2000,8000):
            for m in sorted({x['m'] for x in normalized if x['experiment']==exp and x['n']==n}):
                for generator,method in sorted({(x['generator'],x['method']) for x in normalized if x['experiment']==exp}):
                    group=[x for x in normalized if x['experiment']==exp and x['n']==n and x['m']==m and x['generator']==generator and x['method']==method]
                    assert len(group)==30
                    delta=np.array([x['delta'] for x in group]);summary.append(dict(experiment=exp,n=n,m=m,generator=generator,method=method,
                        mean_delta=float(delta.mean()),rmse=float(np.sqrt(np.mean(delta**2))),mean_beta=float(np.mean([x['beta_hat'] for x in group]))))
    k._write_csv_atomic(ROOT/'summary.csv',summary)
    assert all(full.sha(Path(path))==digest for path,digest in config['source_hashes'].items())
    k._write_json_atomic(ROOT/'validation.json',dict(unique_calibration_cells=810,paired_main_rows=540,normalized_rows=2970,ordinary_unchanged=True,constrained_unchanged=True,
        remedy1_unchanged=True,pilot_estimates_reused=True,base_and_calibrated_x_z_identical=True,zero_adjustment_identity_all_cells=True,
        numeric_zero_adjustment_replays=3,ordinary_calibration_folds_identical=True,constrained_original_folds_retained=True,source_files_unchanged=True))
    k._write_json_atomic(ROOT/'report.json',dict(status='complete',wall_seconds=time.time()-started,generator_refits=0,calibration_cells=810,
        primary_paired_rows=540,preserved_grid=True,failures=0,summary=summary))
    progress.phase='complete';progress.update('complete')
