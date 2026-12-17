"""Fixed CUDA DDPM replacement for the within-sample kernel experiment.

Run with python -m Simulations.real_data.within_sample_ddpm. The first full
cell is the preflight; its fit and result are retained in the full design.
Seed conventions are identical to kernel with its sigma coordinate fixed to
zero (a generator namespace, not an experimental sigma dimension).
"""
from __future__ import annotations
import csv
import json
import os
import time
import traceback
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import within_sample_kernel as k
from .generators import DdpmSettings, GeneratorSettings, fit_ddpm_generator, generator_configuration_json

ROOT = k.RESULTS_DIRECTORY
PREFIX = 'within_sample_ddpm'
SETTINGS = DdpmSettings(device='cuda', dtype='float32', use_amp=False,
                        compile_model=False, float32_matmul_precision='high')

def path(suffix):
    return ROOT / f'{PREFIX}_{suffix}'

def key(row):
    return int(row['n']), int(row['replication']), int(row['m'])

def kernel_pairs():
    with (ROOT / 'within_sample_kernel_raw.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    paired = {}
    for row in rows:
        identity = int(row['n']), int(row['replication'])
        value = float(row['beta_hat_real'])
        if identity in paired:
            assert paired[identity] == value
        paired[identity] = value
    assert len(paired) == 90
    return paired, rows

def summarize(rows):
    # Use precisely the kernel summary definitions, then remove its grouping coordinate.
    temporary = path('summary.csv.tmp')
    k.summarize_within_sample([dict(r, sigma=0.0) for r in rows], temporary)
    with temporary.open(newline='') as f:
        summary = list(csv.DictReader(f))
    for row in summary:
        del row['sigma']
    k._write_csv_atomic(path('summary.csv'), summary)
    temporary.unlink(missing_ok=True)
    return summary

def validate(rows, paired, kernel_rows, started):
    expected = {(n,r,n*a) for n in k.SAMPLE_SIZES for r in range(30) for a in k.RELEASE_MULTIPLIERS}
    assert len(rows) == 270 and {key(r) for r in rows} == expected
    assert len({(r['n'],r['replication']) for r in rows}) == 90
    fields = ['beta_hat_real','beta_hat_ordinary','beta_hat_constrained','beta_hat_calibrated','beta_hat_pilot',
              'delta_ordinary','delta_constrained','delta_calibrated','w1']
    assert all(np.isfinite(float(r[f])) for r in rows for f in fields)
    assert all(r['beta_hat_real'] == paired[r['n'],r['replication']] for r in rows)
    fits = list(path('models').glob('n*_rep*.pt'))
    assert len(fits) == 90
    for n in k.SAMPLE_SIZES:
        for rep in range(30):
            assert len({r['w1'] for r in rows if r['n']==n and r['replication']==rep}) == 1
    w1 = {str(n): float(np.mean([r['w1'] for r in rows if r['n']==n and r['m']==n])) for n in k.SAMPLE_SIZES}
    comparison = []
    for n in k.SAMPLE_SIZES:
        for mult in k.RELEASE_MULTIPLIERS:
            for method in ('ordinary','constrained','calibrated'):
                for sigma in k.SIGMAS:
                    values = [float(r[f'delta_{method}']) for r in kernel_rows
                              if int(r['n'])==n and int(r['m'])==n*mult and float(r['sigma'])==sigma]
                    comparison.append(dict(n=n,m=n*mult,method=method,sigma=sigma,
                        mean_delta=float(np.mean(values)),rmse_delta=float(np.sqrt(np.mean(np.square(values))))))
    report = dict(wall_seconds=time.time()-started, completed_rows=270, unique_fits=90,
                  ddpm_failures=0, constrained_nonconvergence_rows=sum(not r['constrained_all_converged'] for r in rows),
                  beta_real_exact_match=True, mean_w1_by_n=w1, kernel_comparison=comparison)
    k._write_json_atomic(path('validation.json'),report)
    return report

def main():
    assert torch.cuda.is_available(), 'CUDA is required'
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('high')
    configuration = k._experiment_configuration(k.SAMPLE_SIZES,30,(),k.RELEASE_MULTIPLIERS)
    del configuration['sigmas']
    del configuration['kernel_coordinate_sd_ddof']
    configuration.update(generator=generator_configuration_json(GeneratorSettings(),SETTINGS),
                         seed_namespace_coordinate=0, fit_reuse='one persisted model and W1 per n, replication')
    configuration=json.loads(json.dumps(configuration))
    config_file=path('config.json')
    saved=json.loads(config_file.read_text()) if config_file.exists() else {}
    started=saved.get('execution',{}).get('started_unix',time.time())
    k._prepare_saved_configuration(config_file,configuration,n_jobs=1,status='running',timing={'started_unix':started})
    # Keep the original start timestamp across resumes.
    payload=json.loads(config_file.read_text()); payload['execution']['started_unix']=started
    k._write_json_atomic(config_file,payload)
    paired,kernel_rows=kernel_pairs()
    rows=k._load_checkpoint(path('checkpoint.jsonl'),configuration)
    completed={key(r) for r in rows}
    path('models').mkdir(exist_ok=True)
    print(json.dumps(dict(event='start',cuda=torch.cuda.get_device_name(0),settings=asdict(SETTINGS),resume_rows=len(rows))),flush=True)
    with path('checkpoint.jsonl').open('ab') as checkpoint, threadpool_limits(limits=1):
        for n in k.SAMPLE_SIZES:
            for rep in range(30):
                missing=[a for a in k.RELEASE_MULTIPLIERS if (n,rep,n*a) not in completed]
                if not missing: continue
                context=k._make_real_context(n,rep)
                assert context.beta_hat_real == paired[n,rep], (n,rep,context.beta_hat_real,paired[n,rep])
                model_file=path('models') / f'n{n}_rep{rep}.pt'
                if model_file.exists():
                    state=torch.load(model_file,weights_only=False,map_location='cuda')
                    assert state['configuration_sha256']==k._configuration_digest(configuration)
                else:
                    seed=k._seed(k.BASE_SEED,n,rep,0,10)
                    t=time.perf_counter()
                    generator=fit_ddpm_generator(context.real,seed,SETTINGS)
                    torch.cuda.synchronize()
                    fit_seconds=time.perf_counter()-t
                    assert next(generator.model.parameters()).is_cuda
                    assert next(generator.model.parameters()).dtype==torch.float32
                    t=time.perf_counter()
                    real=k._w1_real_subsample(context.real,k._seed(k.BASE_SEED,n,rep,0,11))
                    synthetic=generator.generate(500,k._seed(k.BASE_SEED,n,rep,0,12))
                    assert np.isfinite(synthetic.matrix_xy_z()).all()
                    w1=k.exact_equal_weight_empirical_w1(real,synthetic)
                    state=dict(generator=generator,w1=w1,fit_seconds=fit_seconds,w1_seconds=time.perf_counter()-t,
                               configuration_sha256=k._configuration_digest(configuration))
                    temp=model_file.with_suffix('.pt.tmp')
                    with temp.open('wb') as f:
                        torch.save(state,f); f.flush(); os.fsync(f.fileno())
                    os.replace(temp,model_file)
                for mult in missing:
                    row=k._run_sigma_context(context,0.0,(mult,),fitted_generator=state['generator'],cached_w1=state['w1'])[0]
                    del row['sigma']
                    del row['kernel_fit_seconds']
                    row['ddpm_fit_seconds']=state['fit_seconds']
                    row['ddpm_generation_seconds']=row.pop('kernel_generation_seconds')
                    row['w1_seconds']=state['w1_seconds']
                    assert all(np.isfinite(float(v)) for f,v in row.items() if f.startswith(('beta_hat_','delta_')))
                    assert key(row) not in completed
                    k._append_checkpoint_row(checkpoint,row)
                    rows.append(row); completed.add(key(row))
                    if n==500 and rep==0 and mult==1:
                        print(json.dumps(dict(event='preflight_passed',cuda=True,finite_training_and_generation=True,
                                              beta_real_exact_match=True,complete_row=True)),flush=True)
                print(json.dumps(dict(event='fit_complete',n=n,replication=rep,completed_rows=len(rows))),flush=True)
                del state
    rows.sort(key=key)
    k._write_csv_atomic(path('raw.csv'),rows)
    summarize(rows)
    report=validate(rows,paired,kernel_rows,started)
    k._prepare_saved_configuration(config_file,configuration,n_jobs=1,status='complete',timing=report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    try:
        main()
    except BaseException:
        with path('failures.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=time.time(),traceback=traceback.format_exc()))+'\n')
        raise
