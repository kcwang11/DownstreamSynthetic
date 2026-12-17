"""Checkpoint/variance balance on two inspected pilot replicates; no full30 changes."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import subprocess
import time
import numpy as np
from . import nhanes_ddpm_failure_audit as a
from . import conditional_diffusion_common as c

ROOT=a.RUN/'balance'


def checkpoints(n):return [0,100,250,500,750,1000,1500,2000] if n==500 else [1000,2000,3000,4000]
def families(n):return ['white'] if n==500 else ['standard','white']
def modes(n):return ['small','large'] if n==500 else ['small']
def folder(case,family,u,mode):return ROOT/'candidates'/a.p.key(*case)/f'{family}_u{u}_{mode}'


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'protocol.json').exists():return
    c.atomic(ROOT/'protocol.json',dict(started_unix=time.time(),scope='Two original reporting pilot replicates only, HDL/SBP,n500/2000/8000. Keep the original Z DDPM, real-data boosted means, downstream procedure and all seeds fixed.',
        checkpoints={str(n):checkpoints(n) for n in [500,2000,8000]},families={str(n):families(n) for n in [500,2000,8000]},
        sampling='Original fixed-small variance everywhere; also fixed-large variance at n500. Fixed-large uses beta_t for every noisy reverse step, following the official improved-diffusion option. The final step remains deterministic.',
        sampling_reference='https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py',
        Gaussian_reference_final_variance=dict(fixed_small=.9764830044171273,fixed_large=.9997450273636279),
        diagnostics='Require in BOTH replicates: native denoising MSE gap<=5percent, matched W1 gap<=20percent, mean CT>=real-control lower5floor, recording-tolerance rate<=independent-real control. Do not penalize high-positive CT.',
        quality='Among passing candidates report heldout conditional energy and training-residual covariance reconstruction; downstream coefficient MSE is an exploratory diagnostic on these previously inspected two replicates. Do not claim an independently validated selection.',
        no_new_full30_run=True,no_empirical_Z_sampling=True))


def cpu(case,family,u,mode):
    from .nhanes_ddpm_full30_evaluate import diagnostics
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();root=folder(case,family,u,mode);out=root/'diagnostics.json'
    if out.exists():return
    train,test,other=c.data(*case);q=np.load(root/'screening.npz')['matrix'];anchor=c.read(a.p.REFERENCE/'diagnostics/joint_ddpm'/f'{a.p.key(*case)}.json')
    result=diagnostics(case,train,test,other,q,q,anchor)
    for name in ['actual_release_matches','actual_release_records']:result.pop(name)
    fit=c.read(root/'fit.json');native=fit['native'];gap=100*(native['test_mse']/native['train_mse']-1)
    result.update(native=native,native_gap_percent=gap,passes=(gap<=5 and result['w1_gap_percent']<=20 and result['ct']>=result['ct_control_lower5'] and result['tolerance_matches']/result['generated_records']<=result['heldout_matches']/result['heldout_records']))
    c.atomic(out,result)


def task(stage,case,rest=()):
    logs=ROOT/'logs';logs.mkdir(exist_ok=True);label=a.p.key(*case)+'_'+'_'.join(map(str,rest))
    with (logs/f'{stage}_{label}.log').open('a',encoding='utf-8') as stream:
        subprocess.run([c.GPU if stage=='gpu' else c.CPU,'-u','-m','Simulations.current_results.'+('nhanes_ddpm_balance_gpu' if stage=='gpu' else 'nhanes_ddpm_balance'),*(['cpu'] if stage=='cpu' else []),*map(str,case),*map(str,rest)],
            cwd=c.SIM.parent,stdout=stream,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def summarize():
    from .report import write_csv
    rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            for family in families(n):
                for u in checkpoints(n):
                    for mode in modes(n):
                        paths=[folder((g,n,r),family,u,mode) for r in [0,1]];fits=[c.read(p/'fit.json') for p in paths];diags=[c.read(p/'diagnostics.json') for p in paths]
                        row=dict(outcome=a.p.OUTCOMES[g],g=g,n=n,family=family,updates=u,variance=mode,passes_both=all(x['passes'] for x in diags),
                            energy=float(np.mean([x['energy'] for x in fits])),covariance_error=float(np.mean([x['covariance_error'] for x in fits])),
                            raw_coefficient_MSE=float(np.mean([x['raw_coefficient_MSE'] for x in fits])),
                            CT_flags=sum(x['ct']<x['ct_control_lower5'] for x in diags),MSE_gap_flags=sum(x['native_gap_percent']>5 for x in diags),
                            W1_gap_flags=sum(x['w1_gap_percent']>20 for x in diags),match_flags=sum(x['tolerance_matches']/x['generated_records']>x['heldout_matches']/x['heldout_records'] for x in diags))
                        rows.append(row)
    c.atomic(ROOT/'screening_summary.json',rows);write_csv(ROOT/'screening_summary.csv',rows)
    chosen=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            group=[x for x in rows if x['g']==g and x['n']==n and x['passes_both']]
            if not group:chosen.append(dict(g=g,n=n,no_passing_candidate=True));continue
            best=min(x['energy'] for x in group);near=[x for x in group if x['energy']<=best+.05*abs(best)]
            # Preserve two different quality checks for review rather than selecting on coefficient targets.
            first=min(near,key=lambda x:x['covariance_error']);second=min(group,key=lambda x:x['energy'])
            chosen.append(dict(g=g,n=n,covariance_choice=first,energy_choice=second,passing_candidates=len(group)))
    c.atomic(ROOT/'shortlist.json',chosen)
    for row in chosen:print(row,flush=True)


def run():
    prepare()
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for done,_ in enumerate(pool.map(lambda case:task('gpu',case),a.PILOT),1):print('Checkpoint fits',done,12,flush=True)
    tasks=[(case,f,u,m) for case in a.PILOT for f in families(case[1]) for u in checkpoints(case[1]) for m in modes(case[1])]
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(task,'cpu',case,(f,u,m)) for case,f,u,m in tasks]
        for done,f in enumerate(cf.as_completed(futures),1):f.result();print('Memorization checks',done,len(tasks),flush=True)
    summarize()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['run','cpu','summarize']);parser.add_argument('rest',nargs='*');args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.phase=='cpu':cpu(tuple(map(int,args.rest[:3])),args.rest[3],int(args.rest[4]),args.rest[5])
        else:globals()[args.phase]()


if __name__=='__main__':main()
