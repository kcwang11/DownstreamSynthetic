"""Native denoising and original four diagnostics for the diagnostic pilot fixes."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import subprocess
import numpy as np
from . import nhanes_ddpm_failure_audit as a
from . import conditional_diffusion_common as c


def gpu(case):
    from .conditional_diffusion_gpu import initialize,save_loss
    from .conditional_diffusion_models import Diffusion
    initialize();k=a.p.key(*case)
    with np.load(a.RUN/'inputs'/f'{k}.npz') as data:arrays={name:data[name] for name in data.files}
    spec=c.read(a.p.RUN/'analysis_manifest.json')[k]
    for variant in a.VARIANTS:
        folder=a.RUN/'variants'/variant/k
        if (folder/'check_inputs_complete.json').exists():continue
        loc=arrays['residual_location'];factor=arrays['residual_factor']
        if variant=='gaussian_reference':
            r=np.random.default_rng(c.seed(2026112497,*case)).standard_normal((20000,3))@factor.T+loc
            native=None
        else:
            white=variant.startswith('whitened');model=Diffusion.load(folder/'model.npz','cuda')
            if not white:loc=np.zeros(3);factor=np.eye(3)
            r=model.generate(arrays['diagnostic_z'],spec['diagnostic_xy_seed'])@factor.T+loc
            train=np.linalg.solve(factor,(arrays['train_target']-loc).T).T
            held=np.linalg.solve(factor,(arrays['held_target']-loc).T).T
            native=save_loss(folder/'native_losses.npz',model,train,held,arrays['train'][:,3:],arrays['held'][:,3:],c.seed(15,*case))
            native['coordinates']='whitened residuals' if white else 'original residuals'
        np.savez_compressed(folder/'diagnostic.npz',matrix=np.column_stack((r+arrays['diagnostic_mean'],arrays['diagnostic_z'])))
        c.atomic(folder/'native.json',native)
        c.atomic(folder/'check_inputs_complete.json',dict(complete=True))


def cpu(case,variant):
    from .nhanes_ddpm_full30_evaluate import diagnostics,support
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();k=a.p.key(*case);folder=a.RUN/'variants'/variant/k;out=folder/'diagnostics.json'
    if out.exists():return
    train,test,other=c.data(*case);q=np.load(folder/'diagnostic.npz')['matrix'];release=np.load(folder/'release.npz')['matrix']
    anchor=c.read(a.p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json');result=diagnostics(case,train,test,other,q,release,anchor)
    result['native']=c.read(folder/'native.json');result['release_support']=support(release,a.p.OUTCOMES[case[0]])
    c.atomic(out,result)


def worker(stage,case,variant=None):
    label=a.p.key(*case)+(('_'+variant) if variant else '');logs=a.RUN/'logs';logs.mkdir(exist_ok=True)
    with (logs/f'check_{stage}_{label}.log').open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU if stage=='gpu' else c.CPU,'-u','-m','Simulations.current_results.nhanes_ddpm_failure_checks',stage,*map(str,case),*([variant] if variant else [])],
            cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def summarize():
    from .report import write_csv
    rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            for v in a.VARIANTS:
                data=[c.read(a.RUN/'variants'/v/a.p.key(g,n,r)/'diagnostics.json') for r in [0,1]]
                row=dict(outcome=a.p.OUTCOMES[g],n=n,variant=v,replicates=2)
                for name in ['train_w1','test_w1','ct']:row[name]=float(np.mean([d[name] for d in data]))
                row['CT_below_real_control']=sum(d['ct']<d['ct_control_lower5'] for d in data)
                row['W1_gap_above20']=sum(d['w1_gap_percent']>20 for d in data)
                row['matches']=sum(d['tolerance_matches'] for d in data);row['diagnostic_records']=40000
                row['match_rate_above_real_control']=sum(d['tolerance_matches']/d['generated_records']>d['heldout_matches']/d['heldout_records'] for d in data)
                for name in ['train_mse','test_mse']:row[name]=float(np.mean([d['native'][name] for d in data])) if data[0]['native'] else None
                rows.append(row)
    c.atomic(a.RUN/'fix_diagnostic_summary.json',rows);write_csv(a.RUN/'fix_diagnostic_summary.csv',rows)


def run():
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for done,_ in enumerate(pool.map(lambda case:worker('gpu',case),a.PILOT),1):print('GPU checks',done,12,flush=True)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(worker,'cpu',case,v) for case in a.PILOT for v in a.VARIANTS]
        for done,f in enumerate(cf.as_completed(futures),1):f.result();print('Distribution checks',done,48,flush=True)
    summarize()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['run','gpu','cpu']);parser.add_argument('rest',nargs='*');args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.stage=='run':run()
        elif args.stage=='gpu':gpu(tuple(map(int,args.rest)))
        else:cpu(tuple(map(int,args.rest[:3])),args.rest[3])


if __name__=='__main__':main()
