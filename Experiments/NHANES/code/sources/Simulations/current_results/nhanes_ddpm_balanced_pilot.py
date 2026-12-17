"""Freeze a balanced candidate and check it on new synthetic diagnostic draws."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import subprocess
import time
import joblib
import numpy as np
from . import nhanes_ddpm_balance as b
from . import conditional_diffusion_common as c

ROOT=b.ROOT/'final_pilot'
CHOICES={(1,500):('white',500,500),(2,500):('white',250,500),(1,2000):('standard',3000,500),(2,2000):('standard',2000,500),
    (1,8000):('white',4000,4000),(2,8000):('standard',4000,4000)}


def model_paths(case):
    g,n,r=case;k=b.a.p.key(*case);family,u,zu=CHOICES[g,n]
    z=(b.ROOT/'Z500/Z'/f'r{r}'/f'u{zu}'/'model.npz') if n==500 else b.a.p.RUN/'Z'/b.a.p.zkey(n,r)/'model.npz'
    if n==500:model=b.a.RUN/'variants/whitened_selected'/k/'model.npz';native=c.read(model.parent/'native.json')
    elif g==1 and n==8000:model=b.a.RUN/'variants/whitened_longer'/k/'model.npz';native=c.read(model.parent/'native.json')
    elif g==2 and n==8000:model=b.a.p.RUN/'models'/k/'model.npz';native=c.read(model.parent/'complete.json')['native']
    else:model=b.folder(case,family,u,'small')/'model.npz';native=c.read(model.parent/'fit.json')['native']
    return z,model,native


def zdraw(case):
    from .conditional_diffusion_gpu import initialize
    from .conditional_diffusion_models import Diffusion
    initialize();k=b.a.p.key(*case);root=ROOT/k;root.mkdir(parents=True,exist_ok=True)
    if (root/'z.npz').exists():return
    path,_,_=model_paths(case);model=Diffusion.load(path,'cuda');spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k]
    q=model.generate(None,c.seed(2026112471,*case),size=20000);release=model.generate(None,spec['release_z_seed'],size=20*case[1])
    np.savez_compressed(root/'z.npz',diagnostic=q,release=release)


def means(case):
    k=b.a.p.key(*case);root=ROOT/k
    if (root/'inputs.npz').exists():return
    models=joblib.load(b.a.p.RUN/'means'/k/'means.joblib');predict=lambda z:np.column_stack([m.predict(z) for m in models]);z=np.load(root/'z.npz')
    np.savez_compressed(root/'inputs.npz',diagnostic_z=z['diagnostic'],release_z=z['release'],diagnostic_mean=predict(z['diagnostic']),release_mean=predict(z['release']))


def responses(case):
    from .conditional_diffusion_gpu import initialize
    from .conditional_diffusion_models import Diffusion
    initialize();k=b.a.p.key(*case);root=ROOT/k
    if (root/'generated.json').exists():return
    _,path,native=model_paths(case);model=Diffusion.load(path,'cuda');x=np.load(root/'inputs.npz');spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k]
    family,u,zu=CHOICES[case[0],case[1]];original=np.load(b.a.RUN/'inputs'/f'{k}.npz')
    loc=original['residual_location'] if family=='white' else np.zeros(3);factor=original['residual_factor'] if family=='white' else np.eye(3)
    q=model.generate(x['diagnostic_z'],c.seed(2026112472,*case))@factor.T+loc+x['diagnostic_mean'];release=model.generate(x['release_z'],spec['release_xy_seed'])@factor.T+loc+x['release_mean']
    np.savez_compressed(root/'draws.npz',diagnostic=np.column_stack((q,x['diagnostic_z'])),release=np.column_stack((release,x['release_z'])))
    c.atomic(root/'generated.json',dict(family=family,response_updates=u,Z_updates=zu,native=native,response_model_sha256=c.sha(path)))


def evaluate(case):
    from .nhanes_ddpm_full30_evaluate import diagnostics,support
    from Simulations.nhanes_design.models import oof_means,coefficient
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();k=b.a.p.key(*case);root=ROOT/k;out=root/'analysis.json'
    if out.exists():return
    train,test,other=c.data(*case);spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k];params=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{case[0]-1}.json')['means']
    data=np.load(root/'draws.npz');release,q=data['release'],data['diagnostic'];pred=oof_means(release,params,spec['analysis_seed'])[0]
    beta,gram=coefficient(release,None,spec['analysis_seed'],pred);anchor=c.read(b.a.p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json')
    rd=diagnostics(case,train,test,other,q,release,anchor);zd=diagnostics(case,train[:,3:],test[:,3:],other[:,3:],q[:,3:],release[:,3:],anchor,True)
    rn=c.read(root/'generated.json')['native'];n=case[1];r=case[2]
    zn=c.read(b.ROOT/'Z500/Z'/f'r{r}'/'u500/native.json') if n==500 else c.read(b.a.p.RUN/'Z'/b.a.p.zkey(n,r)/'complete.json')['native']
    passed={}
    for name,d,native in [('response',rd,rn),('Z',zd,zn)]:
        gap=100*(native['test_mse']/native['train_mse']-1);d.update(native=native,native_gap_percent=gap)
        passed[name]=(gap<=5 and d['w1_gap_percent']<=20 and d['ct']>=d['ct_control_lower5'] and d['tolerance_matches']/d['generated_records']<=d['heldout_matches']/d['heldout_records'])
    c.atomic(out,dict(case=case,estimate=beta.tolist(),target=spec['target_beta'],MSE=float(np.mean((beta-np.array(spec['target_beta']))**2)),
        response_diagnostics=rd,Z_diagnostics=zd,passes_both_components=all(passed.values()),component_passes=passed,gram=gram,release_support=support(release,b.a.p.OUTCOMES[case[0]])))
    np.savez_compressed(root/'downstream.npz',predictions=pred)


def task(stage,case):
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    with (logs/(stage+'_'+b.a.p.key(*case)+'.log')).open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU if stage in ['zdraw','responses'] else c.CPU,'-u','-m','Simulations.current_results.nhanes_ddpm_balanced_pilot',stage,*map(str,case)],cwd=c.SIM.parent,
            stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def summarize():
    from .report import write_csv
    rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            rr=[c.read(ROOT/b.a.p.key(g,n,r)/'analysis.json') for r in [0,1]];old=[c.read(b.a.p.RUN/'analysis'/f'{b.a.p.key(g,n,r)}.json') for r in [0,1]]
            f,u,zu=CHOICES[g,n];rows.append(dict(outcome=b.a.p.OUTCOMES[g],g=g,n=n,replicates=2,family=f,response_updates=u,Z_updates=zu,
                MSE=float(np.mean([x['MSE'] for x in rr])),original_MSE=float(np.mean([x['mean_squared_coordinate_error'] for x in old])),
                passes_all=all(x['passes_both_components'] for x in rr),response_CT_flags=sum(x['response_diagnostics']['ct']<x['response_diagnostics']['ct_control_lower5'] for x in rr),
                Z_CT_flags=sum(x['Z_diagnostics']['ct']<x['Z_diagnostics']['ct_control_lower5'] for x in rr)))
    c.atomic(ROOT/'summary.json',rows);write_csv(ROOT/'summary.csv',rows)
    c.atomic(ROOT/'complete.json',dict(complete=True,all12pass=all(x['passes_all'] for x in rows),completed_unix=time.time()))
    for row in rows:print(row,flush=True)


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'protocol.json').exists():c.atomic(ROOT/'protocol.json',dict(started_unix=time.time(),choices={f'g{g}_n{n}':dict(family=f,response_updates=u,Z_updates=z) for (g,n),(f,u,z) in CHOICES.items()},
        selection='Exploratory inspected pilot. n500 uses the only shared Z checkpoint passing both outcomes with the original early whitened response checkpoints. n2000/HDL n8000 use minimum heldout conditional energy among the screened passing checkpoints. SBP n8000 retains the established4000-update model as an unchanged control.',
        validation='New independent Z and response diagnostic draws, using prefixes2026112471and2026112472. All four criteria apply separately to both components and both fits. Downstream release/analysis seeds and m20n remain paired with the original experiment.',
        sampler='Original fixed-small posterior variance throughout; the larger-variance alternative was unnecessary for the passing shared small-n stopping choice.',
        coefficient_pilot_results_previously_inspected=True,no_coefficient_targets_used_in_fitting=True))
    for stage,workers in [('zdraw',3),('means',8),('responses',3),('evaluate',8)]:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for done,_ in enumerate(pool.map(lambda case:task(stage,case),b.a.PILOT),1):print(stage,done,12,flush=True)
    summarize()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['run','zdraw','means','responses','evaluate']);parser.add_argument('case',nargs='*',type=int);args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):run() if args.stage=='run' else globals()[args.stage](tuple(args.case))


if __name__=='__main__':main()
