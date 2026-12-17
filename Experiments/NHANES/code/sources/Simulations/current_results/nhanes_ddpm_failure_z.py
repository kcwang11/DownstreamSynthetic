"""Two-replicate n2000 counterfactual: extend only the marginal Z training."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import subprocess
import time
import joblib
import numpy as np
from . import nhanes_ddpm_failure_audit as a
from . import conditional_diffusion_common as c

ROOT=a.RUN/'Z_counterfactual'
CASES=[(g,2000,r) for g in [1,2] for r in [0,1]]


def zfit(r):
    from .conditional_diffusion_gpu import initialize,save_loss
    from .conditional_diffusion_models import fit_diffusion
    initialize();folder=ROOT/'models'/f'r{r}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    selected=c.read(a.p.RUN/'selections_frozen.json')['z']['choices']['d1_n2000'];config=selected['config']
    groups=c.read(a.p.RUN/'protocol.json')['categorical_z_groups'];train,test,other=[x[:,3:] for x in c.data(1,2000,r)]
    def callback(u,model):
        if u==500:
            with np.load(a.p.RUN/'Z'/a.p.zkey(2000,r)/'model.npz') as old:
                for name,value in model.net.state_dict().items():np.testing.assert_array_equal(value.cpu().numpy(),old[name])
        if u==4000:
            model.save(folder/'model.npz');manifest=c.read(a.p.RUN/'analysis_manifest.json')
            for g in [1,2]:
                spec=manifest[a.p.key(g,2000,r)];q=model.generate(None,spec['diagnostic_z_seed'],size=20000);release=model.generate(None,spec['release_z_seed'],size=40000)
                a.p.legal_z(q,groups);a.p.legal_z(release,groups);np.savez_compressed(folder/f'draws_g{g}.npz',diagnostic=q,release=release)
            native=save_loss(folder/'losses.npz',model,train,np.vstack((test,other)),None,None,c.seed(13,1,2000,r))
            c.atomic(folder/'complete.json',dict(updates=4000,config=config,native=native,original_checkpoint_exact=True))
    fit_diffusion(train,None,config,c.seed(12,1,2000,r),[500,4000],callback,groups)


def inputs(case):
    k=a.p.key(*case);folder=ROOT/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'inputs.npz').exists():return
    means=joblib.load(a.p.RUN/'means'/k/'means.joblib');z=np.load(ROOT/'models'/f'r{case[2]}'/f'draws_g{case[0]}.npz')
    predict=lambda zz:np.column_stack([m.predict(zz) for m in means])
    np.savez_compressed(folder/'inputs.npz',diagnostic_z=z['diagnostic'],release_z=z['release'],diagnostic_mean=predict(z['diagnostic']),release_mean=predict(z['release']))


def response(case):
    from .conditional_diffusion_gpu import initialize
    from .conditional_diffusion_models import Diffusion
    initialize();k=a.p.key(*case);folder=ROOT/k
    with np.load(folder/'inputs.npz') as d:values={name:d[name] for name in d.files}
    spec=c.read(a.p.RUN/'analysis_manifest.json')[k]
    with np.load(a.RUN/'inputs'/f'{k}.npz') as d:loc,factor=d['residual_location'],d['residual_factor']
    for white in [False,True]:
        target=folder/('whitened' if white else 'original');target.mkdir(exist_ok=True)
        if (target/'generated.json').exists():continue
        model=Diffusion.load((a.RUN/'variants/whitened_selected'/k if white else a.p.RUN/'models'/k)/'model.npz','cuda')
        result={}
        for name in ['diagnostic','release']:
            residual=model.generate(values[name+'_z'],spec[name+'_xy_seed'])
            if white:residual=residual@factor.T+loc
            result[name]=np.column_stack((residual+values[name+'_mean'],values[name+'_z']))
        np.savez_compressed(target/'draws.npz',**result);c.atomic(target/'generated.json',dict(complete=True))


def evaluate(case):
    from Simulations.nhanes_design.models import oof_means,coefficient
    from .nhanes_ddpm_full30_evaluate import diagnostics
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();k=a.p.key(*case);folder=ROOT/k;train,test,other=c.data(*case)
    spec=c.read(a.p.RUN/'analysis_manifest.json')[k];params=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{case[0]-1}.json')['means']
    anchor=c.read(a.p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json')
    for v in ['original','whitened']:
        out=folder/v/'analysis.json'
        if out.exists():continue
        d=np.load(folder/v/'draws.npz');release,q=d['release'],d['diagnostic']
        pred=oof_means(release,params,spec['analysis_seed'])[0];beta,gram=coefficient(release,None,spec['analysis_seed'],pred)
        diag=diagnostics(case,train,test,other,q,release,anchor)
        zd=diagnostics(case,train[:,3:],test[:,3:],other[:,3:],q[:,3:],release[:,3:],anchor,True)
        c.atomic(out,dict(case=case,variant=v,estimate=beta.tolist(),target=spec['target_beta'],MSE=float(np.mean((beta-np.array(spec['target_beta']))**2)),
            gram=gram,diagnostics=diag,Z_diagnostics=zd))


def task(stage,values):
    log=a.RUN/'logs'/('Zcounter_'+stage+'_'+'_'.join(map(str,values))+'.log')
    with log.open('a',encoding='utf-8') as stream:
        subprocess.run([c.GPU if stage in ['zfit','response'] else c.CPU,'-u','-m','Simulations.current_results.nhanes_ddpm_failure_z',stage,*map(str,values)],
            cwd=c.SIM.parent,stdout=stream,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    c.atomic(ROOT/'protocol.json',dict(question='At n2000 the model-implied coefficient changes when integrating over generated rather than real-heldout Z. Test whether extending the same marginal DDPM from500to4000updates helps.',
        pilot='Two original reporting replicates only; same categorical decoding, fitting seeds, real-data boosted means, conditional weights and downstream analysis.',
        factorial='Original/whitened-selected conditional DDPM crossed with original/longer Z DDPM. The two original-Z arms are already in the main diagnostic pilot.',
        no_empirical_Z_sampling=True,no_coefficient_targets_used_in_fitting=True,started_unix=time.time()))
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(lambda r:task('zfit',(r,)),[0,1]):pass
    for case in CASES:inputs(case)
    for stage in ['response','evaluate']:
        with cf.ThreadPoolExecutor(max_workers=4 if stage=='evaluate' else 2) as pool:
            for case in pool.map(lambda case:task(stage,case),CASES):pass
        print('Z counterfactual',stage,'complete',flush=True)
    summary=[]
    for g in [1,2]:
        row=dict(outcome=a.p.OUTCOMES[g],n=2000,replicates=2)
        for v in ['original','whitened']:
            data=[c.read(ROOT/a.p.key(g,2000,r)/v/'analysis.json') for r in [0,1]]
            row[v+'_MSE']=float(np.mean([d['MSE'] for d in data]));row[v+'_CT_flags']=sum(d['diagnostics']['ct']<d['diagnostics']['ct_control_lower5'] for d in data)
        summary.append(row)
    c.atomic(ROOT/'summary.json',summary);print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['run','zfit','response','evaluate']);parser.add_argument('case',nargs='*',type=int);args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.stage=='run':run()
        elif args.stage=='zfit':zfit(args.case[0])
        else:globals()[args.stage](tuple(args.case))


if __name__=='__main__':main()
