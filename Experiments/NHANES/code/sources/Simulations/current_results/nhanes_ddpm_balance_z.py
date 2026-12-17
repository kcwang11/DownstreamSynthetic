"""Balance small-n marginal-Z stopping with fixed early whitened response models."""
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

ROOT=b.ROOT/'Z500';UPDATES=[500,1000,1500,2000,4000];CASES=[(g,500,r) for g in [1,2] for r in [0,1]]


def zfit(r):
    from .conditional_diffusion_gpu import initialize,save_loss
    from .conditional_diffusion_models import fit_diffusion
    initialize();root=ROOT/'Z'/f'r{r}';root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():return
    train,test,other=[x[:,3:] for x in c.data(1,500,r)];selected=c.read(b.a.p.RUN/'selections_frozen.json')['z']['choices']['d1_n500'];config=selected['config'];groups=c.read(b.a.p.RUN/'protocol.json')['categorical_z_groups']
    def callback(u,model):
        folder=root/f'u{u}';folder.mkdir(exist_ok=True);model.save(folder/'model.npz')
        if u==4000:
            with np.load(b.a.p.RUN/'Z'/b.a.p.zkey(500,r)/'model.npz') as old:
                for name,v in model.net.state_dict().items():np.testing.assert_array_equal(v.cpu().numpy(),old[name])
        native=save_loss(folder/'losses.npz',model,train,np.vstack((test,other)),None,None,c.seed(13,1,500,r))
        for g in [1,2]:
            spec=c.read(b.a.p.RUN/'analysis_manifest.json')[b.a.p.key(g,500,r)];q=model.generate(None,spec['diagnostic_z_seed'],size=20000);release=model.generate(None,spec['release_z_seed'],size=10000)
            b.a.p.legal_z(q,groups);b.a.p.legal_z(release,groups);np.savez_compressed(folder/f'g{g}.npz',diagnostic=q,release=release)
        c.atomic(folder/'native.json',native)
    fit_diffusion(train,None,config,c.seed(12,1,500,r),UPDATES,callback,groups);c.atomic(root/'complete.json',dict(complete=True))


def means(case):
    k=b.a.p.key(*case);models=joblib.load(b.a.p.RUN/'means'/k/'means.joblib');predict=lambda z:np.column_stack([m.predict(z) for m in models])
    for u in UPDATES:
        root=ROOT/k/f'z{u}';root.mkdir(parents=True,exist_ok=True)
        if (root/'inputs.npz').exists():continue
        z=np.load(ROOT/'Z'/f'r{case[2]}'/f'u{u}'/f'g{case[0]}.npz')
        np.savez_compressed(root/'inputs.npz',diagnostic_z=z['diagnostic'],release_z=z['release'],diagnostic_mean=predict(z['diagnostic']),release_mean=predict(z['release']))


def responses(case):
    from .conditional_diffusion_gpu import initialize
    from .conditional_diffusion_models import Diffusion
    from .nhanes_ddpm_balance_gpu import generate
    initialize();k=b.a.p.key(*case);model=Diffusion.load(b.a.RUN/'variants/whitened_selected'/k/'model.npz','cuda')
    a=np.load(b.a.RUN/'inputs'/f'{k}.npz');loc,factor=a['residual_location'],a['residual_factor'];spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k]
    for u in UPDATES:
        root=ROOT/k/f'z{u}';x=np.load(root/'inputs.npz')
        for mode in ['small','large']:
            target=root/mode;target.mkdir(exist_ok=True)
            if (target/'generated.json').exists():continue
            data={name:np.column_stack((generate(model,x[name+'_z'],spec[name+'_xy_seed'],mode)@factor.T+loc+x[name+'_mean'],x[name+'_z'])) for name in ['diagnostic','release']}
            np.savez_compressed(target/'draws.npz',**data);c.atomic(target/'generated.json',dict(complete=True))


def evaluate(case,u,mode):
    from .nhanes_ddpm_full30_evaluate import diagnostics
    from Simulations.nhanes_design.models import oof_means,coefficient
    from Simulations.real_data.published_copying import verify_reference
    verify_reference();k=b.a.p.key(*case);root=ROOT/k/f'z{u}'/mode;out=root/'analysis.json'
    if out.exists():return
    data=np.load(root/'draws.npz');q,release=data['diagnostic'],data['release'];train,test,other=c.data(*case)
    spec=c.read(b.a.p.RUN/'analysis_manifest.json')[k];params=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{case[0]-1}.json')['means']
    pred=oof_means(release,params,spec['analysis_seed'])[0];beta,gram=coefficient(release,None,spec['analysis_seed'],pred)
    anchor=c.read(b.a.p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json');rd=diagnostics(case,train,test,other,q,release,anchor)
    zd=diagnostics(case,train[:,3:],test[:,3:],other[:,3:],q[:,3:],release[:,3:],anchor,True)
    rn=c.read(b.a.RUN/'variants/whitened_selected'/k/'native.json');zn=c.read(ROOT/'Z'/f'r{case[2]}'/f'u{u}'/'native.json')
    flags={}
    for name,d,native in [('response',rd,rn),('Z',zd,zn)]:
        gap=100*(native['test_mse']/native['train_mse']-1);d['native']=native;d['native_gap_percent']=gap
        flags[name]=(gap<=5 and d['w1_gap_percent']<=20 and d['ct']>=d['ct_control_lower5'] and d['tolerance_matches']/d['generated_records']<=d['heldout_matches']/d['heldout_records'])
    c.atomic(out,dict(case=case,Z_updates=u,response_updates=c.read(b.a.RUN/'variants/whitened_selected'/k/'generated.json')['updates'],variance=mode,
        estimate=beta.tolist(),MSE=float(np.mean((beta-np.array(spec['target_beta']))**2)),response_diagnostics=rd,Z_diagnostics=zd,passes_both_components=all(flags.values()),component_passes=flags,gram=gram))


def task(stage,values):
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    with (logs/(stage+'_'+'_'.join(map(str,values))+'.log')).open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU if stage in ['zfit','responses'] else c.CPU,'-u','-m','Simulations.current_results.nhanes_ddpm_balance_z',stage,*map(str,values)],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def summarize():
    from .report import write_csv
    rows=[]
    for g in [1,2]:
        for u in UPDATES:
            for mode in ['small','large']:
                rr=[c.read(ROOT/b.a.p.key(g,500,r)/f'z{u}'/mode/'analysis.json') for r in [0,1]]
                rows.append(dict(outcome=b.a.p.OUTCOMES[g],g=g,n=500,Z_updates=u,response_updates=rr[0]['response_updates'],variance=mode,
                    MSE=float(np.mean([x['MSE'] for x in rr])),passes_both_replicates=all(x['passes_both_components'] for x in rr),
                    response_CT_flags=sum(x['response_diagnostics']['ct']<x['response_diagnostics']['ct_control_lower5'] for x in rr),
                    Z_CT_flags=sum(x['Z_diagnostics']['ct']<x['Z_diagnostics']['ct_control_lower5'] for x in rr)))
    c.atomic(ROOT/'summary.json',rows);write_csv(ROOT/'summary.csv',rows)
    for row in rows:print(row,flush=True)


def run():
    ROOT.mkdir(parents=True,exist_ok=True);c.atomic(ROOT/'protocol.json',dict(started_unix=time.time(),reason='HDL n500 has no response-checkpoint-only candidate meeting both pilot CT controls, including zero updates. Test earlier marginal-Z stopping with the fixed original early whitened conditional model.',
        Z_updates=UPDATES,response='Original selected update count, joint OOF residual whitening; conditional weights held fixed.',replicates=[0,1],no_empirical_Z_sampling=True,requirements='Both components in both replicates meet the four declared screening criteria.'))
    with cf.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda r:task('zfit',(r,)),[0,1]))
    for stage in ['means','responses']:
        with cf.ThreadPoolExecutor(max_workers=4 if stage=='means' else 2) as pool:list(pool.map(lambda case:task(stage,case),CASES))
        print(stage,'complete',flush=True)
    jobs=[(*case,u,mode) for case in CASES for u in UPDATES for mode in ['small','large']]
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(task,'evaluate',job) for job in jobs]
        for done,f in enumerate(cf.as_completed(futures),1):f.result();print('Z500 analysis',done,len(jobs),flush=True)
    summarize()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['run','zfit','means','responses','evaluate']);parser.add_argument('rest',nargs='*');args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        if args.stage=='run':run()
        elif args.stage=='zfit':zfit(int(args.rest[0]))
        elif args.stage=='evaluate':evaluate(tuple(map(int,args.rest[:3])),int(args.rest[3]),args.rest[4])
        else:globals()[args.stage](tuple(map(int,args.rest)))


if __name__=='__main__':main()
