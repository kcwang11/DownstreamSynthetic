"""CUDA development workers; the original Housing DDPM class is unchanged."""
import argparse
import shutil
import time
import numpy as np
from . import nhanes_ddpm_tune as t
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,fit_diffusion
from .conditional_diffusion_gpu import initialize,empirical_energy,conditional_energy


def worker(stage,g,n,s,i):
    if not (t.TUNE/'protocol.json').exists():raise RuntimeError('Declare tuning protocol first.')
    root=t.folder(stage,g,n,s,i);root.mkdir(parents=True,exist_ok=True)
    checkpoints=c.DIFFUSION_CHECKPOINTS if stage=='Z' else t.response_checkpoints(n)
    if all((root/f'u{u}.json').exists() for u in checkpoints):return
    config=c.diffusion_configs(True)[i] if stage=='Z' else t.response_configs(n)[i];started=time.time()
    if stage=='Z':
        train,valid,_=[x[:,3:] for x in c.dev(1,n,s)];condition=None;groups=c.read(t.p.RUN/'protocol.json')['categorical_z_groups']
    else:
        with np.load(t.TUNE/'inputs'/f'g{g}_n{n}_s{s}.npz') as data:a={k:data[k] for k in data.files}
        train,condition=a['train_target'],a['train_z'];groups=None
    def callback(u,model):
        path=root/f'u{u}.json'
        if path.exists():return
        model.save(root/f'u{u}.npz')
        if stage=='Z':
            seed=c.seed(5,1,n) if s==0 else c.seed(5,1,n,s)
            q=model.generate(None,seed,size=4000);es=empirical_energy(q,valid,c.seed(7,1,n) if s==0 else c.seed(7,1,n,s))
        else:
            seed=c.seed(10,g,n) if s==0 else c.seed(10,g,n,s)
            q=np.column_stack((model.generate(a['fresh_z'],seed)+a['fresh_mean'],a['fresh_z']))
            energy=model.generate(a['energy_z'],c.seed(11,g,n) if s==0 else c.seed(11,g,n,s))+a['energy_mean']
            es,_=conditional_energy(energy,a['energy_truth'],a['response_scale'])
        np.savez_compressed(root/f'u{u}_draws.npz',generated=q)
        c.atomic(path,dict(g=g,n=n,split=s,candidate=i,updates=u,config=config,validation_energy=es,model_sha256=c.sha(root/f'u{u}.npz'),reused_original_development_weights=s==0 and (stage=='Z' or n!=500)))
    if s==0 and (stage=='Z' or n!=500):
        source=t.p.OLD/('z_development' if stage=='Z' else 'conditional_development/boosted_residual')/(f'd1_n{n}_c{i}' if stage=='Z' else f'g{g}_n{n}_c{i}')
        for u in c.DIFFUSION_CHECKPOINTS:callback(u,Diffusion.load(source/f'u{u}.npz','cuda'))
    else:
        seed=c.seed(4,1,n,i,s) if stage=='Z' else c.seed(8,g,n,i) if s==0 else c.seed(8,g,n,i,s)
        if 0 in checkpoints:callback(0,fit_diffusion(train,condition,config,seed,[0],lambda u,m:None,groups))
        fit_diffusion(train,condition,config,seed,[u for u in checkpoints if u>0],callback,groups)
    c.atomic(root/'complete.json',dict(stage=stage,g=g,n=n,split=s,candidate=i,seconds=time.time()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['Z','response']);parser.add_argument('case',nargs=4,type=int);args=parser.parse_args()
    initialize();worker(args.stage,*args.case)
