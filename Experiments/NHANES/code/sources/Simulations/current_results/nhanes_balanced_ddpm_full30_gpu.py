"""Balanced NHANES full30 workers, with real-data joint residual whitening."""
import argparse
import shutil
import time
import numpy as np
import torch
from . import nhanes_balanced_ddpm_full30 as q
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,fit_diffusion
from .conditional_diffusion_gpu import initialize,save_loss
from .housing_ddpm_a5a_metrics import mean_scores


def Z(n,r):
    root=q.RUN/'Z'/q.p.zkey(n,r);root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():return
    selected=c.read(q.RUN/'selections_frozen.json')['z']['choices'][f'd1_n{n}'];config=selected['config'];groups=c.read(q.RUN/'protocol.json')['categorical_z_groups'];train,test,other=[x[:,3:] for x in c.data(1,n,r)]
    reuse=n!=500 or r<2
    source=q.SOURCE/'Z'/q.p.zkey(n,r) if n!=500 else q.AUDIT/'balance/Z500/Z'/f'r{r}'/'u500'
    if reuse:
        shutil.copy2(source/'model.npz',root/'model.npz');shutil.copy2(source/('losses.npz'),root/'losses.npz')
        native=c.read(source/'complete.json')['native'] if n!=500 else c.read(source/'native.json')
    else:
        if not (root/'model.npz').exists():fit_diffusion(train,None,config,c.seed(12,1,n,r),[500],lambda u,m:m.save(root/'model.npz'),groups)
        model=Diffusion.load(root/'model.npz','cuda');native=save_loss(root/'losses.npz',model,train,np.vstack((test,other)),None,None,c.seed(13,1,n,r))
    model=Diffusion.load(root/'model.npz','cuda');manifest=c.read(q.RUN/'analysis_manifest.json')
    for g in [1,2]:
        spec=manifest[q.p.key(g,n,r)];z=model.generate(None,spec['diagnostic_z_seed'],size=20000);release=model.generate(None,spec['release_z_seed'],size=20*n)
        q.p.legal_z(z,groups);q.p.legal_z(release,groups);np.savez_compressed(root/f'draws_g{g}.npz',diagnostic=z,release=release)
    c.atomic(root/'complete.json',dict(n=n,replication=r,updates=selected['updates'],config=config,native=native,model_sha256=c.sha(root/'model.npz'),explicitly_reused=reuse))


def response(g,n,r):
    case=(g,n,r);k=q.p.key(*case);root=q.RUN/'models'/k;root.mkdir(parents=True,exist_ok=True)
    if (root/'complete.json').exists():return
    started=time.time();selected=q.choice(g,n);f=selected['family'];u=selected['response_updates'];config=c.read(q.RUN/'selections_frozen.json')['conditional'][f'g{g}_n{n}_boosted_residual']['config']
    with np.load(q.RUN/'inputs'/f'{k}.npz') as data:a={name:data[name] for name in data.files}
    reuse=r<2 or (g==2 and n==8000)
    if reuse:
        if n==500:source=q.AUDIT/'variants/whitened_selected'/k/'model.npz'
        elif g==1 and n==8000:source=q.AUDIT/'variants/whitened_longer'/k/'model.npz'
        elif g==2 and n==8000:source=q.SOURCE/'models'/k/'model.npz'
        else:source=q.AUDIT/'balance/candidates'/k/f'{f}_u{u}_small/model.npz'
        shutil.copy2(source,root/'model.npz')
    elif not (root/'model.npz').exists():fit_diffusion(a['fit_target'],a['train'][:,3:],config,c.seed(14,*case),[u],lambda update,m:m.save(root/'model.npz'))
    model=Diffusion.load(root/'model.npz','cuda');native=save_loss(root/'losses.npz',model,a['fit_target'],a['fit_held'],a['train'][:,3:],a['held'][:,3:],c.seed(15,*case),a['fit_deployed'])
    spec=c.read(q.RUN/'analysis_manifest.json')[k];loc,factor=a['residual_location'],a['residual_factor']
    gen=lambda z,seed:model.generate(z,seed)@factor.T+loc
    diagnostic=np.column_stack((gen(a['diagnostic_z'],spec['diagnostic_xy_seed'])+a['diagnostic_mean'],a['diagnostic_z']))
    release=np.column_stack((gen(a['release_z'],spec['release_xy_seed'])+a['release_mean'],a['release_z']))
    if g==2 and n==8000:mean=c.read(q.SOURCE/'models'/k/'complete.json')['raw_conditional_mean'];per=[np.zeros((0,3)),np.zeros((0,3))]
    else:
        risks=[];per=[]
        for j,(real,ids,offset) in enumerate([(a['train'],a['train_ids'],a['mean_train']),(a['held'],a['test_ids'],a['mean_held'])]):
            draw=gen(np.tile(real[ids,3:],(64,1)),q.p.eval_seed(27,g,n,r,j))+np.tile(offset[ids],(64,1));mse,pr=mean_scores(draw.reshape(64,len(ids),3),real[ids,:3],a['response_scale']);risks.append(mse);per.append(pr)
        mean=dict(train_mse=float(risks[0].mean()),test_mse=float(risks[1].mean()),train_by_response=risks[0].tolist(),test_by_response=risks[1].tolist(),gap_percent=float(100*(risks[1].mean()/risks[0].mean()-1)),draws=64,descriptive_only=True)
    np.savez_compressed(root/'draws.npz',generated=diagnostic,release=release,mean_train_per_record=per[0],mean_test_per_record=per[1]);np.savez_compressed(root/'residual_transform.npz',location=loc,factor=factor)
    c.atomic(root/'complete.json',dict(g=g,n=n,replication=r,config=config,updates=u,family=f,native=native,raw_conditional_mean=mean,model_sha256=c.sha(root/'model.npz'),draws_sha256=c.sha(root/'draws.npz'),
        input_sha256=c.sha(q.RUN/'inputs'/f'{k}.npz'),explicitly_reused=reuse,seconds=time.time()-started))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['Z','response']);parser.add_argument('case',nargs='+',type=int);args=parser.parse_args();initialize();globals()[args.stage](*args.case)
