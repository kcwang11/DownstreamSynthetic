"""NHANES workers using exactly the original Housing DDPM model class."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import shutil
import time
import numpy as np
import torch
from . import nhanes_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,fit_diffusion
from .conditional_diffusion_gpu import save_loss
from .housing_ddpm_a5a_metrics import mean_scores


def Z(n,r):
    p.require_started();folder=p.RUN/'Z'/p.zkey(n,r);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    started=time.time();selected=c.read(p.RUN/'selections_frozen.json')['z']['choices'][f'd1_n{n}'];config=selected['config']
    groups=c.read(p.RUN/'protocol.json')['categorical_z_groups'];train,test,other=[a[:,3:] for a in c.data(1,n,r)]
    for a,b in zip([train,test,other],[x[:,3:] for x in c.data(2,n,r)]):np.testing.assert_array_equal(a,b)
    if not (folder/'model.npz').exists():fit_diffusion(train,None,config,c.seed(12,1,n,r),[selected['updates']],lambda u,m:m.save(folder/'model.npz'),groups)
    model=Diffusion.load(folder/'model.npz','cuda');assert model.config==config and model.groups==groups
    native=save_loss(folder/'losses.npz',model,train,np.vstack((test,other)),None,None,c.seed(13,1,n,r))
    model=Diffusion.load(folder/'model.npz','cuda');manifest=c.read(p.RUN/'analysis_manifest.json');draw_hashes={}
    for g in [1,2]:
        spec=manifest[p.key(g,n,r)];q=model.generate(None,spec['diagnostic_z_seed'],size=20000);release=model.generate(None,spec['release_z_seed'],size=20*n)
        p.legal_z(q,groups);p.legal_z(release,groups)
        target=folder/f'draws_g{g}.npz';np.savez_compressed(target,diagnostic=q,release=release);draw_hashes[str(g)]=c.sha(target)
    c.atomic(folder/'complete.json',dict(n=n,replication=r,config=config,updates=selected['updates'],native=native,model_sha256=c.sha(folder/'model.npz'),
        draw_sha256=draw_hashes,explicitly_reused=False,seconds=time.time()-started))


def response(g,n,r):
    p.require_started();k=p.key(g,n,r);folder=p.RUN/'models'/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    started=time.time();selected=c.read(p.RUN/'selections_frozen.json')['conditional'][f'g{g}_n{n}_boosted_residual'];config=selected['config']
    with np.load(p.RUN/'inputs'/f'{k}.npz') as data:a={name:data[name] for name in data.files}
    spec=c.read(p.RUN/'analysis_manifest.json')[k]
    if not (folder/'model.npz').exists():
        fitted=fit_diffusion(a['train_target'],a['train'][:,3:],config,c.seed(14,g,n,r),[selected['updates']],lambda u,m:m.save(folder/'model.npz'))
        if selected['updates']==0:fitted.save(folder/'model.npz')
    model=Diffusion.load(folder/'model.npz','cuda');assert model.config==config
    native=save_loss(folder/'losses.npz',model,a['train_target'],a['held_target'],a['train'][:,3:],a['held'][:,3:],c.seed(15,g,n,r),a['deployed_target'])
    q=np.column_stack((model.generate(a['diagnostic_z'],spec['diagnostic_xy_seed'])+a['diagnostic_mean'],a['diagnostic_z']))
    release=np.column_stack((model.generate(a['release_z'],spec['release_xy_seed'])+a['release_mean'],a['release_z']))
    np.testing.assert_array_equal(q[:,3:],a['diagnostic_z']);np.testing.assert_array_equal(release[:,3:],a['release_z'])
    model=Diffusion.load(folder/'model.npz','cuda');assert model.location.shape==(3,) and model.condition_location.shape==(18,)
    risks=[];per_record=[]
    for j,(real,ids,offset) in enumerate([(a['train'],a['train_ids'],a['mean_train']),(a['held'],a['test_ids'],a['mean_held'])]):
        draw=model.generate(np.tile(real[ids,3:],(64,1)),p.eval_seed(27,g,n,r,j))+np.tile(offset[ids],(64,1))
        mse,per=mean_scores(draw.reshape(64,len(ids),3),real[ids,:3],a['response_scale']);risks.append(mse);per_record.append(per)
    mean=dict(train_mse=float(risks[0].mean()),test_mse=float(risks[1].mean()),train_by_response=risks[0].tolist(),test_by_response=risks[1].tolist(),
        gap_percent=float(100*(risks[1].mean()/risks[0].mean()-1)),draws=64,descriptive_only=True)
    np.savez_compressed(folder/'draws.npz',generated=q,release=release,mean_train_per_record=per_record[0],mean_test_per_record=per_record[1])
    c.atomic(folder/'complete.json',dict(g=g,n=n,replication=r,config=config,updates=selected['updates'],native=native,raw_conditional_mean=mean,
        model_sha256=c.sha(folder/'model.npz'),draws_sha256=c.sha(folder/'draws.npz'),input_sha256=c.sha(p.RUN/'inputs'/f'{k}.npz'),explicitly_reused=False,seconds=time.time()-started))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['Z','response']);parser.add_argument('case',nargs='+',type=int);args=parser.parse_args()
    p.require_started();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():raise RuntimeError('This explicit fitting worker requires the CUDA environment.')
    if len(args.case)!=(2 if args.stage=='Z' else 3):raise ValueError('Unexpected NHANES worker arguments.')
    globals()[args.stage](*args.case)


if __name__=='__main__':main()
