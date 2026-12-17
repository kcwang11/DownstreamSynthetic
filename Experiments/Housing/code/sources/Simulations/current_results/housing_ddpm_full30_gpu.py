"""Original Gaussian-reference DDPM fits,without architecture or tuning changes."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from . import housing_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,fit_diffusion
from .conditional_diffusion_gpu import save_loss
from .housing_ddpm_a5a_metrics import mean_scores


def Z(n,r):
    k=p.key(n,r);folder=p.RUN/'Z'/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    start=time.time();choice=c.read(p.RUN/'selections_frozen.json')['z']['choices'][f'd0_n{n}'];config=choice['config']
    train,test,other=[a[:,2:] for a in c.data(0,n,r)];held=np.vstack((test,other));spec=c.read(p.RUN/'analysis_manifest.json')[k]
    if r<2:
        source=p.OLD/'z_models'/f'd0_n{n}_r{r}';native=c.read(source/'complete.json')
        shutil.copy2(source/'model.npz',folder/'model.npz');shutil.copy2(source/'losses.npz',folder/'losses.npz')
        original=p.OLD/'z_draws'/k
        q=np.load(original/'diagnostic.npz')['z'];release=np.load(original/'release.npz')['z']
        reuse=dict(explicitly_reused=True,source=str(source),source_model_sha256=c.sha(source/'model.npz'))
    else:
        if not (folder/'model.npz').exists():fit_diffusion(train,None,config,c.seed(12,0,n,r),[choice['updates']],lambda u,m:m.save(folder/'model.npz'))
        model=Diffusion.load(folder/'model.npz','cuda');assert model.config==config
        native=save_loss(folder/'losses.npz',model,train,held,None,None,c.seed(13,0,n,r))
        q=model.generate(None,spec['diagnostic_z_seed'],size=20000);release=model.generate(None,spec['release_z_seed'],size=20*n)
        reuse=dict(explicitly_reused=False)
    np.savez_compressed(folder/'draws.npz',diagnostic=q,release=release)
    c.atomic(folder/'complete.json',dict(n=n,replication=r,config=config,updates=choice['updates'],native=native,model_sha256=c.sha(folder/'model.npz'),draws_sha256=c.sha(folder/'draws.npz'),seconds=time.time()-start,**reuse))
    print('Original Z complete',n,r,round(time.time()-start,1),flush=True)


def response(n,r):
    k=p.key(n,r);folder=p.RUN/'models'/k;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    start=time.time();choice=c.read(p.RUN/'selections_frozen.json')['conditional'][f'g0_n{n}_boosted_residual'];config=choice['config']
    with np.load(p.RUN/'inputs'/f'{k}.npz') as source:a={name:source[name] for name in source.files}
    spec=c.read(p.RUN/'analysis_manifest.json')[k]
    if r<2:
        original=p.OLD/'models/boosted_residual'/k;shutil.copy2(original/'model.npz',folder/'model.npz');shutil.copy2(original/'losses.npz',folder/'losses.npz')
        native=c.read(original/'complete.json');source=p.OLD/'draws/boosted_residual'/f'{k}.npz'
        with np.load(source) as data:q,release=data['generated'],data['release']
        np.testing.assert_array_equal(q[:,2:],a['diagnostic_z']);np.testing.assert_array_equal(release[:,2:],a['release_z'])
        reuse=dict(explicitly_reused=True,source=str(original),source_model_sha256=c.sha(original/'model.npz'),source_draws_sha256=c.sha(source))
    else:
        if not (folder/'model.npz').exists():fit_diffusion(a['train_target'],a['train'][:,2:],config,c.seed(14,0,n,r),[choice['updates']],lambda u,m:m.save(folder/'model.npz'))
        model=Diffusion.load(folder/'model.npz','cuda');assert model.config==config
        native=save_loss(folder/'losses.npz',model,a['train_target'],a['held_target'],a['train'][:,2:],a['held'][:,2:],c.seed(15,0,n,r),a['deployed_target'])
        q=np.column_stack((model.generate(a['diagnostic_z'],spec['diagnostic_xy_seed'])+a['diagnostic_mean'],a['diagnostic_z']))
        release=np.column_stack((model.generate(a['release_z'],spec['release_xy_seed'])+a['release_mean'],a['release_z']))
        reuse=dict(explicitly_reused=False)
    model=Diffusion.load(folder/'model.npz','cuda');assert model.config==config
    query=a['query_z'];cq=model.generate(np.repeat(query,64,axis=0),p.eval_seed(26,n,r))+np.repeat(a['query_mean'],64,axis=0)
    means=[];per_records=[]
    for j,(real,ids,offset) in enumerate([(a['train'],a['train_ids'],a['mean_train']),(a['held'],a['test_ids'],a['mean_held'])]):
        draw=model.generate(np.tile(real[ids,2:],(64,1)),p.eval_seed(27,n,r,j))+np.tile(offset[ids],(64,1))
        mse,per=mean_scores(draw.reshape(64,len(ids),2),real[ids,:2],a['response_scale']);means.append(mse);per_records.append(per)
    raw_mean=dict(train_mse=float(means[0].mean()),test_mse=float(means[1].mean()),train_mse_by_factor=means[0].tolist(),test_mse_by_factor=means[1].tolist(),
        gap_percent=float(100*(means[1].mean()/means[0].mean()-1)),draws_per_context=64,train_contexts=len(a['train_ids']),test_contexts=len(a['test_ids']),descriptive_only=True)
    if r<2:
        prior=c.read(c.ROOT/'housing_ddpm_a5a_retry_20261123/run_v1/old_comparison'/f'{k}.json')
        np.testing.assert_allclose([raw_mean['train_mse'],raw_mean['test_mse']],[prior['train_mse'],prior['test_mse']],rtol=1e-12,atol=1e-12)
    np.savez_compressed(folder/'draws.npz',generated=q,release=release,query_z=query,conditional_draws=cq.reshape(len(query),64,2),
        mean_train_per_record=per_records[0],mean_test_per_record=per_records[1])
    c.atomic(folder/'complete.json',dict(n=n,replication=r,config=config,updates=choice['updates'],native=native,raw_conditional_mean=raw_mean,
        model_sha256=c.sha(folder/'model.npz'),draws_sha256=c.sha(folder/'draws.npz'),input_sha256=c.sha(p.RUN/'inputs'/f'{k}.npz'),seconds=time.time()-start,**reuse))
    print('Original conditional complete',n,r,round(time.time()-start,1),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['Z','response']);parser.add_argument('n',type=int);parser.add_argument('r',type=int);args=parser.parse_args()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);assert torch.cuda.is_available()
    globals()[args.stage](args.n,args.r)


if __name__=='__main__':main()
