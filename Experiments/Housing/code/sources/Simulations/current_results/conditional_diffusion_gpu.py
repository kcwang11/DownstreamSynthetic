"""CUDA stages for the two-replication, two-stage conditional DDPM pilot."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import shutil
import time
import numpy as np
import torch
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,NeuralMeans,fit_diffusion,fit_mean_nn


def initialize():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);assert torch.cuda.is_available()


def save_loss(path,model,train,test,ztrain,ztest,base_seed,deploy=None):
    train_loss=model.losses(train,ztrain,c.seed(base_seed,0),draws=2);test_loss=model.losses(test,ztest,c.seed(base_seed,1),draws=2)
    output=dict(train_per_record=train_loss.mean((0,1)),test_per_record=test_loss.mean((0,1)),train_per_timestep=train_loss.mean((0,2)),test_per_timestep=test_loss.mean((0,2)))
    result=dict(train_mse=float(train_loss.astype(float).mean()),test_mse=float(test_loss.astype(float).mean()),train_seed=c.seed(base_seed,0),test_seed=c.seed(base_seed,1),draws=2,timesteps=200)
    for name,a,b in [('early',0,20),('middle',20,100),('late',100,200)]:result[name+'_train_mse']=float(train_loss[:,a:b].astype(float).mean());result[name+'_test_mse']=float(test_loss[:,a:b].astype(float).mean())
    if deploy is not None:
        deployed=model.losses(deploy,ztrain,c.seed(base_seed,2),draws=2);output['deployed_train_per_record']=deployed.mean((0,1));result['deployed_train_mse']=float(deployed.astype(float).mean());result['deployed_train_seed']=c.seed(base_seed,2)
    np.savez_compressed(path,**output);return result


def nn_development():
    tasks=[(g,n,s,i) for g in range(3) for n in [500,2000,8000] for s in range(3) for i in range(len(c.nn_configs(g)))];start=time.time()
    for done,(g,n,s,i) in enumerate(tasks,1):
        folder=c.RUN/'nn_development'/f'g{g}_n{n}_s{s}_c{i}';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'complete.json').exists():
            train,valid,_=c.dev(g,n,s);k=c.k(g);scale=train[:,:k].std(0);config=c.nn_configs(g)[i]
            def callback(u,model):
                model.save(folder/f'u{u}.npz');a=((model.predict(train[:,k:])-train[:,:k])/scale)**2;b=((model.predict(valid[:,k:])-valid[:,:k])/scale)**2
                c.atomic(folder/f'u{u}.json',dict(g=g,n=n,split=s,candidate=i,updates=u,config=config,train_by_factor=a.mean(0).tolist(),validation_by_factor=b.mean(0).tolist(),train_mse=float(a.mean()),validation_mse=float(b.mean()),model_sha256=c.sha(folder/f'u{u}.npz')))
            fit_mean_nn(train[:,k:],train[:,:k],config,c.seed(1,g,n,s,i),c.CHECKPOINTS,callback)
            c.atomic(folder/'complete.json',dict(g=g,n=n,split=s,candidate=i))
        c.progress('nn_development',done,len(tasks),start);print('NN development',done,len(tasks),flush=True)


def nn_contexts():
    choices=c.read(c.RUN/'mean_choices_frozen.json')['choices'];tasks=[('dev',g,n,0) for g in range(3) for n in [500,2000,8000]]+[('pilot',*t) for t in c.cases()];start=time.time()
    for done,(phase,g,n,index) in enumerate(tasks,1):
        target=c.RUN/'nn_contexts'/phase/c.key(g,n,index);target.mkdir(parents=True,exist_ok=True)
        if not (target/'complete.json').exists():
            choice=choices[f'g{g}_n{n}']['nn'];config=choice['config'];u=choice['updates'];k=c.k(g)
            if phase=='dev':train,valid,_=c.dev(g,n,0);source=c.RUN/'data'/f'dev_{c.key(g,n,0)}.npz';held=valid
            else:
                train,test,other=c.data(g,n,index);held=np.concatenate((test,other));source=c.RUN/'data'/f'pilot_{c.key(g,n,index)}.npz'
            folds=np.load(source)['fold_ids'];prediction=np.empty_like(train[:,:k])
            for fold in range(5):
                a=np.flatnonzero(folds!=fold);b=np.flatnonzero(folds==fold)
                def callback(update,model):
                    prediction[b]=model.predict(train[b,k:]);model.save(target/f'fold{fold}.npz')
                fit_mean_nn(train[a,k:],train[a,:k],config,c.seed(2,int(phase=='pilot'),g,n,index,fold),[u],callback)
            if phase=='dev':
                src=c.RUN/'nn_development'/f'g{g}_n{n}_s0_c{choice["candidate"]}'/f'u{u}.npz';shutil.copy2(src,target/'full.npz');model=NeuralMeans.load(target/'full.npz','cuda')
            else:
                model=fit_mean_nn(train[:,k:],train[:,:k],config,c.seed(3,g,n,index),[u],lambda update,m:m.save(target/'full.npz'))
            ptr=model.predict(train[:,k:]);pte=model.predict(held[:,k:]);np.savez_compressed(target/'residuals.npz',train_residual=train[:,:k]-prediction,train_deployed_residual=train[:,:k]-ptr,mean_train=ptr,mean_test=pte,oof_prediction=prediction)
            c.atomic(target/'complete.json',dict(phase=phase,g=g,n=n,index=index,config=config,updates=u,model_sha256=c.sha(target/'full.npz'),residuals_sha256=c.sha(target/'residuals.npz')))
        c.progress('nn_contexts',done,len(tasks),start);print('NN contexts',done,len(tasks),flush=True)


def empirical_energy(q,y,seed):
    rng=np.random.default_rng(seed);a=q[rng.integers(len(q),size=2048)];b=q[rng.integers(len(q),size=2048)];truth=y[rng.integers(len(y),size=2048)]
    return float((np.linalg.norm(a-truth,axis=1)-.5*np.linalg.norm(a-b,axis=1)).mean())


def z_development():
    tasks=[(d,n,i) for d in [0,1] for n in [500,2000,8000] for i in range(2)];protocol=c.read(c.RUN/'protocol.json');start=time.time()
    for done,(d,n,i) in enumerate(tasks,1):
        folder=c.RUN/'z_development'/f'd{d}_n{n}_c{i}';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'complete.json').exists():
            g=d;train,valid,_=c.dev(g,n,0);k=c.k(g);train,valid=train[:,k:],valid[:,k:];groups=[] if not d else protocol['categorical_z_groups'];config=c.diffusion_configs(True)[i]
            def callback(u,model):
                model.save(folder/f'u{u}.npz');q=model.generate(None,c.seed(5,d,n),size=4000);np.savez_compressed(folder/f'u{u}_draws.npz',generated=q)
                a=model.losses(train,None,c.seed(6,d,n,0),draws=1,steps=np.arange(2,200,5));b=model.losses(valid,None,c.seed(6,d,n,1),draws=1,steps=np.arange(2,200,5))
                c.atomic(folder/f'u{u}.json',dict(d=d,n=n,candidate=i,updates=u,config=config,train_mse=float(a.mean()),validation_mse=float(b.mean()),validation_energy=empirical_energy(q,valid,c.seed(7,d,n)),model_sha256=c.sha(folder/f'u{u}.npz')))
            fit_diffusion(train,None,config,c.seed(4,d,n,i),c.DIFFUSION_CHECKPOINTS,callback,groups)
            c.atomic(folder/'complete.json',dict(d=d,n=n,candidate=i))
        c.progress('z_development',done,len(tasks),start);print('Z development',done,len(tasks),flush=True)


def conditional_energy(generated,truth,scale):
    blocks=generated.reshape(4,len(truth),-1);distance=np.linalg.norm((blocks-truth[None,:,:])/scale,axis=2).mean(0)
    distance-=.25*(np.linalg.norm((blocks[0]-blocks[1])/scale,axis=1)+np.linalg.norm((blocks[2]-blocks[3])/scale,axis=1))
    return float(distance.mean()),distance


def conditional_mean_mse(generated,truth,scale):
    """Cross-products of independent draws remove Monte Carlo mean variance."""
    error=(generated.reshape(4,len(truth),-1)-truth[None,:,:])/scale
    return (error.sum(0)**2-(error**2).sum(0))/12


def conditional_development():
    tasks=[(g,n,v,i) for g in range(3) for n in [500,2000,8000] for v in c.VARIANTS for i in range(2)];start=time.time()
    for done,(g,n,variant,i) in enumerate(tasks,1):
        folder=c.RUN/'conditional_development'/variant/f'g{g}_n{n}_c{i}';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'complete.json').exists():
            with np.load(c.RUN/'dev_inputs'/variant/f'g{g}_n{n}.npz') as d:arrays={k:d[k].copy() for k in d.files}
            config=c.diffusion_configs(False)[i]
            def callback(u,model):
                model.save(folder/f'u{u}.npz');a=model.losses(arrays['train_target'],arrays['train_z'],c.seed(9,g,n,0),draws=1,steps=np.arange(2,200,5));b=model.losses(arrays['validation_target'],arrays['validation_z'],c.seed(9,g,n,1),draws=1,steps=np.arange(2,200,5))
                generated=model.generate(arrays['fresh_z'],c.seed(10,g,n))+arrays['fresh_mean'];np.savez_compressed(folder/f'u{u}_draws.npz',generated=np.column_stack((generated,arrays['fresh_z'])))
                q=model.generate(arrays['energy_z'],c.seed(11,g,n))+arrays['energy_mean'];es,_=conditional_energy(q,arrays['energy_truth'],arrays['response_scale'])
                c.atomic(folder/f'u{u}.json',dict(g=g,n=n,variant=variant,candidate=i,updates=u,config=config,train_mse=float(a.mean()),validation_mse=float(b.mean()),validation_energy=es,model_sha256=c.sha(folder/f'u{u}.npz')))
            fit_diffusion(arrays['train_target'],arrays['train_z'],config,c.seed(8,g,n,i),c.DIFFUSION_CHECKPOINTS,callback)
            c.atomic(folder/'complete.json',dict(g=g,n=n,variant=variant,candidate=i))
        c.progress('conditional_development',done,len(tasks),start);print('Conditional development',done,len(tasks),flush=True)


def z_pilot():
    choices=c.read(c.RUN/'z_choices_frozen.json')['choices'];manifest=c.read(c.RUN/'analysis_manifest.json');protocol=c.read(c.RUN/'protocol.json');start=time.time()
    for done,(d,n,r) in enumerate(c.zcases(),1):
        folder=c.RUN/'z_models'/c.zkey(d,n,r);folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'complete.json').exists():
            assert r<2;g=d;train,test,other=c.data(g,n,r);k=c.k(g);train,held=train[:,k:],np.concatenate((test,other))[:,k:];choice=choices[f'd{d}_n{n}'];config=choice['config'];groups=[] if not d else protocol['categorical_z_groups']
            model=fit_diffusion(train,None,config,c.seed(12,d,n,r),[choice['updates']],lambda u,m:m.save(folder/'model.npz'),groups)
            losses=save_loss(folder/'losses.npz',model,train,held,None,None,c.seed(13,d,n,r));record=dict(d=d,n=n,replication=r,config=config,updates=choice['updates'],model_sha256=c.sha(folder/'model.npz'),**losses)
            c.atomic(folder/'complete.json',record)
        model=Diffusion.load(folder/'model.npz','cuda')
        for g in ([0] if d==0 else [1,2]):
            destination=c.RUN/'z_draws'/c.key(g,n,r);destination.mkdir(parents=True,exist_ok=True);spec=manifest[c.key(g,n,r)]
            for name,size in [('diagnostic',20000),('release',20*n)]:
                path=destination/(name+'.npz')
                if not path.exists():np.savez_compressed(path,z=model.generate(None,spec[name+'_z_seed'],size=size))
        c.progress('z_pilot',done,len(c.zcases()),start);print('Z pilot',done,len(c.zcases()),flush=True)


def conditional_pilot():
    choices=c.read(c.RUN/'selections_frozen.json')['conditional'];manifest=c.read(c.RUN/'analysis_manifest.json');tasks=[(*t,v) for t in c.cases() for v in c.VARIANTS];start=time.time()
    for done,(g,n,r,variant) in enumerate(tasks,1):
        folder=c.model_folder(g,n,r,variant);folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'complete.json').exists():
            assert r<2
            with np.load(c.input_path(g,n,r,variant)) as d:a={k:d[k].copy() for k in d.files}
            choice=choices[f'g{g}_n{n}_{variant}'];model=fit_diffusion(a['train_target'],a['train_z'],choice['config'],c.seed(14,g,n,r),[choice['updates']],lambda u,m:m.save(folder/'model.npz'))
            losses=save_loss(folder/'losses.npz',model,a['train_target'],a['test_target'],a['train_z'],a['test_z'],c.seed(15,g,n,r),a['train_deployed_target'])
            spec=manifest[c.key(g,n,r)];target=c.RUN/'draws'/variant;target.mkdir(parents=True,exist_ok=True)
            q=model.generate(a['diagnostic_z'],spec['diagnostic_xy_seed'])+a['diagnostic_mean'];release=model.generate(a['release_z'],spec['release_xy_seed'])+a['release_mean']
            energy_draw=model.generate(a['energy_z'],c.seed(16,g,n,r))+a['energy_mean'];es,score=conditional_energy(energy_draw,a['energy_truth'],a['response_scale']);mean_test=conditional_mean_mse(energy_draw,a['energy_truth'],a['response_scale']);training_draw=model.generate(a['mean_train_z'],c.seed(17,g,n,r))+a['mean_train_offset'];mean_train=conditional_mean_mse(training_draw,a['mean_train_truth'],a['response_scale'])
            np.savez_compressed(target/f'{c.key(g,n,r)}.npz',generated=np.column_stack((q,a['diagnostic_z'])),release=np.column_stack((release,a['release_z'])),conditional_energy_per_record=score,mean_train_mse_per_record_factor=mean_train,mean_test_mse_per_record_factor=mean_test)
            record=dict(g=g,n=n,replication=r,variant=variant,config=choice['config'],updates=choice['updates'],model_sha256=c.sha(folder/'model.npz'),draws_sha256=c.sha(target/f'{c.key(g,n,r)}.npz'),conditional_energy=es,conditional_mean_train_mse_by_factor=mean_train.mean(0).tolist(),conditional_mean_test_mse_by_factor=mean_test.mean(0).tolist(),conditional_mean_train_mse=float(mean_train.mean()),conditional_mean_test_mse=float(mean_test.mean()),conditional_mean_mse_method='Unbiased four-draw cross-product estimate, standardized original response units, Z-only conditioning',input_sha256=c.sha(c.input_path(g,n,r,variant)),selection_sha256=c.sha(c.RUN/'selections_frozen.json'),**losses)
            c.atomic(folder/'complete.json',record)
        c.progress('conditional_pilot',done,len(tasks),start);print('Conditional pilot',done,len(tasks),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['nn_development','nn_contexts','z_development','conditional_development','z_pilot','conditional_pilot']);args=parser.parse_args();initialize();globals()[args.phase]()


if __name__=='__main__':main()
