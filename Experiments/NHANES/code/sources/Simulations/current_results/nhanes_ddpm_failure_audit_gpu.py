"""Controlled two-replicate tests of training duration and residual whitening."""
import argparse
import time
import numpy as np
from . import nhanes_ddpm_failure_audit as a
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion,fit_diffusion
from .conditional_diffusion_gpu import initialize,conditional_energy


def coefficient_from_covariance(cov):return np.linalg.solve(cov[:2,:2],cov[:2,2])


def conditional_check(model,arrays,location,factor,case,variant):
    result={}
    for generated in [False,True]:
        name='generated_Z' if generated else 'real_Z';ids=arrays['generated_context_ids' if generated else 'real_context_ids']
        z=arrays['release_z'][ids] if generated else arrays['held'][ids,3:]
        offset=arrays['release_mean'][ids] if generated else arrays['mean_held'][ids]
        r=model.generate(np.tile(z,(128,1)),c.seed(2026112494,*case,int(generated)))@factor.T+location
        blocks=r.reshape(128,len(z),3);mean=blocks.mean(0);center=blocks-mean
        cov=np.einsum('dci,dcj->cij',center,center)/127;average=cov.mean(0);beta=coefficient_from_covariance(average)
        groups=np.array_split(np.arange(len(z)),16);leave=[]
        for ix in groups:leave.append(coefficient_from_covariance((cov.sum(0)-cov[ix].sum(0))/(len(z)-len(ix))))
        leave=np.array(leave);se=np.sqrt(15/16*np.sum((leave-leave.mean(0))**2,0))
        row=dict(estimate=beta.tolist(),MCSE=se.tolist(),mean_conditional_covariance=average.tolist(),contexts=len(z),draws_per_context=128)
        if generated:
            truth=arrays['generated_context_downstream_mean'];half1=blocks[:64].mean(0)+offset;half2=blocks[64:].mean(0)+offset
            row['downstream_mean_MSE_against_model_mean']=np.mean((half1-truth)*(half2-truth)/arrays['response_scale']**2,0).tolist()
        else:
            energy,_=conditional_energy(np.concatenate([blocks[j]+offset for j in range(4)]),arrays['held'][ids,:3],arrays['response_scale'])
            row['heldout_conditional_energy']=energy
        result[name]=row
    return result


def run(case):
    k=a.p.key(*case);done=a.RUN/'gpu'/f'{k}.json'
    if done.exists():return
    selected=c.read(a.p.RUN/'selections_frozen.json')['conditional'][f'g{case[0]}_n{case[1]}_boosted_residual'];config=selected['config']
    with np.load(a.RUN/'inputs'/f'{k}.npz') as data:arrays={name:data[name] for name in data.files}
    spec=c.read(a.p.RUN/'analysis_manifest.json')[k];stats={};started=time.time()
    for whiten in [False,True]:
        loc=arrays['residual_location'] if whiten else np.zeros(3);factor=arrays['residual_factor'] if whiten else np.eye(3)
        target=arrays['whitened_target'] if whiten else arrays['train_target']
        def callback(update,model):
            variants=(['whitened_selected'] if update==selected['updates'] else [])+(['whitened_longer'] if update==4000 else []) if whiten else (['longer'] if update==4000 else [])
            if not whiten and update==selected['updates']:
                with np.load(a.p.RUN/'models'/k/'model.npz') as old:
                    for name,value in model.net.state_dict().items():np.testing.assert_array_equal(value.cpu().numpy(),old[name])
                stats['original_checkpoint_exact']=True
                stats['original_conditional_check']=conditional_check(model,arrays,loc,factor,case,'original')
            for variant in variants:
                folder=a.RUN/'variants'/variant/k;folder.mkdir(parents=True,exist_ok=True);model.save(folder/'model.npz')
                release=model.generate(arrays['release_z'],spec['release_xy_seed'])@factor.T+loc+arrays['release_mean']
                np.savez_compressed(folder/'release.npz',matrix=np.column_stack((release,arrays['release_z'])))
                check=conditional_check(model,arrays,loc,factor,case,variant)
                c.atomic(folder/'generated.json',dict(case=case,variant=variant,updates=update,config=config,conditional_check=check,model_sha256=c.sha(folder/'model.npz')))
        fit_diffusion(target,arrays['train'][:,3:],config,c.seed(14,*case),sorted(set([selected['updates'],4000])),callback)
    stats.update(case=case,seconds=time.time()-started);c.atomic(done,stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('case',nargs=3,type=int);args=parser.parse_args();initialize();run(tuple(args.case))
