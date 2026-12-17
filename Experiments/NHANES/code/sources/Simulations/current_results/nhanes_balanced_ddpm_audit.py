"""Saved-weight replay of fresh Z and transformed residual generation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import time
import numpy as np
from . import nhanes_balanced_ddpm_full30 as q
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion
from .conditional_diffusion_gpu import initialize


def main():
    initialize();assert c.read(q.RUN/'complete.json')['completed'];manifest=c.read(q.RUN/'analysis_manifest.json');rows=[]
    for n in [500,2000,8000]:
        zmodel=Diffusion.load(q.RUN/'Z'/q.p.zkey(n,2)/'model.npz','cuda')
        for g in [1,2]:
            k=q.p.key(g,n,2);spec=manifest[k];a=np.load(q.RUN/'inputs'/f'{k}.npz');z=np.load(q.RUN/'Z'/q.p.zkey(n,2)/f'draws_g{g}.npz');draw=np.load(q.RUN/'models'/k/'draws.npz')
            model=Diffusion.load(q.RUN/'models'/k/'model.npz','cuda');loc,factor=a['residual_location'],a['residual_factor']
            for name,size in [('diagnostic',20000),('release',20*n)]:
                zz=zmodel.generate(None,spec[name+'_z_seed'],size=size);np.testing.assert_array_equal(zz,z[name])
                value=np.column_stack((model.generate(zz,spec[name+'_xy_seed'])@factor.T+loc+a[name+'_mean'],zz))
                np.testing.assert_array_equal(value,draw['generated' if name=='diagnostic' else 'release'])
            rows.append(dict(g=g,n=n,replication=2,Z_and_response_replays_exact=True));print('Balanced sampler replay',g,n,flush=True)
    c.atomic(q.RUN/'sampler_replay.json',dict(passed=True,cases=rows,original_DDPM_class=True,correct_inverse_residual_transform=True,no_empirical_Z_sampling=True,completed_unix=time.time()))


if __name__=='__main__':main()
