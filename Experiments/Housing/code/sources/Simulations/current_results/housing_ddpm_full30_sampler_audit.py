"""Independent saved-weight replay of both DDPM samplers on three new cases."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import time
import numpy as np
import torch
from . import housing_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .conditional_diffusion_models import Diffusion


def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    records=[];manifest=c.read(p.RUN/'analysis_manifest.json')
    for n in [500,2000,8000]:
        r=2;k=p.key(n,r);spec=manifest[k];a=np.load(p.RUN/'inputs'/f'{k}.npz');z=np.load(p.RUN/'Z'/k/'draws.npz');q=np.load(p.RUN/'models'/k/'draws.npz')
        marginal=Diffusion.load(p.RUN/'Z'/k/'model.npz','cuda');conditional=Diffusion.load(p.RUN/'models'/k/'model.npz','cuda')
        for name,size in [('diagnostic',20000),('release',20*n)]:
            zz=marginal.generate(None,spec[name+'_z_seed'],size=size);np.testing.assert_array_equal(zz,z[name])
            xy=conditional.generate(zz,spec[name+'_xy_seed'])+a[name+'_mean'];full=q['generated' if name=='diagnostic' else 'release']
            np.testing.assert_array_equal(full,np.column_stack((xy,zz)))
        records.append(dict(n=n,replication=r,diagnostic_and_release_Z_exact=True,diagnostic_and_release_XY_exact=True))
        print('Independent original sampler replay',n,r,flush=True)
    c.atomic(p.RUN/'sampler_replay.json',dict(passed=True,checks=records,uses_original_Gaussian_reference_DDPM=True,completed_unix=time.time()))


if __name__=='__main__':main()
