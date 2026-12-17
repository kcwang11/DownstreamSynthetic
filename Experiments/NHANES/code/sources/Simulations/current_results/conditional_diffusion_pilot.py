"""CPU orchestration for the three-way, two-replication conditional DDPM pilot."""
import argparse
import concurrent.futures as cf
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import joblib
import numpy as np
from sklearn.model_selection import KFold
from . import conditional_diffusion_common as c
from . import conditional_structure_pipeline as prior
from .conditional_mean_models import fit_means
from .conditional_diffusion_models import NeuralMeans
from .report import csv_rows,write_csv


def initialize():prior.old.initialize()


def prepare():
    c.RUN.mkdir(parents=True,exist_ok=True)
    if (c.RUN/'protocol.json').exists():return c.read(c.RUN/'protocol.json')
    protected=[c.SIM.parent/'current_working_draft.tex']+list((c.ROOT/'run_v1/tables').glob('*.csv'))+list((c.ROOT/'run_v1/tables').glob('*.tex'))
    gb_choices={};mean_rows=[];sources={}
    for g in range(3):
        for n in [500,2000,8000]:
            result=[]
            for candidate,config in enumerate(prior.mean_configs(g,n)):
                rr=[]
                for s in range(3):
                    cached=c.ROOT/'conditional_mean_revision/run_v1/means'/f'g{g}_n{n}_s{s}_c{14+candidate}/complete.json';v=c.read(cached);assert v['config']==dict(family='legacy',**config);rr.append(v)
                    sources[str(cached)]=c.sha(cached)
                row=dict(g=g,n=n,candidate=candidate,config=config,train_by_factor=np.mean([v['train_mse'] for v in rr],0).tolist(),validation_by_factor=np.mean([v['validation_mse'] for v in rr],0).tolist());result.append(row);mean_rows.append(row)
            ids=[min(range(4),key=lambda j:result[j]['validation_by_factor'][i]) for i in range(c.k(g))]
            gb_choices[f'g{g}_n{n}']=dict(candidates=ids,configs=[prior.mean_configs(g,n)[j] for j in ids],validation_by_factor=[result[j]['validation_by_factor'][i] for i,j in enumerate(ids)])
    c.atomic(c.RUN/'boosted_development.json',mean_rows)
    data_folder=c.RUN/'data';data_folder.mkdir(exist_ok=True)
    for g in range(3):
        for n in [500,2000,8000]:
            for phase,index in [('dev',0)]+[('pilot',r) for r in [0,1]]:
                train=c.dev(g,n,0)[0] if phase=='dev' else c.data(g,n,index)[0];folds=np.empty(len(train),dtype=int)
                for fold,(_,b) in enumerate(KFold(5,shuffle=True,random_state=c.seed(20,int(phase=='pilot'),g,n,index)).split(train)):folds[b]=fold
                np.savez_compressed(data_folder/f'{phase}_{c.key(g,n,index)}.npz',fold_ids=folds)
    from . import conditional_memorization as diagnostic
    from Simulations.nhanes_design import context as nc
    import torch
    manifest={}
    for g,n,r in c.cases():
        if not g:
            context=torch.load(diagnostic.OLD/f'remedy1_ar_full/contexts/observed_n{n}_rep{r}.pt',map_location='cpu',weights_only=False);spec=next(x for x in context['release_specs'] if x['m']==20*n);release_seed,analysis_seed=spec['release_seed'],spec['analysis_seed'];target=[float(context['beta_hat_real'])]
        else:
            release_seed,analysis_seed=nc.seed(310,r,n,20*n,g-1),nc.seed(311,r,n,20*n);context=joblib.load(nc.RUN/f'cases/observed_{g-1}_n{n}_r{r}/context.joblib');target=context['beta_real'].tolist()
        qseed=diagnostic.seed(g,n,r,0)
        manifest[c.key(g,n,r)]=dict(g=g,n=n,replication=r,m=20*n,release_seed=release_seed,analysis_seed=analysis_seed,target_beta=target,
            release_z_seed=c.seed(21,int(release_seed)),release_xy_seed=c.seed(22,int(release_seed)),diagnostic_z_seed=c.seed(23,qseed),diagnostic_xy_seed=c.seed(24,qseed))
    c.atomic(c.RUN/'analysis_manifest.json',manifest)
    for n in [500,2000,8000]:
        for r in [0,1]:
            np.testing.assert_array_equal(c.data(1,n,r)[0][:,3:],c.data(2,n,r)[0][:,3:])
    groups=c.read(c.SIM/'nhanes_design/cohort_manifest.json')['categorical_z_groups']
    protocol=dict(scope='Observed Housing and NHANES HDL/SBP, n500/2000/8000, two reporting replications only, m20n, paired beta-real targets. No full-run or current-table update command.',
        variants=c.VARIANTS,construction='Separate DDPM marginal for Z; joint conditional DDPM for responses or their cross-fitted residuals. All three variants share the exact newly generated Z arrays. Z and response randomness use separate derived seed streams.',
        means='Per-response boosted means selected by three-development-partition validation MSE. Shared multioutput neural means compare plain two-hidden-layer SiLU MLPs and one Fourier-encoded MLP, selected by the same standardized validation mean loss. Residuals use five-fold out-of-fold predictions; generation adds full-training fitted means.',
        conditioning='The response model receives noisy X/Y (or residuals), clean Z, and time. Z is not noised in the conditional stage. The mean models use Z only.',
        schedule='200-step cosine beta schedule from Nichol and Dhariwal2021, fixed posterior reverse variance, epsilon prediction, ancestral sampling. A known standard-normal skip plus a learned correction predicts epsilon. Marginal Z clean estimates are clipped to known[0,1] support; categorical dummy groups use the existing experiment legal-vertex decoding.',
        schedule_reference='https://proceedings.mlr.press/v139/nichol21a.html',schedule_code_reference='https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py',
        Fourier_reference='https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html',
        nn_configs={str(g):c.nn_configs(g) for g in range(3)},diffusion_configs=c.diffusion_configs(),checkpoints=c.CHECKPOINTS,gb_choices=gb_choices,categorical_z_groups=groups,
        development='Reuse existing three10000-record-pool partitions for neural and boosted means; use partition0 for a brief conditional-DDPM development screen. Actual n fitting rows at all sizes. Reporting references exclude development and training by the saved split rules; previously inspected references are not called untouched.',
        selection='Freeze mean settings on three-partition validation prediction MSE; freeze Z models on development distribution energy; retain conditional models within5% of best conditional energy, preferring ones without excess copying relative to saved real controls, then minimum energy. These allowances are operational choices, not published privacy cutoffs. No pilot coefficient discrepancy enters tuning.',
        denoising_losses='Report actual OOF-residual training denoising loss and held-out loss, and separately deployed-training loss obtained using full-fitted means. Uniform all200 timesteps and two independent noise draws in reporting. Conditional denoising MSE is distinct from mean-regression prediction MSE.',
        diagnostics='Same500-per-side W1 repeated3times, pinned unmodified authors CT on ten2000-record blocks, whole-record recording-tolerance lookup with exact categorical coordinates. Also report shared Z-stage denoising losses and conditional response energy at held-out Z.',
        no_coefficient_selection=True,replications=2,training_sizes=[500,2000,8000],protected_sha256={str(p):c.sha(p) for p in protected},source_sha256={str(c.ROOT/name):c.sha(c.ROOT/name) for name in ['conditional_diffusion_models.py','conditional_diffusion_common.py','conditional_diffusion_gpu.py']},mean_source_sha256=sources)
    c.atomic(c.RUN/'protocol.json',protocol);return protocol


def mean_select():
    protocol=c.read(c.RUN/'protocol.json');choices={};rows=[]
    for g in range(3):
        for n in [500,2000,8000]:
            candidates=[]
            for candidate,config in enumerate(c.nn_configs(g)):
                for u in c.CHECKPOINTS:
                    rr=[c.read(c.RUN/'nn_development'/f'g{g}_n{n}_s{s}_c{candidate}/u{u}.json') for s in range(3)]
                    candidates.append(dict(candidate=candidate,updates=u,config=config,validation_mse=float(np.mean([x['validation_mse'] for x in rr])),train_mse=float(np.mean([x['train_mse'] for x in rr])),validation_by_factor=np.mean([x['validation_by_factor'] for x in rr],0).tolist(),train_by_factor=np.mean([x['train_by_factor'] for x in rr],0).tolist(),validation_se=float(np.std([x['validation_mse'] for x in rr],ddof=1)/np.sqrt(3))))
            chosen=min(candidates,key=lambda x:x['validation_mse']);choices[f'g{g}_n{n}']=dict(nn=chosen,boosted=protocol['gb_choices'][f'g{g}_n{n}']);rows.extend([dict(g=g,n=n,selected=x['candidate']==chosen['candidate'] and x['updates']==chosen['updates'],**x) for x in candidates])
    c.atomic(c.RUN/'mean_choices_frozen.json',dict(choices=choices,protocol_sha256=c.sha(c.RUN/'protocol.json'),no_pilot_coefficients=True,frozen_unix=time.time()));c.atomic(c.RUN/'nn_mean_development_summary.json',rows)


def gb_final_task(task):
    g,n,r=task;folder=c.mean_folder(g,n,r,'boosted');folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return c.read(folder/'complete.json')
    start=time.time();assert r<2;train,test,other=c.data(g,n,r);held=np.concatenate((test,other));k=c.k(g);config=c.read(c.RUN/'mean_choices_frozen.json')['choices'][f'g{g}_n{n}']['boosted']['configs'];parameters=[dict(family='legacy',**x) for x in config]
    means,residual=fit_means(train,parameters,c.seed(25,g,n,r));ptr=np.column_stack([m.predict(train[:,k:]) for m in means]);pte=np.column_stack([m.predict(held[:,k:]) for m in means]);joblib.dump(means,folder/'means.joblib')
    np.savez_compressed(folder/'residuals.npz',train_residual=residual,train_deployed_residual=train[:,:k]-ptr,mean_train=ptr,mean_test=pte,oof_prediction=train[:,:k]-residual)
    value=dict(g=g,n=n,replication=r,configs=config,models_sha256=c.sha(folder/'means.joblib'),residuals_sha256=c.sha(folder/'residuals.npz'),seconds=time.time()-start);c.atomic(folder/'complete.json',value);return value


def gb_final(workers):
    start=time.time()
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for done,value in enumerate(pool.map(gb_final_task,c.cases()),1):c.progress('gb_contexts',done,len(c.cases()),start);print('Boosted means',done,len(c.cases()),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','mean_select','gb_final']);parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();initialize()
    if args.phase=='prepare':prepare()
    elif args.phase=='mean_select':mean_select()
    else:gb_final(args.workers)


if __name__=='__main__':
    from Simulations.current_results.conditional_diffusion_pilot import main as canonical_main
    canonical_main()
