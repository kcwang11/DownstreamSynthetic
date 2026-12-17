"""Rebuild the response-checkpoint, variance, and marginal-Z comparisons for the NHANES pilot."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "code"))
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from tuning_support import BUILD, DATA, DESIGN, ROOT, VERIFY, archived, read, write
from Simulations.current_results import nhanes_ddpm_balance as balance
from Simulations.current_results import nhanes_ddpm_balance_z as marginal
from Simulations.current_results import conditional_diffusion_common as common
import numpy as np


WORK = BUILD / "tuning/nhanes_pilot"
prior = balance.a.p


def arrays(g,n,r):
    with np.load(DATA / f"final_g{g}_n{n}_r{r}.npz") as sample:
        return sample["train"],sample["test"],sample["other"]


def paths():
    common.data=arrays
    common.SIM=WORK/"upstream"
    prior.RUN=WORK/"development_choices"
    prior.REFERENCE=WORK/"diagnostic_design"
    balance.a.RUN=WORK/"residuals"
    balance.ROOT=WORK/"balance"
    marginal.ROOT=balance.ROOT/"Z500"


def prepare():
    from Simulations.nhanes_design.context import seed
    from Simulations.nhanes_design.models import coefficient
    choices=read(DESIGN/"fit_settings.json")["groups"]
    seeds=read(DESIGN/"fit_seeds.json")
    manifest={}
    selections=read(DESIGN/"nhanes_pilot_settings.json")
    write(prior.RUN/"selections_frozen.json",selections)
    groups=read(DATA/"cohort_manifest.json")["categorical_z_groups"]
    write(prior.RUN/"protocol.json",dict(categorical_z_groups=groups))
    with zipfile.ZipFile(DESIGN/"nhanes_pilot_indices.zip") as z:
        for g,n,r in balance.a.PILOT:
            key=prior.key(g,n,r)
            train,_,_=arrays(g,n,r)
            params=choices[f"g{g}_n{n}"]["nuisance"]
            target=coefficient(train,params,seed(300,r,n))[0]
            spec=seeds[key]
            diagnostic_seed=prior.diagnostic_seed(g,n,r,0)
            manifest[key]=dict(target_beta=target.tolist(),analysis_seed=spec["analysis_seed"],
                               release_z_seed=spec["release_z_seed"],release_xy_seed=spec["release_xy_seed"],
                               diagnostic_z_seed=common.seed(23,diagnostic_seed),diagnostic_xy_seed=common.seed(24,diagnostic_seed))
            write(prior.REFERENCE/"diagnostics/joint_ddpm"/(key+".json"),json.loads(z.read(key+".json")))
            write(common.SIM/f"nhanes_design/run_v1/selection/observed_{g-1}.json",dict(means=params))
    write(prior.RUN/"analysis_manifest.json",manifest)


def marginal_fit(n,r):
    from Simulations.current_results.conditional_diffusion_gpu import initialize
    from Simulations.current_results.conditional_diffusion_models import fit_diffusion,Diffusion
    initialize()
    train,_,_=arrays(1,n,r)
    folder=prior.RUN/"Z"/prior.zkey(n,r)
    folder.mkdir(exist_ok=True,parents=True)
    cfg=read(prior.RUN/"selections_frozen.json")["z"]["choices"][f"d1_n{n}"]
    groups=read(prior.RUN/"protocol.json")["categorical_z_groups"]
    fit_diffusion(train[:,3:],None,cfg["config"],common.seed(12,1,n,r),[cfg["updates"]],
                  lambda u,model:model.save(folder/"model.npz"),groups)
    model=Diffusion.load(folder/"model.npz","cuda")
    for g in (1,2):
        spec=read(prior.RUN/"analysis_manifest.json")[prior.key(g,n,r)]
        np.save(folder/f"g{g}_diagnostic.npy",model.generate(None,spec["diagnostic_z_seed"],size=20000))


def response_inputs(g,n,r):
    import joblib
    from Simulations.current_results.conditional_mean_models import fit_means
    train,test,other=arrays(g,n,r)
    held=np.vstack((test,other))
    cfg=read(DESIGN/"fit_settings.json")["groups"][f"g{g}_n{n}"]
    models,residual=fit_means(train,[dict(family="legacy",**p) for p in cfg["means"]],common.seed(25,g,n,r))
    key=prior.key(g,n,r)
    folder=prior.RUN/"means"/key
    folder.mkdir(exist_ok=True,parents=True)
    joblib.dump(models,folder/"means.joblib")
    loc=residual.mean(0)
    center=residual-loc
    factor=np.linalg.cholesky(center.T@center/n)
    z=np.load(prior.RUN/"Z"/prior.zkey(n,r)/f"g{g}_diagnostic.npy")
    predict=lambda x:np.column_stack([model.predict(x) for model in models])
    held_means=predict(held[:,3:])
    inputs=balance.a.RUN/"inputs"
    inputs.mkdir(exist_ok=True,parents=True)
    np.savez(inputs/(key+".npz"),train=train,held=held,train_target=residual,mean_held=held_means,
             held_target=held[:,:3]-held_means,residual_location=loc,residual_factor=factor,
             whitened_target=np.linalg.solve(factor,center.T).T,diagnostic_z=z,diagnostic_mean=predict(z),
             response_scale=train[:,:3].std(0))


def fit_candidates(case):
    from Simulations.current_results.conditional_diffusion_gpu import initialize
    from Simulations.current_results.nhanes_ddpm_balance_gpu import run
    initialize()
    run(case)


def check_candidates(case):
    from Simulations.real_data import recording_precision_lookup as precision
    precision.NHANES=DATA
    precision.ROOT=DESIGN
    g,n,r=case
    settings=read(prior.RUN/"selections_frozen.json")["conditional"][f"g{g}_n{n}_boosted_residual"]
    for family in balance.families(n):
        for u in balance.checkpoints(n):
            for variance in balance.modes(n):
                balance.cpu(case,family,u,variance)
                if VERIFY:
                    folder=balance.folder(case,family,u,variance)
                    suffix=f"candidates/{prior.key(*case)}/{folder.name}/fit.json"
                    ref=archived("conditional_nhanes_balance",suffix)
                    fit=read(folder/"fit.json")
                    for field in ("energy","covariance_error","raw_coefficient_MSE"):
                        np.testing.assert_allclose(fit[field],ref[field],rtol=1e-8,atol=1e-10)
                    ref=archived("conditional_nhanes_balance",suffix.replace("fit.json","diagnostics.json"))
                    assert read(folder/"diagnostics.json")["passes"]==ref["passes"]
    if n==500:
        u=settings["updates"]
        source=balance.folder(case,"white",u,"small")
        variant=balance.a.RUN/"variants/whitened_selected"/prior.key(*case)
        variant.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source/"model.npz",variant/"model.npz")
        write(variant/"native.json",read(source/"fit.json")["native"])
        write(variant/"generated.json",dict(updates=u))


def gpu(stage,*args):
    subprocess.run([os.environ["DOWNSTREAM_GPU_PYTHON"],str(Path(__file__).resolve()),stage,*map(str,args)],check=True)


def run_all():
    from Simulations.real_data import recording_precision_lookup as precision
    precision.NHANES=DATA
    precision.ROOT=DESIGN
    prepare()
    for n in (500,2000,8000):
        for r in (0,1):
            gpu("marginal",n,r)
            for g in (1,2):
                case=(g,n,r)
                response_inputs(*case)
                gpu("responses",*case)
                check_candidates(case)
    balance.summarize()
    for r in (0,1):
        gpu("compare-z",r)
        for g in (1,2):
            case=(g,500,r)
            marginal.means(case)
            gpu("compare-responses",*case)
            for u in marginal.UPDATES:
                for mode in ("small","large"):
                    marginal.evaluate(case,u,mode)
    marginal.summarize()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["all","prepare","marginal","inputs","responses","check","compare-z","compare-responses"])
    parser.add_argument("indices",type=int,nargs="*")
    args=parser.parse_args()
    paths()
    if args.stage=="all": run_all()
    elif args.stage=="prepare": prepare()
    elif args.stage=="marginal": marginal_fit(*args.indices)
    elif args.stage=="inputs": response_inputs(*args.indices)
    elif args.stage=="responses": fit_candidates(tuple(args.indices))
    elif args.stage=="check": check_candidates(tuple(args.indices))
    elif args.stage=="compare-z": marginal.zfit(*args.indices)
    else: marginal.responses(tuple(args.indices))

