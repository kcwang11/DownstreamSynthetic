"""Replay conditional-DDPM development on the original training and validation rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "code"))
import argparse
import os
from pathlib import Path
import subprocess
import sys
from real_data import BUILD, RECORDS, DESIGN, VERIFY, ROOT, read, seed, write

import numpy as np

WORK = BUILD.parent / "tuning/conditional"


def sample(group,n,split):
    with np.load(BUILD / f"dev_g{group}_n{n}_s{split}.npz") as a:
        return a["train"],a["valid"],a["reference"]


def size_grid(group,n,stage):
    configs = [(.1,.001),(.3,.01)]
    checkpoints = [500,1500,4000]
    if group and n==500 and stage=="response":
        configs.append((.5,.1))
        checkpoints = [0,50,100,250,500,1500,4000]
    return configs,checkpoints


def gpu_fit(stage,g,n,s,i):
    import torch
    from Simulations.current_results.conditional_diffusion_models import fit_diffusion
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    zg = int(bool(g))
    k = 3 if g else 2
    configs, checkpoints = size_grid(g,n,stage)
    dropout,wd = configs[i]
    marginal = stage=="Z"
    config = dict(width=64,dropout=dropout,weight_decay=wd,lr=.001,horizon=4000,steps=200,marginal=marginal)
    tag = zg if marginal else g
    folder = WORK / stage / f"g{tag}_n{n}_s{s}_c{i}"
    folder.mkdir(parents=True,exist_ok=True)
    if marginal:
        train,valid,_ = sample(zg,n,s)
        values,condition = train[:,k:],None
        groups = read(BUILD / "cohort_manifest.json")["categorical_z_groups"] if g else []
    else:
        a = np.load(WORK / "inputs" / f"g{g}_n{n}_s{s}.npz")
        values,condition = a["target"],a["train_z"]
        groups = None
    suffix = [s] if s else []
    def measure(u,model):
        if marginal:
            q = model.generate(None,seed(5,zg,n,*suffix),size=4000)
            rng = np.random.default_rng(seed(7,zg,n,*suffix))
            first=q[rng.integers(len(q),size=2048)]
            second=q[rng.integers(len(q),size=2048)]
            truth=valid[rng.integers(len(valid),size=2048),k:]
            energy=float((np.linalg.norm(first-truth,axis=1)-.5*np.linalg.norm(first-second,axis=1)).mean())
        else:
            q=np.column_stack((model.generate(a["fresh_z"],seed(10,g,n,*suffix))+a["fresh_mean"],a["fresh_z"]))
            draws=model.generate(a["energy_z"],seed(11,g,n,*suffix))+a["energy_mean"]
            blocks=draws.reshape(4,len(a["truth"]),-1)
            scale=a["scale"]
            distance=np.linalg.norm((blocks-a["truth"][None,:,:])/scale,axis=2).mean(0)
            distance-=.25*(np.linalg.norm((blocks[0]-blocks[1])/scale,axis=1)+np.linalg.norm((blocks[2]-blocks[3])/scale,axis=1))
            energy=float(distance.mean())
        np.save(folder / f"u{u}.npy",q)
        write(folder / f"u{u}.json",dict(updates=u,candidate=i,validation_energy=energy,config=config))
    fit_seed=seed(4 if marginal else 8,tag,n,i,*suffix)
    if 0 in checkpoints:
        measure(0,fit_diffusion(values,condition,config,fit_seed,[0],lambda u,m:None,groups))
    fit_diffusion(values,condition,config,fit_seed,[u for u in checkpoints if u],measure,groups)


def prepare_responses(g,n,s,zc):
    from Simulations.current_results.conditional_mean_models import fit_means
    train,valid,_=sample(g,n,s)
    k=3 if g else 2
    key=f"g{g}_n{n}"
    winner=read(WORK.parent/"boosting"/(key+".json"))["selected"]
    grid=read(DESIGN/"boosting_grid.json")[key]
    random_seed=int(np.random.SeedSequence([2026112247,2026112249,5,g,n,s]).generate_state(1)[0]%(2**31-1))
    models,target=fit_means(train,[dict(family="legacy",**grid[i]) for i in winner],random_seed)
    fresh=np.load(WORK/"Z"/f"g{int(bool(g))}_n{n}_s{s}_c{zc['candidate']}"/f"u{zc['updates']}.npy")
    ids=np.random.default_rng(seed(30,g,n,*([s] if s else []))).choice(len(valid),512,replace=False)
    ez=np.tile(valid[ids,k:],(4,1))
    predict=lambda z:np.column_stack([m.predict(z) for m in models])
    (WORK/"inputs").mkdir(parents=True,exist_ok=True)
    np.savez(WORK/"inputs"/f"{key}_s{s}.npz",target=target,train_z=train[:,k:],fresh_z=fresh,
             fresh_mean=predict(fresh),energy_z=ez,energy_mean=predict(ez),truth=valid[ids,:k],scale=train[:,:k].std(0))


def controls(g,n,s):
    from Simulations.real_data import copying
    copying.ROOT=DESIGN
    copying.NHANES=BUILD
    dataset,outcome=(("housing","medhouseval"),("nhanes","hdl"),("nhanes","sbp"))[g]
    train,valid,ref=sample(g,n,s)
    loc,sd=train.mean(0),train.std(0)
    sd=np.where(sd>1e-8,sd,1.)
    t,p=(train-loc)/sd,(ref-loc)/sd
    def part_seed(*parts):
        return int(np.random.SeedSequence([2026112247,2026112249,*parts]).generate_state(1)[0]%(2**31-1))
    km,tl,pl,_=copying.partition(t,p,part_seed(8,g,n,s))
    def ct(q):
        v=(q-loc)/sd
        return copying.reference_score(t,p,v,tl,pl,km.predict(v))["ct"]
    null=[ct(valid[np.random.default_rng(part_seed(9,g,n,s,j)).choice(len(valid),500,replace=False)]) for j in range(16)]
    train_physical=copying.physical(train,dataset,outcome)
    def matches(q):
        return int(copying.interval_mask(train_physical,copying.physical(q,dataset,outcome),dataset,outcome).sum())
    valid_rate=matches(valid)/len(valid)
    def comparable(q):
        return bool(np.mean([ct(block) for block in np.split(q,8)])>=np.quantile(null,.05) and matches(q)/len(q)<=valid_rate)
    return comparable


def search(g,n,gpu_python):
    if not (WORK.parent/"boosting"/f"g{g}_n{n}.json").is_file():
        subprocess.run([sys.executable,str(ROOT/"code/tuning_support.py"),"boosting","--group",str(g),"--n",str(n)],check=True)
    splits=range(2 if g else 1)
    tag=int(bool(g))
    rows=[]
    for stage in ("Z","response"):
        configs,checkpoints=size_grid(g,n,stage)
        for s in splits:
            if stage=="response":
                prepare_responses(g,n,s,selected)
            for i in range(len(configs)):
                subprocess.run([gpu_python,str(Path(__file__).resolve()),stage,str(g),str(n),str(s),str(i)],check=True)
        rows=[]
        compare={s:controls(g,n,s) for s in splits} if stage=="response" else {}
        for i in range(len(configs)):
            for u in checkpoints:
                locations=[WORK/stage/f"g{tag if stage=='Z' else g}_n{n}_s{s}_c{i}" for s in splits]
                es=np.mean([read(p/f"u{u}.json")["validation_energy"] for p in locations])
                ok=stage=="Z" or all(compare[s](np.load(p/f"u{u}.npy")) for s,p in enumerate(locations))
                rows.append(dict(candidate=i,updates=u,validation_energy=float(es),comparable=ok))
        best=min(r["validation_energy"] for r in rows)
        eligible=rows if stage=="Z" else [r for r in rows if r["validation_energy"]<=best+.05*abs(best)]
        selected=min([r for r in eligible if r["comparable"]] or eligible,key=lambda r:r["validation_energy"])
        write(WORK/f"{stage}_g{g}_n{n}.json",dict(selected=selected,candidates=rows))
        if VERIFY:
            if g:
                from zipfile import ZipFile
                with ZipFile(ROOT/"Remedy 1/Logs/tuning/nhanes_conditional_development.zip") as z:
                    import json
                    file="Z_choices.json" if stage=="Z" else "conditional_candidates.json"
                    table=json.loads(z.read(next(p for p in z.namelist() if p.endswith("/"+file))))
                ref=table["choices"][f"d1_n{n}"] if stage=="Z" else next(r["choice"] for r in table if r["g"]==g and r["n"]==n)
            else:
                table=read(ROOT/"Remedy 1/Logs/conditional/housing/selections_frozen.json")
                ref=table["z"]["choices"][f"d0_n{n}"] if stage=="Z" else table["conditional"][f"g0_n{n}_boosted_residual"]
            assert (selected["candidate"],selected["updates"])==(ref["candidate"],ref["updates"])
        print(stage,g,n,selected,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["search","Z","response"])
    parser.add_argument("group",type=int,choices=range(3))
    parser.add_argument("n",type=int,choices=[500,2000,8000])
    parser.add_argument("details",nargs="*",type=int)
    args=parser.parse_args()
    if args.stage=="search":
        search(args.group,args.n,os.environ.get("DOWNSTREAM_GPU_PYTHON",sys.executable))
    else:
        gpu_fit(args.stage,args.group,args.n,*args.details)

