"""Numerical searches used by the tuning entry point in this folder."""
from itertools import product
import numpy as np
from tuning_support import DATA, RESULTS, ROOT, VERIFY, read, write


def joint_nhanes(g,n):
    if not g:
        raise ValueError("Use --group 1 or 2 for the NHANES joint search.")
    from Simulations.nhanes_design import context, tuning
    from Simulations.observed_revision import tune
    from Simulations.observed_revision.select import POLICY
    import torch
    torch.set_num_threads(1)
    context.ROOT=DATA
    o=g-1
    if n==8000:
        tuning.RUN=RESULTS/"nhanes_original"
        p=tuning.mean_task("observed",o)
        groups=read(DATA/"cohort_manifest.json")["categorical_z_groups"]
        candidates=[]
        for c in range(len(tuning.DDPMS)):
            rows=[tuning.ddpm_task("observed",o,c,s,groups) for s in (0,1)]
            candidates.append(float(np.mean([r["energy_score"] for r in rows])))
        choice=tuning.DDPMS[int(np.argmin(candidates))]
        if VERIFY:
            ref=read(ROOT/"No remedy/Logs"/f"nhanes_original_{o}.json")
            assert p["selected"]==ref["means"] and choice==ref["ddpm"]
        write(tuning.RUN/f"selected_o{o}.json",dict(means=p["selected"],ddpm=choice,scores=candidates))
        return
    tune.RUN=RESULTS/"nhanes_joint"
    tune.initialize()
    for c,s in product(range(len(tune.CONFIGS)),range(3)):
        tune.task((o,n,s,c))
    rows=[r for r in tune.summarize() if (r["outcome"], r["n"])==(o,n)]
    best=min(r["validation_mse"] for r in rows)
    eligible=[r for r in rows if r["validation_mse"]<=best*(1+POLICY["maximum_relative_validation_mse_increase"])]
    preferred=[r for r in eligible if r["ct_mean"]>=0] or eligible
    anchor=min(preferred,key=lambda r:abs(r["ct_mean"]))
    comp=[r for r in preferred if abs(r["ct_mean"])<=abs(anchor["ct_mean"])+anchor["ct_mean_split_se"]]
    fit=min(comp,key=lambda r:r["validation_mse"])
    close=[r for r in comp if r["validation_mse"]<=fit["validation_mse"]+fit["validation_mse_split_se"]]
    winner=min(close,key=lambda r:(r["validation_w1"],r["validation_mse"],r["updates"],r["candidate"]))
    if VERIFY:
        ref=read(ROOT/"No remedy/Logs/nhanes_joint.json")["groups"][f"o{o}_n{n}"]
        assert (winner["candidate"],winner["updates"])==(ref["candidate"],ref["updates"])
    write(tune.RUN/f"selected_o{o}_n{n}.json",winner)
