"""Numerical searches used by the tuning entry point in this folder."""
from itertools import product
import numpy as np
from tuning_support import DESIGN, RESULTS, ROOT, VERIFY, archived, development, read, write


def splines(g):
    from Simulations.spline_frozen_extension.model import fit
    from Simulations.nhanes_design.context import seed
    from Simulations.real_data.constrained import estimate_owner_smoothness_bounds
    from Simulations.real_data.data import TabularSample
    from Simulations.real_data.nuisance import PRIMARY_NUISANCE_SETTINGS
    from Simulations.nhanes_design.models import smoothness_bounds
    k, dataset = (3,"nhanes") if g else (2,"housing")
    scores = {}
    for reserve, split in product(range(1 if g else 3),range(2)):
        outer, valid = development(g,reserve,split)
        if g:
            params = read(DESIGN / "fit_settings.json")["groups"][f"g{g}_n8000"]["nuisance"]
            bounds,_ = smoothness_bounds(outer,params,seed(1801,split))
        else:
            b = estimate_owner_smoothness_bounds(TabularSample.from_matrix_xy_z(outer),PRIMARY_NUISANCE_SETTINGS,seed(1800,split))
            bounds = [b.x,b.y]
        for j in range(k):
            for candidate,(K,multiplier) in enumerate(product([2,4,8],[.5,1.,2.,4.])):
                vector = np.asarray(bounds[j])*multiplier
                config = dict(dataset=dataset,intervals=K,bounds=vector.tolist())
                try:
                    model = fit(outer[:,k:],outer[:,j],config)
                    mse = float(np.mean((model.predict(valid[:,k:])-valid[:,j])**2))
                except ValueError:
                    mse = None
                scores.setdefault((j,candidate),[]).append(dict(reserve=reserve,split=split,vector=vector.tolist(),mse=mse))
    refs = read(ROOT / "Remedy 3/Logs/spline.json")["global_choices"] if VERIFY else {}
    choices = []
    for j in range(k):
        eligible = [(float(np.mean([row["mse"] for row in rows])),c) for (col,c),rows in scores.items()
                    if col==j and all(row["mse"] is not None for row in rows)]
        score, c = min(eligible)
        vec = np.median([row["vector"] for row in scores[j,c]],axis=0)
        if VERIFY:
            ref = refs[f"{dataset}_o{max(0,g-1)}_t{j}"]
            assert c == ref["candidate"]
            np.testing.assert_allclose(vec,ref["config"]["bounds"],rtol=1e-10)
        choices.append(dict(candidate=c,bounds=vec.tolist(),validation_mse=score))
    write(RESULTS / f"spline_g{g}.json",dict(choices=choices,candidates={f"{j}/{c}":rows for (j,c),rows in scores.items()}))


def groupsort(g):
    import torch
    from Simulations.groupsort_pilot import model as first
    from Simulations.groupsort_pilot.run_v2 import model as second
    from Simulations.nhanes_design.context import seed
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    targets = (["income","house_value"] if not g else (["bmi","waist","hdl"] if g==1 else ["sbp"]))
    k = 3 if g else 2
    outer, valid = development(g,0,0)
    for name in targets:
        j = 2 if name=="sbp" else targets.index(name)
        width_depth = None
        for phase, training, archive in [(1,first,"groupsort_architecture"),(2,second,"groupsort_candidates")]:
            protocol = read(DESIGN / (archive+"_grid.json"))
            grid = protocol["candidate_grid"]
            options = list(range(len(grid))) if phase==1 else protocol["candidates_by_target"][name]
            if phase==2:
                assert all((grid[c]["width"],grid[c]["depth"])==width_depth for c in options)
            def fit(c,start,updates):
                net,log=training.fit(outer[:2400,k:],outer[:2400,j],grid[c],seed(2810,start),updates,
                                     device="cpu",stop=(outer[2400:,k:],outer[2400:,j]))
                loss=float(np.mean((first.predict(net,valid[:,k:])-valid[:,j])**2))
                return dict(candidate=c,start=start,mse=loss,update=log["selected_update"])
            screen = sorted([fit(c,0,1000) for c in options],key=lambda row:(row["mse"],row["candidate"]))
            finalists = [row["candidate"] for row in screen[:3]]
            if phase==2:
                for positive in (False,True):
                    finalists.append(next(row["candidate"] for row in screen if (grid[row["candidate"]]["weight_decay"]>0)==positive))
            final = [fit(c,s,6000 if phase==1 else 12000) for c in dict.fromkeys(finalists) for s in (0,1)]
            score,c = min((np.mean([x["mse"] for x in final if x["candidate"]==c]),c) for c in set(finalists))
            width_depth = (grid[c]["width"],grid[c]["depth"])
            updates=max(1000,int(np.median([x["update"] for x in final if x["candidate"]==c])))
            if VERIFY:
                ref=archived(archive,"selections_frozen.json")["choices"][name]
                assert c==ref["candidate"] and updates==ref["frozen_updates"]
            write(RESULTS / f"groupsort_{name}_stage{phase}.json",dict(candidate=c,updates=updates,screen=screen,final=final))


def stopping(g):
    from Simulations.groupsort_full.model import fit, predict
    from Simulations.nhanes_design.context import seed
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    outer, valid = development(g,0,0)
    cols = [("income",0),("house_value",1)] if not g else (
        [("bmi",0),("waist",1),("hdl",2)] if g==1 else [("sbp",2)])
    k = 3 if g else 2
    for target, j in cols:
        choice = read(RESULTS / f"groupsort_{target}_stage2.json")
        grid = read(DESIGN / "groupsort_candidates_grid.json")["candidate_grid"]
        config = dict(grid[choice["candidate"]],batch_size=1024)
        fixed, auto = [], []
        for start in range(2):
            net, diagnostics = fit(outer[:2400,k:],outer[:2400,j],config,seed(2810,start),choice["updates"],validate=True)
            fixed.append(float(np.mean((predict(net,valid[:,k:])-valid[:,j])**2)))
            net.load_state_dict(diagnostics["_auto_state"])
            auto.append(float(np.mean((predict(net,valid[:,k:])-valid[:,j])**2)))
        enabled = bool(np.mean(auto) <= 1.01*np.mean(fixed) and all(a <= 1.03*f for a,f in zip(auto,fixed)))
        write(RESULTS / f"groupsort_{target}_stopping.json", dict(enabled=enabled,fixed=fixed,automatic=auto))
        if VERIFY:
            ref=read(ROOT / "Remedy 3/Logs/groupsort_stopping.json")["decisions"][target]
            assert ref["enabled"] == enabled
            np.testing.assert_allclose([np.mean(fixed),np.mean(auto)], [ref["fixed_budget_mse"],ref["automatic_mse"]],rtol=1e-9)
