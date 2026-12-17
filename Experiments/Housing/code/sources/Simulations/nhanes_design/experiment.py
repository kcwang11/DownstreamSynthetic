"""Resumable experimental cells; component selections must already be frozen."""
import json
import time
import joblib
import numpy as np
from .context import RUN, seed, atomic_json, save, training, load_data, values, population_draw, fingerprint
from .models import (fit_ddpm, fit_conditional, oof_means, coefficient, smoothness_bounds,
                     constrained_coefficient, w1, outcome_oof)


def case_key(exp,outcome,n,rep):return f"{exp}_{outcome}_n{n}_r{rep}"


def weighted_training(outcome,n,rep):
    data=load_data();pool=data["pool"];weights=data["weight"][pool];weights=weights/weights.sum()
    indices=np.random.default_rng(seed(72,rep)).choice(pool,size=8000,replace=True,p=weights)
    return values(data,indices[:n],outcome)


def case_task(exp,outcome,n,rep,threads):
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        return _case(exp,outcome,n,rep)


def _case(exp,outcome,n,rep):
    started=time.time();key=case_key(exp,outcome,n,rep);folder=RUN/"cases"/key;folder.mkdir(parents=True,exist_ok=True)
    complete=folder/"complete.json"
    if complete.exists():return json.loads(complete.read_text())
    selection_exp="observed" if exp=="weighted" else exp
    selection_path=RUN/"selection"/f"{selection_exp}_{outcome}.json"
    selection=json.loads(selection_path.read_text())
    all_selections=RUN/"selections_frozen.json"
    assert all_selections.exists(),"No coefficient evaluation before all selections frozen"
    selection_fingerprint=fingerprint(np.frombuffer(selection_path.read_bytes(),dtype=np.uint8))
    real=weighted_training(outcome,n,rep) if exp=="weighted" else training(exp,outcome,n,rep)
    meta=folder/"context.joblib"
    analysis_seed=seed(300,rep,n)
    if meta.exists():context=joblib.load(meta);assert context["training_sha256"]==fingerprint(real)
    else:
        predictions,_=oof_means(real,selection["means"],analysis_seed)
        beta,diagnostics=coefficient(real,None,analysis_seed,prediction=predictions)
        bounds,ranges=smoothness_bounds(real,selection["means"],seed(301,rep,n))
        context=dict(beta_real=beta,bounds=bounds,ranges=ranges,diagnostics=diagnostics,
                     training_sha256=fingerprint(real),selection_sha256=selection_fingerprint)
        save(meta,context)
    assert context["selection_sha256"]==selection_fingerprint
    groups=json.loads((RUN.parent/"cohort_manifest.json").read_text())["categorical_z_groups"]
    joint_path=folder/"joint.joblib"
    if joint_path.exists():joint=joblib.load(joint_path)
    else:
        joint=fit_ddpm(real,selection["ddpm"],seed(302,rep,n,outcome,0 if exp=="observed" else (1 if exp=="semisynthetic" else 2)),groups)
        save(joint_path,joint)
    conditional_path=folder/"conditional.joblib"
    if conditional_path.exists():conditional=joblib.load(conditional_path)
    else:
        conditional=fit_conditional(real,selection["means"],selection["factors"],seed(303,rep,n,outcome))
        save(conditional_path,conditional)
    ms=([n,5*n,20*n] if exp=="observed" else ([160000] if exp=="weighted" else [2000,10000,20000,40000,80000]))
    for m in ms:
        cell=folder/f"m{m}.json"
        if cell.exists():continue
        start=time.time();release_seed=seed(310,rep,n,m,outcome)
        release=joint.generate(m,release_seed)
        estimate_seed=seed(311,rep,n,m)
        pred,_=oof_means(release,selection["means"],estimate_seed)
        ordinary,diag=coefficient(release,None,estimate_seed,prediction=pred)
        pilot=joint.generate(m,seed(312,rep,n,m,outcome))
        pilot_beta,_=coefficient(pilot,selection["means"],seed(313,rep,n,m))
        shift=context["beta_real"]-pilot_beta
        calibrated_release=release.copy();calibrated_release[:,2]+=release[:,:2]@shift
        calibrated_pred=pred.copy()
        calibrated_pred[:,2]=outcome_oof(calibrated_release,selection["means"][2],estimate_seed)
        calibrated,cal_diag=coefficient(calibrated_release,None,estimate_seed,prediction=calibrated_pred)
        del pilot,calibrated_release,calibrated_pred
        constrained,con_diag=constrained_coefficient(release,selection["splines"],context["bounds"],context["ranges"],estimate_seed)
        del release,pred
        conditional_release=conditional.generate(m,release_seed)
        conditional_beta,conditional_diag=coefficient(conditional_release,selection["means"],estimate_seed)
        row=dict(experiment=exp,outcome=outcome,n=n,replication=rep,m=m,beta_real=context["beta_real"].tolist(),
                 estimates={"ordinary":ordinary.tolist(),"conditional":conditional_beta.tolist(),"calibrated":calibrated.tolist(),"constrained":constrained.tolist()},
                 pilot_beta=pilot_beta.tolist(),diagnostics={"ordinary":diag,"calibrated":cal_diag,"conditional":conditional_diag,"constrained":con_diag},
                 calibration_outcome_nuisance_refit=True,seconds=time.time()-start,training_sha256=context["training_sha256"],selection_sha256=selection_fingerprint,
                 target_beta=[.25,-.25] if exp=="semisynthetic" else context["beta_real"].tolist())
        if exp=="semisynthetic":
            # Same downstream estimator on an independent exact-population sample.
            direct_file=RUN/"direct_population"/f"o{outcome}_r{rep}_m{m}.json"
            if direct_file.exists():
                direct_result=json.loads(direct_file.read_text());direct_beta=np.array(direct_result["beta"]);direct_diag=direct_result["diagnostics"]
            else:
                direct=population_draw(m,seed(314,rep,m,outcome),outcome)
                direct_beta,direct_diag=coefficient(direct,selection["means"],seed(315,rep,m,outcome))
                atomic_json(direct_file,dict(beta=direct_beta.tolist(),diagnostics=direct_diag))
            row["direct_population_beta"]=direct_beta.tolist();row["direct_population_diagnostics"]=direct_diag
        assert all(np.isfinite(v).all() for v in [ordinary,constrained,conditional_beta,calibrated])
        atomic_json(cell,row)
    fidelity=folder/"fidelity.json"
    if not fidelity.exists():
        start=time.time();scores=[];baselines=[]
        data=load_data()
        for draw in range(3):
            if exp=="semisynthetic":
                count=8000;reference=population_draw(count,seed(320,rep,draw,outcome),outcome)
                other=population_draw(count,seed(321,rep,draw,outcome),outcome)
            else:
                hold=data["holdout"];count=len(hold)
                if exp=="weighted":
                    weights=data["weight"][hold];weights/=weights.sum()
                    hold=np.random.default_rng(seed(322,rep,draw)).choice(hold,size=count,p=weights,replace=True)
                reference=values(data,hold,outcome)
                construction=data["construction"]
                if exp=="weighted":
                    weights=data["weight"][construction];weights/=weights.sum()
                    construction=np.random.default_rng(seed(323,rep,draw)).choice(construction,size=count,p=weights,replace=True)
                other=values(data,construction[:count],outcome)
            synthetic=joint.generate(count,seed(324,rep,n,draw,outcome))
            scores.append(w1(reference,synthetic))
            baseline_path=RUN/"reference_fidelity"/f"{exp}_{outcome}_r{rep if exp!='observed' else 0}_d{draw if exp!='observed' else 0}.json"
            # Multiple workers may compute the same deterministic baseline; atomic same-content write is safe.
            if baseline_path.exists():baseline=json.loads(baseline_path.read_text())["w1"]
            else:baseline=w1(reference,other);atomic_json(baseline_path,dict(w1=baseline))
            baselines.append(baseline)
        atomic_json(fidelity,dict(w1=float(np.mean(scores)),draws=scores,real_real_w1=float(np.mean(baselines)),
                                 real_real_draws=baselines,n=count,seconds=time.time()-start,
                                 baseline_note="Observed: independent construction and holdout empirical measures; fixed reference reused across repetitions. Not a mathematical lower bound."))
    result=dict(key=key,experiment=exp,outcome=outcome,n=n,replication=rep,releases=len(ms),seconds=time.time()-started,
                fidelity=json.loads(fidelity.read_text()),selection_sha256=selection_fingerprint)
    atomic_json(complete,result);return result
