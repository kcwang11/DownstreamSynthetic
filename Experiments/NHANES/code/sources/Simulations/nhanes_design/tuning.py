"""Component-only tuning, with no coefficient calculation or evaluation target."""
import json
import time
import joblib
import numpy as np
from .context import RUN, MEANS, DDPMS, FACTORS, SPLINES, seed, atomic_json, save, development
from .models import (mean_fit, oof_means, fit_ddpm, energy_score, fit_factor,
                     smoothness_bounds, fit_spline)


def split_mean_parameters(selection,split_seed):
    """Upstream means use only this split's inner validation labels."""
    result=[]
    for target in range(3):
        rows=[r for r in selection["rows"] if r["split_seed"]==split_seed and r["target"]==target]
        winner=min(rows,key=lambda r:(r["validation_mse"],r["candidate"]))["candidate"]
        result.append(MEANS[winner])
    return result


def mean_task(exp,outcome):
    path=RUN/"tuning"/f"{exp}_{outcome}_means.json"
    if path.exists():return json.loads(path.read_text())
    start=time.time();rows=[]
    for split_seed in [0,1]:
        train,_=development(exp,outcome,split_seed)
        for target in range(3):
            for index,config in enumerate(MEANS):
                model=mean_fit(train[:2400,3:],train[:2400,target],config,seed(100,split_seed,target))
                score=float(np.mean((model.predict(train[2400:,3:])-train[2400:,target])**2))
                rows.append(dict(split_seed=split_seed,target=target,candidate=index,validation_mse=score))
    chosen=[]
    for target in range(3):
        scores=[float(np.mean([r["validation_mse"] for r in rows if r["target"]==target and r["candidate"]==i])) for i in range(len(MEANS))]
        chosen.append(int(np.argmin(scores)))
    result=dict(experiment=exp,outcome=outcome,objective="target_specific_validation_MSE",rows=rows,selected_indices=chosen,
                selected=[MEANS[i] for i in chosen],seconds=time.time()-start)
    atomic_json(path,result);return result


def residual_context(exp,outcome,split_seed):
    path=RUN/"tuning"/f"{exp}_{outcome}_residuals{split_seed}.joblib"
    selection=json.loads((RUN/"tuning"/f"{exp}_{outcome}_means.json").read_text())
    parameters=split_mean_parameters(selection,split_seed)
    if path.exists():
        context=joblib.load(path)
        # Existing caches can be retained only if every upstream setting equals
        # the independently selected split-local setting; otherwise fail closed.
        for j,model in enumerate(context["means"]):
            assert all(model.get_params()[k]==v for k,v in parameters[j].items()),"Residual cache requires independent split-local refit"
        return context
    train,valid=development(exp,outcome,split_seed)
    pred,means=oof_means(train,parameters,seed(110,split_seed),full=True)
    rtrain=train[:,:3]-pred
    rvalid=valid[:,:3]-np.column_stack([m.predict(valid[:,3:]) for m in means])
    context=dict(train=train,valid=valid,rtrain=rtrain,rvalid=rvalid,means=means)
    save(path,context);return context


def ddpm_task(exp,outcome,candidate,split_seed,groups):
    path=RUN/"tuning"/f"{exp}_{outcome}_ddpm_c{candidate}_s{split_seed}.json"
    if path.exists():return json.loads(path.read_text())
    start=time.time();train,valid=development(exp,outcome,split_seed)
    model=fit_ddpm(train,DDPMS[candidate],seed(120,split_seed),groups)
    syn=model.generate(2048,seed(121,split_seed))
    score=energy_score(syn,valid,seed(122,split_seed))
    record=dict(experiment=exp,outcome=outcome,candidate=candidate,split_seed=split_seed,energy_score=score,
                objective="joint_validation_energy_score_after_legal_category_decoding",seconds=time.time()-start)
    atomic_json(path,record);return record


def factor_task(exp,outcome,target,candidate,split_seed):
    path=RUN/"tuning"/f"{exp}_{outcome}_factor{target}_c{candidate}_s{split_seed}.json"
    if path.exists():return json.loads(path.read_text())
    start=time.time();context=residual_context(exp,outcome,split_seed)
    train,valid,rt,rv=[context[k] for k in ["train","valid","rtrain","rvalid"]]
    inputs=np.column_stack((train[:,3:],rt[:,:target]));vinputs=np.column_stack((valid[:,3:],rv[:,:target]))
    model=fit_factor(inputs,rt[:,target],FACTORS[candidate],seed(130,split_seed,target))
    score=float(model.nll(vinputs,rv[:,target]))
    record=dict(experiment=exp,outcome=outcome,target=target,candidate=candidate,split_seed=split_seed,negative_log_likelihood=score,
                objective="factor_specific_validation_NLL_with_validation_means_fitted_without_validation_people",seconds=time.time()-start)
    atomic_json(path,record);return record


def spline_task(exp,outcome):
    path=RUN/"tuning"/f"{exp}_{outcome}_splines.json"
    if path.exists():return json.loads(path.read_text())
    start=time.time();selection=json.loads((RUN/"tuning"/f"{exp}_{outcome}_means.json").read_text());rows=[]
    for split_seed in [0,1]:
        train,valid=development(exp,outcome,split_seed)
        bounds,ranges=smoothness_bounds(train,split_mean_parameters(selection,split_seed),seed(140,split_seed))
        for target in range(3):
            for candidate,config in enumerate(SPLINES):
                fit=fit_spline(train[:,3:],train[:,target],config,bounds[target],ranges[target])
                score=float(np.mean((fit.predict(valid[:,3:])-valid[:,target])**2))
                rows.append(dict(split_seed=split_seed,target=target,candidate=candidate,validation_mse=score,
                                 max_constraint_violation=fit.violation))
    selected=[]
    for target in range(3):
        scores=[float(np.mean([r["validation_mse"] for r in rows if r["target"]==target and r["candidate"]==i])) for i in range(len(SPLINES))]
        selected.append(int(np.argmin(scores)))
    record=dict(experiment=exp,outcome=outcome,objective="target_specific_prediction_MSE",rows=rows,
                selected_indices=selected,selected=[SPLINES[i] for i in selected],seconds=time.time()-start)
    atomic_json(path,record);return record


def freeze_selection(exp,outcome):
    folder=RUN/"tuning";means=json.loads((folder/f"{exp}_{outcome}_means.json").read_text());spline=json.loads((folder/f"{exp}_{outcome}_splines.json").read_text())
    ddpm_scores=[];factor_scores=[]
    for candidate in range(len(DDPMS)):
        rows=[json.loads((folder/f"{exp}_{outcome}_ddpm_c{candidate}_s{s}.json").read_text()) for s in [0,1]]
        ddpm_scores.append(float(np.mean([r["energy_score"] for r in rows])))
    chosen_factors=[]
    for target in range(3):
        scores=[]
        for candidate in range(len(FACTORS)):
            rows=[json.loads((folder/f"{exp}_{outcome}_factor{target}_c{candidate}_s{s}.json").read_text()) for s in [0,1]]
            scores.append(float(np.mean([r["negative_log_likelihood"] for r in rows])))
        factor_scores.append(scores);chosen_factors.append(FACTORS[int(np.argmin(scores))])
    result=dict(experiment=exp,outcome=outcome,means=means["selected"],splines=spline["selected"],ddpm=DDPMS[int(np.argmin(ddpm_scores))],
                factors=chosen_factors,joint_energy_scores=ddpm_scores,factor_validation_nll=factor_scores,
                forbidden_selection_signals_used=False,protocol_sha256=json.loads((RUN/"protocol.json").read_text())["sha256"])
    path=RUN/"selection"/f"{exp}_{outcome}.json"
    if path.exists():assert json.loads(path.read_text())==result
    else:atomic_json(path,result)
    return result
