"""Frozen reference population, protocol, data access and atomic checkpoints."""
from pathlib import Path
import hashlib
import json
import os
import time
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from .prepare import ROOT

RUN = ROOT / "run_v1"
NS = [500,2000,8000]
OUTCOMES = ["hdl","sbp"]
MEANS = [
    dict(learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=.0001,max_iter=300),
    dict(learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,max_iter=300),
    dict(learning_rate=.03,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.,max_iter=300),
    dict(learning_rate=.1,max_leaf_nodes=31,min_samples_leaf=50,l2_regularization=1.,max_iter=300)]
DDPMS = [dict(width=128,lr=.002,updates=5000),dict(width=128,lr=.002,updates=20000),dict(width=128,lr=.0005,updates=20000)]
FACTORS = [dict(width=64,components=5,lr=.001,updates=4000),dict(width=128,components=10,lr=.001,updates=8000),dict(width=128,components=5,lr=.0005,updates=8000)]
SPLINES = [dict(intervals=k,inflation=inflation,ridge=1e-4) for k in [2,3] for inflation in [1.,4.]]


def seed(*parts):
    return int(np.random.SeedSequence([2026110207,*map(int,parts)]).generate_state(1)[0] % (2**31-1))


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def atomic_json(path,data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def save(path,data):
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    joblib.dump(data,temp,compress=0);os.replace(temp,path)


def load_data():
    return np.load(ROOT/"cohort.npz")


def values(data, indices, outcome):
    return np.column_stack((data["x"][indices],data["y"][indices,outcome],data["z"][indices]))


def features(z,centers):
    distance = np.sum((z[:,None,:]-centers[None,:,:])**2,axis=2)
    return np.column_stack((z,np.column_stack([z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i,z.shape[1])]),
                            np.exp(-distance/(2*.08**2)),np.exp(-distance/(2*.25**2))))


def prepare_population():
    file = RUN/"population.joblib"
    if file.exists():
        return joblib.load(file)
    data = load_data();idx=data["construction"]
    z = data["z"][idx]
    rng=np.random.default_rng(seed(50));order=rng.permutation(len(idx));fit,valid=order[:3200],order[3200:]
    centers=KMeans(n_clusters=24,n_init=10,random_state=seed(51)).fit(z[fit]).cluster_centers_
    design=features(z,centers)
    # Population-definition step only. Fitted generators/remedies never receive beta0.
    beta=np.array([.25,-.25])
    targets=np.column_stack((data["x"][idx],data["y"][idx]-data["x"][idx]@beta[:,None]))
    configurations=[];scores=[];models=[]
    for j in range(4):
        losses=[]
        for alpha in [.1,1.,10.]:
            model=Ridge(alpha=alpha).fit(design[fit],targets[fit,j])
            losses.append(float(np.mean((model.predict(design[valid])-targets[valid,j])**2)))
        alpha=[.1,1.,10.][int(np.argmin(losses))]
        configurations.append(alpha);scores.append(losses)
        models.append(Ridge(alpha=alpha).fit(design,targets[:,j]))
    population=dict(centers=centers,models=models,z=data["z"][np.r_[data["pool"],data["holdout"]]].copy(),beta=beta,
                    construction_ids=data["person_id"][idx],selected_ridge=configurations,prediction_validation_mse=scores)
    save(file,population)
    atomic_json(RUN/"population_definition.json",dict(beta0=beta.tolist(),equations=["X=m0(Z)+V","Y_k=beta0.T X+g0k(Z)+epsilon_k"],
                x_noise="Independent Uniform[-1.5,1.5]",y_noise="Uniform[-.75,.75] independent for each outcome",
                ridge=configurations,ridge_candidate_mse=scores,construction_n=len(idx),z_support_n=len(population["z"]),
                population_only_truth=True,functions="Frozen linear/quadratic terms and 24 RBF centers at widths .08,.25; ridge independently selected per function by prediction MSE"))
    return population


def population_draw(size,draw_seed,outcome):
    pop=joblib.load(RUN/"population.joblib")
    rng=np.random.default_rng(draw_seed)
    z=pop["z"][rng.integers(len(pop["z"]),size=size)]
    design=features(z,pop["centers"])
    x=np.column_stack([pop["models"][j].predict(design) for j in range(2)])+rng.uniform(-1.5,1.5,(size,2))
    outcome_rng=np.random.default_rng(np.random.SeedSequence([int(draw_seed),int(outcome),501]))
    y=x@pop["beta"]+pop["models"][2+outcome].predict(design)+outcome_rng.uniform(-.75,.75,size)
    return np.column_stack((x,y,z))


def training(exp,outcome,n,rep):
    if exp=="observed":
        data=load_data();order=np.random.default_rng(seed(70,rep)).permutation(data["pool"])
        return values(data,order[:n],outcome)
    return population_draw(8000,seed(71,rep),outcome)[:n].copy()


def development(exp,outcome,split_seed):
    if exp=="observed":
        data=load_data();order=np.random.default_rng(seed(80,split_seed)).permutation(data["construction"])
        return values(data,order[:3000],outcome),values(data,order[3000:],outcome)
    return population_draw(3000,seed(81,split_seed),outcome),population_draw(1000,seed(82,split_seed),outcome)


def freeze_protocol():
    RUN.mkdir(exist_ok=True)
    manifest=json.loads((ROOT/"cohort_manifest.json").read_text())
    protocol=dict(version=1,cohort_sha256=manifest["cohort_sha256"],n=NS,replications=30,outcomes=OUTCOMES,
                  experiments=["observed","semisynthetic"],observed_m_multipliers=[1,5,20],semisynthetic_m=[2000,10000,20000,40000,80000],
                  cross_fitting=5,ddpm_candidates=DDPMS,mean_candidates=MEANS,factor_candidates=FACTORS,spline_candidates=SPLINES,
                  tuning_seeds=[0,1],tuning_policy="Independent 4000-person construction/development reserve. 3000 fit/1000 validation; mean tuning uses inner 2400/600 so density validation remains unseen by mean fitting or mean selection. Frozen selections apply across n. No coefficient or truth error is supplied to tuning.",
                  tuning_scope_caveat="Observed generator tuning trains on 3000 development people, not 8000; component settings fixed across final n, matching housing's common-specification strategy.",
                  nuisance_policy="Same independently selected per-target regression settings on real and synthetic data; 5-fold cross-fitting, no validation on final fidelity holdout.",
                  fidelity_observed_n=manifest["holdout_n"],fidelity_semisynthetic_n=8000,fidelity_repeats=3,
                  ground_distance="Euclidean X + absolute Y + Euclidean encoded Z; XY standardized on reserve and Z continuous reference-scaled on reserve; categorical contrasts legal decoded vertices",
                  calibration="Full vector Y adjustment; independent pilot m_cal=m; paired analysis folds. Ordinary residual predictions carried linearly under Y shift to make calibration exactly equivariant for the finite base release; pilot/final independent.",
                  calibration_caveat="Linear propagation of nuisance predictions is an explicit estimator implementation choice; avoids non-equivariance of refitting a nonlinear learner after adjustment. All base predictions remain cross-fitted.",
                  remedy3_class="Range/slope bounded linear-hat main effects and all six continuous-continuous pair interactions, plus categorical main effects. No categorical interactions. Restricted approximation class, not the full tensor theorem's space.",
                  target="Noncausal partially linear projection; unweighted empirical complete-case reference law",
                  weighted_sensitivity="Separate weighted empirical reference via sampling persons proportional to WTMEC2YR; retain same component objectives and report weighted target separately. No national inference or item-nonresponse correction claim.",
                  reporting="Both coordinates and sqrt(mean_rep squared_Euclidean_error / 2); pointwise bootstrap across 30 replications, not confidence interval coverage",
                  unchanged_housing=True)
    text=json.dumps(protocol,sort_keys=True,separators=(",",":"))
    signature=hashlib.sha256(text.encode()).hexdigest()
    file=RUN/"protocol.json"
    record=dict(sha256=signature,protocol=protocol)
    if file.exists():
        assert json.loads(file.read_text())==record,"Frozen protocol changed; use a new run directory"
    else:
        atomic_json(file,record)
    return signature
