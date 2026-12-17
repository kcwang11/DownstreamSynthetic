"""Rebuild application samples and refit an individual reporting replication."""
import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DATASET = "nhanes"
GROUPS = (1, 2)
METHODS = ("ordinary", "conditional", "calibrated", "constrained_spline", "constrained_nn")
ACTIVE = tuple(os.environ.get("STUDY_METHODS", ",".join(METHODS)).split(","))
BUILD = Path(os.environ.get("DOWNSTREAM_BUILD", ROOT / "build")).resolve() / "real_data"
RECORDS = ROOT / "Logs"
DESIGN = ROOT / "design"
VERIFY = os.environ.get("DOWNSTREAM_VERIFY", "1") != "0"
sys.path.insert(0, str(CODE / "kernels"))
for method_dir in ("No remedy","Remedy 1","Remedy 2","Remedy 3"):
    sys.path.append(str(ROOT / method_dir))
for env_name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["SCIKIT_LEARN_DATA"] = str(ROOT / "data/california")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=None)
def design(name):
    return read(DESIGN / name)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def compressed(name):
    with gzip.open(DESIGN / name, "rt") as stream:
        return json.load(stream)


def seed(*parts):
    return int(np.random.SeedSequence([2026112254,*parts]).generate_state(1)[0] % (2**31-1))


def housing_seed(*parts):
    return int(np.random.SeedSequence([20261350,*parts]).generate_state(1)[0])


def raw_data():
    from Simulations.nhanes_design import prepare, context
    BUILD.mkdir(parents=True, exist_ok=True)
    prepare.RAW = ROOT / "data/nhanes"
    prepare.ROOT = BUILD
    prepare.build()
    cohort = np.load(BUILD / "cohort.npz")
    cohort_hashes = read(RECORDS / "data/cohort_arrays.json") if VERIFY else {}
    for key, expected in cohort_hashes.items():
        if digest(cohort[key]) != expected:
            raise ValueError(f"Different NHANES cohort array: {key}")
    inputs = {g: context.values(cohort, np.arange(len(cohort["x"])), g-1) for g in GROUPS}
    holdouts = compressed("nhanes_holdouts.json.gz")
    splits = compressed("splits.json.gz")
    hashes = read(RECORDS / "data/array_hashes.json") if VERIFY else {}
    def save(name, **arrays):
        for column, array in arrays.items():
            if VERIFY and digest(array) != hashes[name][column]:
                raise ValueError(f"Different values or row order in {name}/{column}")
        np.savez_compressed(BUILD / (name + ".npz"), **arrays)
    for row in splits["development_groups"]:
        g,n,s = row["g"],row["n"],row["split"]
        values = inputs[g]
        save(f"dev_g{g}_n{n}_s{s}",train=values[row["fitting_indices"]],
             valid=values[row["validation_indices"]],reference=values[row["reference_indices"]])
    for row in splits["reporting_records"]:
        g,n,r = row["g"],row["n"],row["replication"]
        key = f"g{g}_n{n}_r{r}"
        ix = np.random.default_rng(context.seed(70,r)).permutation(cohort["pool"])[:n]
        test_ids = holdouts["orders"][holdouts["cases"][key]]
        save("final_" + key,train=inputs[g][ix],test=inputs[g][test_ids[:2000]],other=inputs[g][test_ids[2000:]])
    print("Rebuilt the development and reporting samples.")


def case_files(g, n, r):
    key = f"g{g}_n{n}_r{r}"
    family = "_".join(ACTIVE) if set(ACTIVE) != set(METHODS) else ""
    folder = BUILD / "fits" / family / key
    folder.mkdir(parents=True, exist_ok=True)
    spec = design("fit_seeds.json")[key]
    config = design("fit_settings.json")["groups"][f"g{g}_n{n}"]
    return key,folder,spec,config["means"],config["conditional"]


def gpu_stage(stage, g, n, r):
    import torch
    from Simulations.current_results.conditional_diffusion_models import fit_diffusion, Diffusion
    from Simulations.real_data.generators import DdpmSettings, fit_ddpm_generator
    from Simulations.real_data.data import TabularSample
    key,folder,spec,_,s = case_files(g,n,r)
    m = 20*n
    k = 3 if g else 2
    with np.load(BUILD / ("final_" + key + ".npz")) as samples:
        train = samples["train"]
        held = np.vstack((samples["test"],samples["other"]))
    torch.set_num_threads(1)
    if stage == "joint":
        torch.set_float32_matmul_precision("high")
        model = fit_ddpm_generator(TabularSample.from_matrix_xy_z(train),housing_seed(n,r,0,10),
                                   DdpmSettings(device="cuda",float32_matmul_precision="high"))
        seeds=spec["generation_seeds"]
        diagnostic=np.vstack([model.generate(min(4096,20000-i*4096),ss).matrix_xy_z() for i,ss in enumerate(seeds)])
        np.savez(folder/"joint.npz",release=model.generate(m,spec["ordinary_release_seed"]).matrix_xy_z(),
                 pilot=model.generate(m,spec["pilot_seed"]).matrix_xy_z(),diagnostic=diagnostic)
        from Simulations.real_data.loss import epsilon_losses
        noise = spec
        losses = {}
        for split,data in (("train",train),("test",held)):
            torch.set_float32_matmul_precision("highest" if split=="test" else "high")
            values=epsilon_losses(model.model,data,model.location,model.scale,model.alpha_bars,
                                  draws=4,seed=noise["loss_"+split+"_seed"])
            losses[split+"_mse"]=float(values.astype(float).mean())
        write(folder/"joint_loss.json",losses)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    groups = read(BUILD/"cohort_manifest.json")["categorical_z_groups"] if g else []
    if stage == "z":
        # The code used an empty collection for Housing categorical groups.
        fit_diffusion(train[:,k:],None,s["z_config"],seed(12,int(bool(g)),n,r),[s["z_updates"]],
                      lambda u,model:model.save(folder/"z_model.npz"),groups)
        model = Diffusion.load(folder/"z_model.npz","cuda")
        np.savez(folder/"z.npz",release=model.generate(None,spec["release_z_seed"],size=m),
                 diagnostic=model.generate(None,spec["diagnostic_z_seed"],size=20000))
    elif stage == "response":
        a = np.load(folder / "response_inputs.npz")
        fit_diffusion(a["target"],train[:,k:],s["response_config"],seed(14,g,n,r),[s["response_updates"]],
                      lambda u,model:model.save(folder/"response_model.npz"))
        model = Diffusion.load(folder/"response_model.npz","cuda")
        z = np.load(folder/"z.npz")
        arrays = {}
        for which in ("release","diagnostic"):
            draw=model.generate(z[which],spec[which+"_xy_seed"])
            if g: draw=draw @ a["factor"].T + a["location"]
            arrays[which]=np.column_stack((draw+a[which+"_mean"],z[which]))
        np.savez(folder/"conditional.npz",**arrays)
        losses={}
        for j,(split,target,zvals) in enumerate([("train",a["target"],train[:,k:]),
                                                 ("test",a["held_target"],held[:,k:])]):
            loss=model.losses(target,zvals,seed(seed(15,g,n,r),j),draws=2)
            losses[split+"_mse"]=float(loss.astype(float).mean())
        write(folder/"conditional_loss.json",losses)
    elif stage == "groupsort":
        groupsort(g,n,r,"cuda")


def invoke_gpu(args,stage,g,n,r):
    command = [args.gpu_python,str(Path(__file__).resolve()),stage,"--group",str(g),"--n",str(n),"--rep",str(r)]
    subprocess.run(command,check=True)


def groupsort(g,n,r,device):
    import torch
    from sklearn.model_selection import KFold
    from Simulations.nhanes_design.context import seed as ncseed
    from Simulations.groupsort_full.model import fit,predict
    key,folder,spec,_,_=case_files(g,n,r)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    matrix=np.load(folder/"joint.npz")["release"]
    targets=(["bmi","waist","hdl" if g==1 else "sbp"] if g else ["income","house_value"])
    choices=design("fit_settings.json")["groupsort"]
    fold_seed=ncseed(311,r,n,20*n) if g else housing_seed(n,r,0,20,21)
    k=len(targets)
    case = f"{'nhanes' if g else 'housing'}_o{max(g-1,0)}_n{n}_r{r}_m{20*n}"
    overrides = design("fit_settings.json")["mixed_devices"].get(case, {})
    predictions = {}
    records = []
    for fold,(train,test) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for j,target in enumerate(targets):
            choice=choices[target]
            for start in range(2):
                if overrides.get(f"{fold}/{j}/{start}", device) != device:
                    continue
                fit_seed=ncseed(2820,fold_seed,fold,j,start)
                model,log=fit(matrix[train,k:],matrix[train,j],choice["config"],fit_seed,choice["frozen_updates"],
                              device=device,automatic=choice["automatic"])
                label = f"f{fold}_t{j}_s{start}"
                predictions[label] = predict(model,matrix[test,k:])
                records.append(dict(label=label,fold=fold,column=j,target=target,start=start,seed=fit_seed,training_mse=log["training_mse"],
                                    update=log["selected_update"]))
    np.savez(folder / f"groupsort_{device}.npz", **predictions)
    write(folder / f"groupsort_{device}_fits.json", records)


def fit_groupsort(args, recorded, fold_seed, matrix, k):
    from sklearn.model_selection import KFold
    g, n, r = args.group, args.n, args.rep
    key, folder, _, _, _ = case_files(g,n,r)
    overrides = design("fit_settings.json")["mixed_devices"].get(recorded["case"])
    devices = sorted(set(overrides.values())) if overrides else [recorded["backend"]]
    predictions = np.empty((len(matrix), k))
    records = []
    outputs = {}
    for device in devices:
        if device == "cuda":
            invoke_gpu(args,"groupsort",g,n,r)
        else:
            groupsort(g,n,r,"cpu")
        with np.load(folder / f"groupsort_{device}.npz") as values:
            outputs.update({label: values[label] for label in values})
        records.extend(read(folder / f"groupsort_{device}_fits.json"))
    for fold, (_, test) in enumerate(KFold(5, shuffle=True, random_state=fold_seed).split(matrix)):
        for column in range(k):
            options = [row for row in records if row["fold"] == fold and row["column"] == column]
            if len(options) != 2:
                raise ValueError(f"Expected two starts for {key}, fold {fold}, column {column}")
            best = min(options, key=lambda row: (row["training_mse"], row["start"]))
            predictions[test,column] = outputs[best["label"]]
    return predictions


def coefficient(matrix,g,params,random_seed,pred=None):
    if g:
        from Simulations.nhanes_design.models import coefficient as estimate
        return estimate(matrix,params,random_seed,prediction=pred)[0]
    from Simulations.real_data.data import TabularSample
    from Simulations.real_data.nuisance import ordinary_coefficient,coefficient_from_predictions
    sample=TabularSample.from_matrix_xy_z(matrix)
    return np.array([ordinary_coefficient(sample,random_seed) if pred is None else coefficient_from_predictions(sample,*pred.T)])


def refit(args):
    import torch
    from Simulations.nhanes_design import context as nc
    g,n,r=args.group,args.n,args.rep
    key,folder,spec,means,settings=case_files(g,n,r)
    m=n*20
    k=3 if g else 2
    train=np.load(BUILD/("final_"+key+".npz"))["train"]
    config=design("fit_settings.json")["groups"][f"g{g}_n{n}"]
    params=config.get("nuisance")
    target_seed=nc.seed(300,r,n) if g else housing_seed(n,r,2)
    fold_seed=nc.seed(311,r,n,m) if g else housing_seed(n,r,0,20,21)
    pilot_seed=nc.seed(313,r,n,m) if g else housing_seed(n,r,0,20,24)
    torch.set_num_threads(1)
    target=coefficient(train,g,params,target_seed)
    if VERIFY:
        dataset = "nhanes" if g else "housing"
        reference = read(ROOT / "Remedy 1/Logs/conditional" / dataset / "analysis_manifest.json")[key]
        np.testing.assert_allclose(target,reference["target_beta"],atol=1e-12,rtol=1e-12)
    estimates = {}
    if set(ACTIVE) - {"conditional"}:
        from joint_generator import joint_release
        joint=joint_release(args,train,config,spec,key,folder,m)
        matrix=joint["release"]
    if "ordinary" in ACTIVE:
        estimates["ordinary"]=coefficient(matrix,g,params,fold_seed)
    if "calibrated" in ACTIVE:
        from calibration import calibrated_coefficient
        estimates["calibrated"]=calibrated_coefficient(joint,matrix,g,k,params,pilot_seed,fold_seed,target)
    if "constrained_spline" in ACTIVE:
        from constrained_regressions import spline_coefficient
        estimates["constrained_spline"]=spline_coefficient(matrix,g,k,params,fold_seed,config)
    if "conditional" in ACTIVE:
        from conditional_generator import conditional_coefficient
        estimates["conditional"]=conditional_coefficient(args,train,means,settings,spec,folder,key,k)
    if "constrained_nn" in ACTIVE:
        from constrained_regressions import network_coefficient
        estimates["constrained_nn"]=network_coefficient(args,spec,matrix,g,k,params,fold_seed)
    outcome=max(g-1,0)
    case=key
    result={method:beta.tolist() for method,beta in estimates.items()}
    write(folder/"coefficients.json",dict(group=g,n=n,replication=r,target=target.tolist(),estimates=result))
    if not VERIFY:
        print(f"Computed {len(result)} coefficient estimates for {case}.")
        return
    with (RECORDS/"coefficients.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if (row["dataset"]==("nhanes" if g else "housing") and int(row["outcome"])==outcome and
                    int(row["n"])==n and int(row["replication"])==r and row["method"] in result):
                np.testing.assert_allclose(result[row["method"]],json.loads(row["estimate"]),rtol=1e-9,atol=1e-10,
                                           err_msg=f"{case} {row['method']}")
    print(f"Verified the coefficient estimates for {case} ({len(result)} methods).")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["data","case","all","joint","z","response","groupsort","collect","transport"])
    parser.add_argument("--group",type=int,choices=GROUPS,default=GROUPS[0])
    parser.add_argument("--n",type=int,choices=[500,2000,8000],default=500)
    parser.add_argument("--rep",type=int,choices=range(30),default=0)
    parser.add_argument("--gpu-python",default=os.environ.get("DOWNSTREAM_GPU_PYTHON",sys.executable))
    args=parser.parse_args()
    if args.stage=="data":raw_data()
    elif args.stage in ("z","joint","response","groupsort"):gpu_stage(args.stage,args.group,args.n,args.rep)
    elif args.stage=="case":
        refit(args)
        from reporting import transport
        transport(args.group,args.n,args.rep)
    elif args.stage=="transport":
        from reporting import transport
        transport(args.group,args.n,args.rep)
    elif args.stage=="collect":
        from reporting import collect
        collect()
    else:
        raw_data()
        from reporting import collect,transport
        for g in GROUPS:
            for n in (500,2000,8000):
                for r in range(30):
                    args.group,args.n,args.rep=g,n,r
                    refit(args)
                    transport(g,n,r)
        collect()


if __name__=="__main__":
    sys.modules["real_data"] = sys.modules[__name__]
    main()
