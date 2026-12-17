"""Transport, copying diagnostics and summaries for the two application figures."""
import csv
import io
import json
from pathlib import Path
import zipfile
import numpy as np

from real_data import BUILD, RECORDS, DESIGN, VERIFY, ROOT, DATASET, GROUPS, ACTIVE, case_files, read, write


def archived_record(archive, suffix):
    with zipfile.ZipFile(archive) as files:
        hits=[p for p in files.namelist() if p.endswith("/"+suffix)]
        if len(hits)!=1:
            raise ValueError(f"Expected exactly one {suffix} in {archive}")
        return json.loads(files.read(hits[0]))


def transport_cost(a,b,k):
    import ot
    from scipy.spatial.distance import cdist
    cost=cdist(a[:,k:],b[:,k:])
    for start in range(0,len(a),128):
        sl=slice(start,start+128)
        if k==2:
            cost[sl]+=abs(a[sl,0,None]-b[None,:,0])
        else:
            cost[sl]+=cdist(a[sl,:2],b[:,:2])
        cost[sl]+=abs(a[sl,k-1,None]-b[None,:,k-1])
    result,details=ot.emd2(np.full(len(a),1/len(a)),np.full(len(b),1/len(b)),cost,
                           numThreads=1,numItermax=10_000_000,log=True)
    if details["warning"] or details["result_code"]!=1:
        raise ArithmeticError(details["warning"])
    return float(result)


def transport(g,n,r):
    from Simulations.real_data import copying
    from Simulations.real_data.data import load_california_housing_split
    key,folder,_,_,_=case_files(g,n,r)
    k=3 if g else 2
    dataset="nhanes" if g else "housing"
    outcome=("medhouseval","hdl","sbp")[g]
    a=np.load(BUILD/("final_"+key+".npz"))
    train,test=a["train"],a["test"]
    with zipfile.ZipFile(DESIGN / "diagnostic_indices.zip") as archive:
        with np.load(io.BytesIO(archive.read(key + ".npz"))) as stored:
            indices = {name: stored[name] for name in stored.files}
    if g:
        held=np.vstack((test,a["other"]))
    else:
        full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
        held=full[indices["reference_indices"]]
    copying.ROOT=DESIGN
    copying.NHANES=BUILD
    computed={}
    families = []
    if set(ACTIVE) - {"conditional"}:
        families.append(("joint_ddpm","joint"))
    if "conditional" in ACTIVE:
        families.append(("conditional","conditional"))
    for family,file in families:
        q=np.load(folder/(file+".npz"))["diagnostic"]
        result={"train_draws":[],"test_draws":[]}
        for generated, training in zip(indices["generated_indices"], indices["training_indices"]):
            query=q[generated]
            result["train_draws"].append(transport_cost(train[training],query,k))
            result["test_draws"].append(transport_cost(held,query,k))
        result["train_w1"]=float(np.mean(result["train_draws"]))
        result["test_w1"]=float(np.mean(result["test_draws"]))
        loc=train.mean(0)
        spread=train.std(0)
        scale=(np.where(spread>1e-8,spread,1.) if family=="joint_ddpm" else np.maximum(spread,1e-8))
        t,p,z=[(matrix-loc)/scale for matrix in (train,test,q)]
        km,tl,pl,_=copying.partition(t,p,int(indices["partition_seed"]))
        scores=[copying.reference_score(t,p,block,tl,pl,km.predict(block))["ct"] for block in np.split(z,10)]
        train_original=copying.physical(train,dataset,outcome)
        q_original=copying.physical(q,dataset,outcome)
        matches=int(copying.interval_mask(train_original,q_original,dataset,outcome).sum())
        result.update(read(folder/(file+"_loss.json")),ct=float(np.mean(scores)),tolerance_matches=matches,
                      generated_records=len(q))
        computed[family]=result
    count = indices["generated_indices"].shape[1]
    row = dict(n=n, replication=r, generated_records_per_comparison=count, draws=len(indices["generated_indices"]),
               components=computed)
    if g:
        row.update(g=g, outcome=outcome, test_records=len(held), train_records=min(n,count))
    else:
        row.update(real_test_records=len(held), real_train_records=min(n,count))
    write(folder/"transport.json",row)
    if not VERIFY:
        print(f"Computed transport and memorization diagnostics for {key}.")
        return
    original=archived_record(RECORDS/f"transport/{dataset}_original.zip",key+".json")
    anchor=archived_record(ROOT/"No remedy/Logs/joint_fit_records.zip",key+".json")
    response=archived_record(ROOT/f"Remedy 1/Logs/conditional/{dataset}_fits.zip","analysis/"+key+".json")["response_diagnostics"]
    for family,ref in [("joint_ddpm",anchor),("conditional",response)]:
        if family not in computed:
            continue
        for name in ("train_draws","test_draws"):
            np.testing.assert_allclose(computed[family][name],original["components"][family][name],
                                       atol=1e-10,rtol=1e-10,err_msg=f"{key} {family} {name}")
        for name in ("train_mse","test_mse","ct","tolerance_matches"):
            np.testing.assert_allclose(computed[family][name],ref[name],rtol=1e-6,atol=1e-8,
                                       err_msg=f"{key} {family} {name}")
    print(f"Verified the transport and memorization diagnostics for {key}.")


def appendix_rows(records):
    output=[]
    for (g,n,family),values in sorted(records.items()):
        if len(values)!=30:
            raise ValueError(f"Missing replications in group {g}, n={n}, {family}")
        row=dict(group=g,n=n,family=family)
        for key in ("train_mse","test_mse","train_w1","test_w1","ct"):
            row[key]=float(np.mean([r[key] for r in values]))
        for key in ("tolerance_matches","generated_records"):
            row[key]=sum(r[key] for r in values)
        output.append(row)
    return output


def save_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_outputs(g, n, r):
    key = f"g{g}_n{n}_r{r}"
    combined = len(ACTIVE) == 5
    root = BUILD / "fits"
    if not combined:
        folders = [root / "_".join(ACTIVE) / key]
    elif (root / key / "coefficients.json").is_file() and (root / key / "transport.json").is_file():
        folders = [root / key]
    else:
        folders = [root / name / key for name in
                   ("ordinary", "conditional", "calibrated", "constrained_spline_constrained_nn")]
    estimates = {}
    target = None
    measurements = None
    for folder in folders:
        case = read(folder / "coefficients.json")
        if target is not None and not np.allclose(case["target"],target,rtol=1e-12,atol=1e-12):
            raise ValueError(f"Different real-data targets for {key}")
        target = case["target"]
        estimates.update(case["estimates"])
        transport_row = read(folder / "transport.json")
        if measurements is None:
            measurements = transport_row
        else:
            for family, value in transport_row["components"].items():
                measurements["components"].setdefault(family,value)
    if estimates.keys() != set(ACTIVE):
        raise ValueError(f"Missing estimates for {key}")
    return target, estimates, measurements


def collect():
    output = BUILD if len(ACTIVE)==5 else BUILD / "summaries" / "_".join(ACTIVE)
    output.mkdir(parents=True, exist_ok=True)
    coefficients = []
    diagnostics = {}
    transport_rows = []
    for g in GROUPS:
        for n in (500,2000,8000):
            for r in range(30):
                target, estimates, row = fit_outputs(g,n,r)
                for method, estimate in estimates.items():
                    err = np.asarray(estimate) - target
                    coefficients.append(dict(dataset=DATASET,outcome=max(g-1,0),n=n,replication=r,m=20*n,
                                             method=method,estimate=json.dumps(estimate),target=json.dumps(target),
                                             mean_squared_coordinate_error=float(np.mean(err**2))))
                transport_rows.append(row)
                for family,values in row["components"].items():
                    diagnostics.setdefault((g,n,family),[]).append(values)
    write(output/(DATASET+"_transport.json"),transport_rows)
    save_csv(output/"coefficients.csv",coefficients)
    save_csv(output/"appendix_diagnostics.csv",appendix_rows(diagnostics))


def recorded_appendix():
    """Recompute all 18 rows using the actual per-replication measurements."""
    records={}
    for dataset,groups in [(DATASET,GROUPS)]:
        rows=read(RECORDS/"transport"/(dataset+".json"))
        with zipfile.ZipFile(ROOT/"No remedy/Logs/joint_fit_records.zip") as joint, \
             zipfile.ZipFile(ROOT/"Remedy 1/Logs/conditional"/(dataset+"_fits.zip")) as cond:
            jnames={Path(p).stem:p for p in joint.namelist()}
            cnames={Path(p).stem:p for p in cond.namelist() if "/analysis/" in p}
            for row in rows:
                n,r,g=row["n"],row["replication"],row.get("g",0)
                key=f"g{g}_n{n}_r{r}"
                js=json.loads(joint.read(jnames[key]))
                cs=json.loads(cond.read(cnames[key]))["response_diagnostics"]
                for family,values in [("conditional",cs),("joint_ddpm",js)]:
                    result=dict(values)
                    result.update({k:row["components"][family][k] for k in ["train_w1","test_w1"]})
                    records.setdefault((g,n,family),[]).append(result)
    BUILD.mkdir(exist_ok=True,parents=True)
    rows=appendix_rows(records)
    save_csv(BUILD/"archived_appendix_diagnostics.csv",rows)
    return rows


if __name__=="__main__":
    recorded_appendix()
