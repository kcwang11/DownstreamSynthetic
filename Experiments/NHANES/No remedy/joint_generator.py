from real_data import BUILD, ROOT, VERIFY, case_files, coefficient, design, digest, invoke_gpu, read, seed, write
import numpy as np
from Simulations.nhanes_design import context as nc

def joint_release(args, train, config, spec, key, folder, m):
    g,n,r=args.group,args.n,args.rep
    from Simulations.nhanes_design.models import fit_ddpm
    from Simulations.current_results.nhanes_joint import fit_checkpoints
    nc.ROOT=BUILD
    groups=read(BUILD/"cohort_manifest.json")["categorical_z_groups"]
    model_seed=nc.seed(302,r,n,g-1,0)
    if n<8000:
        choice=config["joint"]
        joint=fit_checkpoints(train,choice["config"],model_seed,[choice["updates"]])
    else:
        joint=fit_ddpm(train,config["joint"]["config"],model_seed,groups)
    dia_seed=spec["generation_seed"]
    np.savez(folder/"joint.npz",release=joint.generate(m,nc.seed(310,r,n,m,g-1)),
             pilot=joint.generate(m,nc.seed(312,r,n,m,g-1)),diagnostic=joint.generate(20000,dia_seed))
    from Simulations.real_data.loss import epsilon_losses
    noise=spec
    # The joint NHANES model used the original holdout order for denoising.
    cohort=np.load(BUILD/"cohort.npz")
    ids=design("nhanes_native_holdouts.json")[str(r)]
    hold=nc.values(cohort,ids,g-1)
    losses={}
    for split,data in (("train",train),("test",hold)):
        loss=epsilon_losses(joint.net,data,joint.location,joint.scale,joint.bars,
                            draws=4,seed=noise["loss_"+split+"_seed"])
        losses[split+"_mse"]=float(loss.astype(float).mean())
    write(folder/"joint_loss.json",losses)
    joint=np.load(folder/"joint.npz")
    matrix=joint["release"]
    case=f"{'nhanes' if g else 'housing'}_o{max(g-1,0)}_n{n}_r{r}_m{m}"
    if VERIFY:
        archived=next(row for row in read(ROOT/"Remedy 3/Logs/groupsort_cases.json") if row["case"]==case)
        if digest(matrix)!=archived["release_sha256"]:
            raise ValueError(f"Joint synthetic sample differs from the recorded sample for {case}")
    return joint
