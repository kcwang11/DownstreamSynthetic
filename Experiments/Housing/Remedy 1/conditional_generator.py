from real_data import BUILD, ROOT, VERIFY, case_files, coefficient, design, digest, invoke_gpu, read, seed, write
import numpy as np
from Simulations.current_results.conditional_mean_models import fit_means

def conditional_coefficient(args, train, means, settings, spec, folder, key, k):
    g,n,r=args.group,args.n,args.rep
    params=design("fit_settings.json")["groups"][f"g{g}_n{n}"].get("nuisance")
    invoke_gpu(args,"z",g,n,r)
    z=np.load(folder/"z.npz")
    models,residual=fit_means(train,[dict(family="legacy",**p) for p in means],seed(25,g,n,r))
    white=settings["family"]=="white"
    loc=residual.mean(0) if white else np.zeros(k)
    center=residual-loc
    factor=np.linalg.cholesky(center.T @ center / n) if white else np.eye(k)
    target_residual=np.linalg.solve(factor,center.T).T if g else residual
    samples=np.load(BUILD/("final_"+key+".npz"))
    held=np.vstack((samples["test"],samples["other"]))
    held_residual=held[:,:k]-np.column_stack([model.predict(held[:,k:]) for model in models])
    if g: held_residual=np.linalg.solve(factor,(held_residual-loc).T).T
    np.savez(folder/"response_inputs.npz",target=target_residual,location=loc,factor=factor,held_target=held_residual,
             **{which+"_mean":np.column_stack([model.predict(z[which]) for model in models]) for which in z.files})
    invoke_gpu(args,"response",g,n,r)
    return coefficient(np.load(folder/"conditional.npz")["release"],g,params,spec["analysis_seed"])
