from real_data import BUILD, ROOT, VERIFY, case_files, coefficient, design, digest, invoke_gpu, read, seed, write
import numpy as np

def joint_release(args, train, config, spec, key, folder, m):
    g,n,r=args.group,args.n,args.rep
    invoke_gpu(args,"joint",g,n,r)
    joint=np.load(folder/"joint.npz")
    matrix=joint["release"]
    case=f"{'nhanes' if g else 'housing'}_o{max(g-1,0)}_n{n}_r{r}_m{m}"
    if VERIFY:
        archived=next(row for row in read(ROOT/"Remedy 3/Logs/groupsort_cases.json") if row["case"]==case)
        if digest(matrix)!=archived["release_sha256"]:
            raise ValueError(f"Joint synthetic sample differs from the recorded sample for {case}")
    return joint
