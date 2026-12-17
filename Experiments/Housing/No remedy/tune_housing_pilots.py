"""Replay the two Housing pilot searches that preceded the reporting experiments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "code"))
import argparse
from functools import partial
import os
from pathlib import Path
import subprocess
import sys

from tuning_support import BUILD, DESIGN, ROOT, VERIFY, archived, write

import numpy as np


def load_cuda_torch():
    # The pilot launcher used the CPU scientific packages together with CUDA PyTorch.
    import scipy
    import sklearn
    from sklearn import datasets, ensemble, linear_model
    from scipy import sparse, stats
    gpu_python = os.environ["DOWNSTREAM_GPU_PYTHON"]
    site = subprocess.check_output([gpu_python, "-c",
                                    "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    sys.path.insert(0, site)
    try:
        import torch
    finally:
        sys.path.remove(site)
    if not torch.cuda.is_available():
        raise RuntimeError("The Housing pilot requires a CUDA build of PyTorch.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.set_default_dtype(torch.float32)


def joint_pilot(folder):
    from Simulations.real_data import heldout_ddpm_pilot as pilot
    full = pilot.load_california_housing_split(save_artifacts=False).full
    ordering = np.random.default_rng(pilot.seed(1)).permutation(full.x.size)
    development = pilot.subset(full,ordering[5000:7000])
    scores = {}
    for name, width, updates in pilot.CANDIDATES:
        rows = []
        for n in pilot.NS:
            for rep in range(pilot.REPS):
                order = np.random.default_rng(pilot.seed(rep,3)).permutation(ordering[7000:])
                train = pilot.subset(full,order[:n])
                settings = pilot.DdpmSettings(device="cuda",optimization_updates=updates,float32_matmul_precision="high")
                factory = None if width==128 else partial(pilot.PilotDenoiser,width=width)
                generator = pilot.fit_ddpm_generator(train,pilot.seed(n,rep,6),settings,denoiser_factory=factory)
                metrics = pilot.fidelity(generator,development,rep,10,3)
                write(folder/f"{name}_n{n}_r{rep}.json",metrics)
                rows.append(metrics["w1"])
        scores[name] = float(np.mean(rows))
    selected = min(scores,key=scores.get)
    write(folder/"selection.json",dict(selected=selected,scores=scores))
    if VERIFY:
        ref = archived("housing_joint","selection.json")
        assert selected == ref["selected"]
        np.testing.assert_allclose([scores[k] for k in scores],[ref["scores"][k] for k in scores],rtol=1e-8)


def regression_pilot(folder):
    from Simulations.real_data import regression_performance_tuning as pilot
    pilot.ROOT = folder
    pilot.s.ROOT = folder/"population"
    pilot.s.ROOT.mkdir(parents=True,exist_ok=True)
    (folder/"validation").mkdir(parents=True,exist_ok=True)
    full = pilot.load_california_housing_split(save_artifacts=False).full
    train = {"observed":pilot.b.subset(full,np.load(DESIGN/"housing_regression_pilot_rows.npy")),
             "semisynthetic":pilot.s.population().generate(8000,pilot.s.seed(0,20))}
    grid = pilot.GB+pilot.NN
    rows = [pilot.validate_case(sample,c,experiment,0) for experiment,sample in train.items() for c in grid]
    shortlist = {family:sorted((c["name"] for c in grid if c["family"]==family),
                               key=lambda name:pilot.score(rows,name))[:2] for family in ("gb","nn")}
    for experiment,sample in train.items():
        for names in shortlist.values():
            for name in names:
                config = next(c for c in grid if c["name"]==name)
                rows.append(pilot.validate_case(sample,config,experiment,1))
    chosen = {family:min(names,key=lambda name:pilot.score(rows,name)) for family,names in shortlist.items()}
    scores = {name:pilot.score(rows,name) for names in shortlist.values() for name in names}
    steps = int(1.25*np.median([r["selected_updates"] for r in rows if r["name"]==chosen["nn"]]))
    write(folder/"selection.json",dict(chosen=chosen,scores=scores,neural_refit_updates=steps))
    if VERIFY:
        ref = archived("housing_regression","selection.json")
        assert chosen=={k:v["name"] for k,v in ref["configurations"].items()}
        assert steps==ref["neural_refit_updates"]
        np.testing.assert_allclose([scores[k] for k in scores],[ref["scores"][k] for k in scores],rtol=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot",choices=["joint","regression"])
    args=parser.parse_args()
    load_cuda_torch()
    from threadpoolctl import threadpool_limits
    folder=BUILD/"tuning"/("housing_"+args.pilot+"_pilot")
    folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        (joint_pilot if args.pilot=="joint" else regression_pilot)(folder)

