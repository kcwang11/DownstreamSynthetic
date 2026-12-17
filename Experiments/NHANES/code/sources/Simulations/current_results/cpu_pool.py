"""Cooperative CPU scheduling: every CPU/GPU case has one exclusive owner."""
import argparse
import concurrent.futures as cf
import json
import os
import time

from . import groupsort_update as current
from Simulations.groupsort_full import run as native
from Simulations.nhanes_design.context import atomic_json


def worker(index):
    native.initialize("cpu")
    native.RUN=current.RUN
    native.release=current.replacement_release
    claims=current.RUN/"cuda_claims"
    claims.mkdir(exist_ok=True)
    tasks=[("nhanes",o,n,rep) for rep in range(30) for n in [500,2000] for o in [0,1]]
    completed=0
    while True:
        chosen=None
        for task in tasks:
            name=native.case_name(task)
            if (current.RUN/"cells"/(name+".json")).exists():continue
            claim=claims/(name+".json")
            try:
                with claim.open("x",encoding="utf-8") as stream:
                    json.dump(dict(pid=os.getpid(),worker=index,backend="cpu",started_unix=time.time()),stream)
                chosen=task
                break
            except FileExistsError:
                continue
        if chosen is None:break
        result=native.evaluate(chosen)
        completed+=1
        atomic_json(claim,dict(pid=os.getpid(),worker=index,backend="cpu",stage="complete",case=native.case_name(chosen)))
        count=len(list((current.RUN/"cells").glob("*.json")))
        atomic_json(current.RUN/f"status_cpu_{index}.json",dict(stage="computing",completed=count,total=120,cpu_workers=15,cuda_workers=4))
        print(json.dumps(dict(event="cpu_case_complete",worker=index,case=native.case_name(chosen),completed=count,total=120,seconds=result["seconds"])),flush=True)
    return dict(worker=index,cases=completed)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=15)
    args=parser.parse_args()
    current.prepare()
    assert current.read(current.RUN/"replay_checks.json")["status"]=="passed"
    atomic_json(current.RUN/"cooperative_cpu_amendment.json",dict(cpu_workers=args.workers,cuda_workers=4,
        reason="Use the same exclusive case reservations as the GPU workers, avoiding overlap with a pre-submitted CPU queue and allowing full use of the final cases.",
        completed_fit_checkpoints_reused=True,statistical_changes=False,source_sha256=current.sha(__file__)))
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(worker,range(args.workers)):print(json.dumps(result),flush=True)
    atomic_json(current.RUN/"status.json",dict(stage="fits_complete",completed=len(list((current.RUN/"cells").glob("*.json"))),total=120))
    print(json.dumps(dict(event="cpu_pool_complete",cases=len(list((current.RUN/"cells").glob("*.json"))))),flush=True)


if __name__=="__main__":main()
