import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import psutil
from Simulations.nhanes_design.context import atomic_json,seed
from Simulations.nn_component_tuning.run import GRID as OLD_GRID,data,initialize,key
from Simulations.nn_component_tuning.model import fit,predict

ROOT=Path(__file__).parent;RUN=ROOT/'run_v1';OLD=ROOT.parent/'nn_component_tuning/run_v1'
CONTEXTS=[('housing',r,0) for r in [0,1,2]]+[('nhanes',0,o) for o in [0,1]]


def grid():
    profiles=[dict(weight_decay=0.,parameter_bound=1.,lipschitz_cap=None,lr=.001),
              dict(weight_decay=.001,parameter_bound=4.,lipschitz_cap=None,lr=.0003),
              dict(weight_decay=.0001,parameter_bound=4.,lipschitz_cap=128.,lr=.001),
              dict(weight_decay=.0001,parameter_bound=4.,lipschitz_cap=512.,lr=.001)]
    configs=[dict(width=w,depth=d,max_updates=12000,standardize_target=True,patience_checks=6,**p)
             for w,d in [(32,2),(64,2),(64,3),(128,3)] for p in profiles]
    # Keep the previous main NN as a protected baseline; never remove it on
    # the strength of a short screening run.
    configs[0]=dict(OLD_GRID[5])
    return configs


GRID=grid()


def group(c,target):return f'{c[0]}_o{c[2]}_t{target}'


def prepare():
    RUN.mkdir(exist_ok=True)
    source=list(ROOT.glob('*.py'))+[ROOT.parent/'nn_component_tuning/model.py',ROOT.parent/'nn_component_tuning/run.py']
    protocol=dict(contexts=CONTEXTS,grid=GRID,components=12,screening_fits=192,
                  policy='Observed data only. Retain three housing replicate reserves and both NHANES outcome reserves. Same2400 fit/600 stop/1000 ranking split as previous search. Prediction MSE only; no coefficient or final-test access.',
                  screening='One outer split, maximum2000 updates per configuration. Reuse existing fits only for exact config/data/seed/budget matches.',
                  promotion='Within each dataset/outcome/target group, average screening MSE across housing pilot replicates; promote top3 plus protected baseline0. Evaluate these at full budget on both outer splits. At most96 finalist fits.',
                  purpose='Pilot to identify useful ranges before any full30-replicate tuning. No downstream evaluation or automatic full-run expansion.',
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source})
    p=RUN/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(protocol))
    else:atomic_json(p,protocol)


def task(args):
    stage,c,target,candidate,split=args
    path=RUN/stage/f'{key(c)}_t{target}_c{candidate}_s{split}.json'
    if path.exists():return
    if stage=='screen' and GRID[candidate] in OLD_GRID:
        old_index=OLD_GRID.index(GRID[candidate]);old=OLD/'screen'/f'{key(c)}_t{target}_c{old_index}_s{split}.json'
        if old.exists():
            row=json.loads(old.read_text());row.update(candidate=candidate,reused_from=str(old));atomic_json(path,row);return
    outer,valid=data(c,split);targets=2 if c[0]=='housing' else 3
    net,diagnostics=fit(outer[:2400,targets:],outer[:2400,target],outer[2400:,targets:],outer[2400:,target],
                        GRID[candidate],seed(1410,split,target),2000 if stage=='screen' else None)
    score=float(np.mean((predict(net,valid[:,targets:],diagnostics)-valid[:,target])**2))
    atomic_json(path,dict(context=list(c),target=target,candidate=candidate,split=split,validation_mse=score,diagnostics=diagnostics))


def status(stage,**details):atomic_json(RUN/'status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),**details))


def batches(stage,tasks,resources):
    # A persistent worker pool avoids repeated torch imports. Completed short
    # fits can immediately make room for another fit instead of a batch barrier.
    remaining=iter(tasks);done_count=0;active={};exhausted=False
    with concurrent.futures.ProcessPoolExecutor(max_workers=resources['workers'],initializer=initialize,
                                               initargs=(resources['threads'],)) as pool:
        while not exhausted or active:
            load=psutil.cpu_percent(interval=.2)
            cpu_free=math.floor(max(0,.75-load/100)*(psutil.cpu_count(logical=False) or 1))//resources['threads']
            ram_free=math.floor(.7*psutil.virtual_memory().available/resources['per_job_bytes'])
            slots=min(resources['workers']-len(active),max(0,cpu_free),max(0,ram_free))
            for _ in range(slots):
                try:args=next(remaining)
                except StopIteration:exhausted=True;break
                active[pool.submit(task,args)]=args
            if active:
                done,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:future.result();del active[future];done_count+=1
                status(stage,completed=done_count,total=len(tasks),active_fits=len(active))
            elif not exhausted:time.sleep(2)


def main():
    prepare()
    resources=json.loads((OLD/'resources.json').read_text())['chosen']
    atomic_json(RUN/'resources.json',dict(source=str(OLD/'resources.json'),chosen=resources,
                  rationale='Recent measured4x256 profile conservatively bounds pilot maximum3x128; current CPU/RAM checked at each submission.',
                  initial_available_ram=psutil.virtual_memory().available,initial_cpu_percent=psutil.cpu_percent(interval=1)))
    try:
        tasks=[('screen',c,t,k,0) for c in CONTEXTS for t in range(2 if c[0]=='housing' else 3) for k in range(16)]
        batches('screen',tasks,resources)
        rows=[json.loads(p.read_text()) for p in (RUN/'screen').glob('*.json')];assert len(rows)==192
        groups={}
        for row in rows:groups.setdefault(group(row['context'],row['target']),[]).append(row)
        promotions={}
        for g,rr in groups.items():
            scores=[(float(np.mean([r['validation_mse'] for r in rr if r['candidate']==k])),k) for k in range(16)]
            promotions[g]=sorted({0}|{k for _,k in sorted(scores)[:3]})
        atomic_json(RUN/'promotions.json',promotions)
        tasks=[('final',c,t,k,s) for c in CONTEXTS for t in range(2 if c[0]=='housing' else 3)
               for k in promotions[group(c,t)] for s in [0,1]]
        batches('final',tasks,resources)
        summary=[];selections={}
        for c in CONTEXTS:
            selections[key(c)]=[]
            for t in range(2 if c[0]=='housing' else 3):
                scores=[]
                for k in promotions[group(c,t)]:
                    rr=[json.loads((RUN/'final'/f'{key(c)}_t{t}_c{k}_s{s}.json').read_text()) for s in [0,1]]
                    scores.append((float(np.mean([r['validation_mse'] for r in rr])),k,rr))
                score,k,rr=min(scores,key=lambda x:(x[0],x[1]));baseline=next(v for v,kk,_ in scores if kk==0)
                record=dict(context=list(c),target=t,candidate=k,config=GRID[k],validation_mse=score,baseline_validation_mse=baseline,
                            relative_mse_reduction=1-score/baseline,stopping_updates=[r['diagnostics']['selected_updates'] for r in rr])
                selections[key(c)].append(record)
                summary.append(dict(context=key(c),target=t,candidate=k,validation_mse=score,baseline_validation_mse=baseline,
                                    relative_mse_reduction=1-score/baseline,**GRID[k]))
        protocol=json.loads((RUN/'protocol.json').read_text())
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['source_sha256'].items())
        atomic_json(RUN/'selections_frozen.json',dict(selections=selections,protocol_sha256=hashlib.sha256((RUN/'protocol.json').read_bytes()).hexdigest(),
                                                    frozen_unix=time.time(),coefficient_results_used=False))
        with (RUN/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
        status('complete',components=12,screening_fits=192,finalist_fits=len(tasks),downstream_evaluation_performed=False)
    except BaseException as error:status('failed',error=repr(error));raise


if __name__=='__main__':main()
