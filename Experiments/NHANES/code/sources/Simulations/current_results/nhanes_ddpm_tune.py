"""Two development replicates, Housing selection rules, then paired NHANES full30."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import concurrent.futures as cf
import shutil
import subprocess
import time
import joblib
import numpy as np
from . import conditional_diffusion_common as c
from . import nhanes_ddpm_full30 as p

TUNE=p.RUN/'tuning'
NS=[500,2000,8000]


def response_configs(n):
    return c.diffusion_configs(False)+([dict(width=64,dropout=.5,weight_decay=.1,lr=.001,horizon=4000,steps=200,marginal=False)] if n==500 else [])


def response_checkpoints(n):return [0,50,100,250,500,1500,4000] if n==500 else c.DIFFUSION_CHECKPOINTS


def folder(stage,g,n,s,i):return TUNE/stage/f'g{g}_n{n}_s{s}_c{i}'


def prepare():
    if (TUNE/'protocol.json').exists():return
    p.validate();TUNE.mkdir(exist_ok=True)
    sources=p.source_paths()+[c.ROOT/'nhanes_ddpm_tune.py',c.ROOT/'nhanes_ddpm_tune_gpu.py']
    inputs={};means={'choices':{}};allrows=[]
    for g in [1,2]:
        for n in NS:
            rows=[]
            for i in range(4):
                rr=[]
                for s in range(3):
                    root=c.ROOT/'conditional_mean_revision/run_v1/means'/f'g{g}_n{n}_s{s}_c{14+i}'
                    record=c.read(root/'complete.json');assert c.sha(root/'context.joblib')==record['context_sha256']
                    for name in ['complete.json','context.joblib']:inputs[str(root/name)]=c.sha(root/name)
                    rr.append(record)
                config={k:v for k,v in rr[0]['config'].items() if k!='family'}
                rows.append(dict(candidate=i,config=config,validation_by_factor=np.mean([r['validation_mse'] for r in rr],0).tolist(),splits=rr))
            ids=[min(range(4),key=lambda i:rows[i]['validation_by_factor'][j]) for j in range(3)]
            selected=dict(candidates=ids,configs=[rows[i]['config'] for i in ids],validation_by_factor=[rows[i]['validation_by_factor'][j] for j,i in enumerate(ids)])
            assert selected==c.read(p.OLD/'mean_choices_frozen.json')['choices'][f'g{g}_n{n}']['boosted']
            means['choices'][f'g{g}_n{n}']={'boosted':selected};allrows.extend([dict(g=g,n=n,**r) for r in rows])
            for s in [0,1]:
                for path in [c.SOURCE/'data'/f'dev_g{g}_n{n}_s{s}.npz',c.SOURCE/'reference_controls'/f'g{g}_n{n}_s{s}.joblib']:
                    inputs[str(path)]=c.sha(path)
    c.atomic(TUNE/'means_frozen.json',means);c.atomic(TUNE/'mean_candidates.json',allrows)
    protocol=dict(authorized_unix=time.time(),development_replicates=[0,1],mean_development_splits=[0,1,2],
        means='Same four Housing-family boosted candidates; minimize three-split standardized heldout prediction MSE separately per response. Reuse hash-verified existing development fits.',
        Z='Two regularization packages times checkpoints500/1500/4000; minimize mean marginal energy over two development fits.',
        conditional='Average conditional energy over two development fits. Keep candidates within best+.05*abs(best). Prefer candidates meeting the original one-sided CT lower5 control and tolerance-match-rate control in BOTH fits; select minimum mean energy among preferred, or among eligible if none preferred. Report any fallback explicitly.',
        extension='The initial six-candidate grid found no n500 candidate satisfying both development copying controls. Before inspecting reporting coefficients, extend ONLY n500 to checkpoints0/50/100/250/500/1500/4000 and add dropout.5 weight_decay.1. Zero updates is the original zero-correction Gaussian-reference model. The initial partial reporting attempt is preserved in run_v1 and is not used for selection or final reporting. No coefficient errors prompted this extension.',
        response_candidates={str(n):dict(configs=response_configs(n),checkpoints=response_checkpoints(n)) for n in NS},
        scoring='Four full response draws at512 real heldout Z per fit, standardized by real-training response SD. Copying uses4000 generated full records split into8blocks of500, original saved real controls, and public recording tolerances.',
        coefficients='No downstream coefficient discrepancy enters hyperparameter selection. Frozen choices precede new reporting pilot coefficients. All earlier inspected results are acknowledged.',
        pilot='After freezing, run reporting replicates0/1 for both outcomes and all n; retain them as the first two of30. No filtering or coefficient-based reselection.',
        architecture='Original Gaussian-reference epsilon predictor plus learned correction; three64-unit SiLU layers,200cosine steps,AdamW lr.001,horizon4000. No high-positive CT penalty, no joint-W1 target, no conditional-mean gap rejection.',
        source_sha256={str(x):c.sha(x) for x in sources},input_sha256=inputs)
    c.atomic(TUNE/'protocol.json',protocol)
    for path in sources:shutil.copy2(path,p.RUN/'source_snapshot'/path.name)
    c.atomic(p.RUN/'status.json',dict(state='tuning_prepared',updated_unix=time.time()))


def worker(stage,case):
    name='_'.join(map(str,case));logs=TUNE/'logs';logs.mkdir(exist_ok=True)
    with (logs/f'{stage}_{name}.log').open('a',encoding='utf-8') as log:
        subprocess.run([c.GPU,'-u','-m','Simulations.current_results.nhanes_ddpm_tune_gpu',stage,*map(str,case)],cwd=c.SIM.parent,
            stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def batch(stage,tasks):
    started=time.time()
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(worker,stage,case) for case in tasks]
        for done,f in enumerate(cf.as_completed(futures),1):
            f.result();value=dict(stage=stage,done=done,total=len(tasks),elapsed_seconds=time.time()-started,updated_unix=time.time())
            c.atomic(TUNE/'status.json',value);c.atomic(p.RUN/'status.json',dict(state='tuning_'+stage,**value));print(value,flush=True)


def z_select():
    choices={};allrows=[]
    for n in NS:
        rows=[]
        for i in range(2):
            for u in c.DIFFUSION_CHECKPOINTS:
                rr=[c.read(folder('Z',1,n,s,i)/f'u{u}.json') for s in [0,1]]
                rows.append(dict(candidate=i,updates=u,config=rr[0]['config'],validation_energy=float(np.mean([r['validation_energy'] for r in rr])),replicates=rr))
        choices[f'd1_n{n}']=min(rows,key=lambda x:x['validation_energy']);allrows.extend([dict(n=n,**x) for x in rows])
    c.atomic(TUNE/'Z_choices.json',dict(choices=choices));c.atomic(TUNE/'Z_candidates.json',allrows)


def prepare_inputs():
    means=c.read(TUNE/'means_frozen.json')['choices'];zchoices=c.read(TUNE/'Z_choices.json')['choices']
    for g in [1,2]:
        for n in NS:
            for s in [0,1]:
                path=TUNE/'inputs'/f'g{g}_n{n}_s{s}.npz'
                if path.exists():continue
                train,valid,_=c.dev(g,n,s);choice=means[f'g{g}_n{n}']['boosted'];models=[];residual=[]
                for j,i in enumerate(choice['candidates']):
                    root=c.ROOT/'conditional_mean_revision/run_v1/means'/f'g{g}_n{n}_s{s}_c{14+i}'
                    context=joblib.load(root/'context.joblib');models.append(context['means'][j]);residual.append(context['residual'][:,j])
                predict=lambda z:np.column_stack([m.predict(z) for m in models])
                zc=zchoices[f'd1_n{n}'];z=np.load(folder('Z',1,n,s,zc['candidate'])/f'u{zc["updates"]}_draws.npz')['generated']
                ids=np.random.default_rng(c.seed(30,g,n) if s==0 else c.seed(30,g,n,s)).choice(len(valid),512,replace=False)
                ez=np.tile(valid[ids,3:],(4,1));target=np.column_stack(residual)
                if s==0:np.testing.assert_array_equal(target,np.load(p.OLD/'dev_inputs/boosted_residual'/f'g{g}_n{n}.npz')['train_target'])
                path.parent.mkdir(exist_ok=True);np.savez_compressed(path,train_target=target,train_z=train[:,3:],validation_target=valid[:,:3]-predict(valid[:,3:]),validation_z=valid[:,3:],
                    fresh_z=z,fresh_mean=predict(z),energy_z=ez,energy_mean=predict(ez),energy_truth=valid[ids,:3],response_scale=train[:,:3].std(0))


def copying_group(g,n):
    from Simulations.real_data.published_copying import reference_score,verify_reference
    from Simulations.real_data.recording_precision_lookup import physical,interval_mask
    verify_reference();outcome=p.OUTCOMES[g]
    for s in [0,1]:
        train,valid,_=c.dev(g,n,s);ref=joblib.load(c.SOURCE/'reference_controls'/f'g{g}_n{n}_s{s}.joblib')
        tp,vp=[physical(x,'nhanes',outcome) for x in [train,valid]];real=int(interval_mask(tp,vp,'nhanes',outcome).sum())
        for i in range(len(response_configs(n))):
            root=folder('response',g,n,s,i)
            for u in response_checkpoints(n):
                path=root/f'u{u}_copying.json'
                if path.exists():continue
                q=np.load(root/f'u{u}_draws.npz')['generated'];z=(q-ref['loc'])/ref['sd']
                scores=[reference_score(ref['train'],ref['reference'],b,ref['tl'],ref['pl'],ref['km'].predict(b))['ct'] for b in np.split(z,8)]
                matches=int(interval_mask(tp,physical(q,'nhanes',outcome),'nhanes',outcome).sum());ct=float(np.mean(scores));floor=float(np.quantile(ref['null_ct'],.05))
                c.atomic(path,dict(ct_mean=ct,ct_draws=scores,null_ct_floor=floor,tolerance_matches=matches,validation_tolerance_matches=real,
                    generated_records=len(q),validation_records=len(valid),copying_control_comparable=ct>=floor and matches/len(q)<=real/len(valid)))
    return g,n


def freeze():
    choices={};groups=[]
    for g in [1,2]:
        for n in NS:
            rows=[]
            for i in range(len(response_configs(n))):
                for u in response_checkpoints(n):
                    rr=[dict(**c.read(folder('response',g,n,s,i)/f'u{u}.json'),**c.read(folder('response',g,n,s,i)/f'u{u}_copying.json')) for s in [0,1]]
                    rows.append(dict(candidate=i,updates=u,config=rr[0]['config'],validation_energy=float(np.mean([x['validation_energy'] for x in rr])),
                        copying_control_comparable=all(x['copying_control_comparable'] for x in rr),replicates=rr))
            best=min(x['validation_energy'] for x in rows);limit=best+.05*abs(best);eligible=[x for x in rows if x['validation_energy']<=limit]
            clear=[x for x in eligible if x['copying_control_comparable']];chosen=min(clear or eligible,key=lambda x:x['validation_energy'])
            choices[f'g{g}_n{n}_boosted_residual']=chosen;groups.append(dict(g=g,n=n,choice=chosen,candidates=rows,energy_limit=limit,copying_fallback=not bool(clear)))
    c.atomic(TUNE/'conditional_candidates.json',groups)
    value=dict(conditional=choices,means=c.read(TUNE/'means_frozen.json'),z=c.read(TUNE/'Z_choices.json'),frozen_unix=time.time(),development_replicates=2,
        no_pilot_coefficients_used=True,selection_before_new_reporting_pilot=True,prior_results_previously_inspected=True,tuning_protocol_sha256=c.sha(TUNE/'protocol.json'))
    assert not list((p.RUN/'analysis').glob('*.json'));c.atomic(p.RUN/'selections_frozen.json',value)
    spec=c.read(p.RUN/'protocol.json');tune=c.read(TUNE/'protocol.json')
    spec['source_sha256']=tune['source_sha256'];spec['input_sha256'].update(tune['input_sha256'])
    spec.update(settings='Retuned on two development fits using the Housing energy and one-sided copying criteria; boosted means retain three-split MSE selection.',
        existing_pilots='All reporting models fitted afresh. The first two reporting replicates are retained in the full30.',tuning_protocol_sha256=c.sha(TUNE/'protocol.json'))
    c.atomic(p.RUN/'protocol.json',spec);c.atomic(TUNE/'selections_complete.json',dict(frozen=True,copying_fallback_groups=[(x['g'],x['n']) for x in groups if x['copying_fallback']],frozen_unix=time.time()))
    print('Frozen selections',[(x['g'],x['n'],x['choice']['candidate'],x['choice']['updates'],x['copying_fallback']) for x in groups],flush=True)


def run():
    prepare()
    if not (TUNE/'selections_complete.json').exists():
        batch('Z',[(1,n,s,i) for n in NS for s in [0,1] for i in range(2)])
        z_select();prepare_inputs();batch('response',[(g,n,s,i) for g in [1,2] for n in NS for s in [0,1] for i in range(len(response_configs(n)))])
        c.atomic(p.RUN/'status.json',dict(state='tuning_copying_checks',updated_unix=time.time()))
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            for value in pool.map(lambda x:copying_group(*x),[(g,n) for g in [1,2] for n in NS]):print('Copying checks',value,flush=True)
        freeze()
    if not (p.RUN/'pilot_complete.json').exists():p.run(pilot=True)
    p.run()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','run']);args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    try:
        with threadpool_limits(1):prepare() if args.phase=='prepare' else run()
    except Exception as error:
        c.atomic(p.RUN/'status.json',dict(state='failed',error=repr(error),updated_unix=time.time()));raise


if __name__=='__main__':main()
