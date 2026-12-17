"""Per-response mean development, followed by a hard two-replication pilot gate.

Current published tables are never modified by prepare/develop/pilot/gate.
No full fit is authorized by this program unless the saved gate passes and
matches the current frozen selection and all eighteen pilot model hashes.
"""
import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import shutil
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import joblib
import numpy as np
from . import conditional_structure_pipeline as previous
from . import conditional_structure_finish as shared
from .conditional_structure_models import fit_global,fit_neural,draw_z,extract_marginal,ConditionalStructureRelease
from .conditional_mean_models import configurations,fit_means
from .full_autoregressive import FullAutoregressive
from .report import write_csv,csv_rows
from Simulations.real_data.published_copying import reference_score,partition,verify_reference
from Simulations.real_data.recording_precision_lookup import physical,interval_mask

ROOT=previous.ROOT;SIM=previous.SIM;BASE=previous.RUN;RUN=ROOT/'conditional_mean_revision/run_v1';old=previous.old;GROUPS=previous.GROUPS
read=previous.read;sha=previous.sha;atomic=previous.atomic;key=previous.key;energy=previous.energy
PHASES=['Separate-response mean search','Conditional residual search','Two-replication pilot fits','Pilot memorization diagnostics','Pilot downstream analysis','Pilot gate']
WEIGHTS=[.25,.35,.05,.15,.15,.05]


def seed(*parts):return old.seed(2026112251,*parts)
def data(g,n,r):return previous.data(g,n,r)
def case_tasks():return previous.case_tasks()
def pilot_tasks():return [(g,n,r) for g in range(3) for n in [500,2000,8000] for r in [0,1]]
def mean_folder(t):g,n,s,c=t;return RUN/'means'/f'g{g}_n{n}_s{s}_c{c}'
def model_folder(t):return RUN/'models'/key(*t)
def diag_folder(t):return RUN/'diagnostics/conditional'/key(*t)
def dev_data(g,n,s):
    with np.load(BASE/f'data/dev_g{g}_n{n}_s{s}.npz') as d:return [d[x] for x in ['train','valid','reference']]


def status(stage,done,total,start,initial=0,state='running',**extra):
    fraction=done/max(1,total);rate=(time.time()-start)/(done-initial) if done>initial else None
    atomic(RUN/'status.json',dict(state=state,stage=PHASES[stage],completed=done,total=total,percent=100*fraction,
        overall_percent=100*(sum(WEIGHTS[:stage])+WEIGHTS[stage]*fraction),eta_seconds=rate*(total-done) if rate else None,updated_unix=time.time(),**extra))


def batch(stage,tasks,fn,done_path,workers):
    pending=[t for t in tasks if not done_path(t).exists()];done=len(tasks)-len(pending);initial=done;start=time.time();status(stage,done,len(tasks),start,initial)
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=old.initialize) as pool:
        futures={pool.submit(fn,t):t for t in pending}
        for f in cf.as_completed(futures):
            value=f.result();done+=1;status(stage,done,len(tasks),start,initial)
            print(json.dumps(dict(stage=stage,completed=done,total=len(tasks),task=futures[f],seconds=value.get('seconds'))),flush=True)


def prepare():
    RUN.mkdir(parents=True,exist_ok=True);path=RUN/'protocol.json'
    if path.exists():return read(path)
    before=RUN/'before';before.mkdir(exist_ok=True)
    protected=[SIM.parent/'current_working_draft.tex']+list((ROOT/'run_v1/tables').glob('*.csv'))+[ROOT/f'run_v1/tables/{n}.tex' for n in ['housing_observed','nhanes_observed','memorization_observed','conditional_memorization_observed']]
    for p in protected:shutil.copy2(p,before/p.name)
    source=read(BASE/'protocol.json')
    protocol=dict(scope='Housing and NHANES HDL/SBP only; original n and paired targets; m20n. Full run blocked until eighteen-case pilot gate passes.',
        previous_run=str(BASE),data='Reuse previous fixed development partitions and reporting references. Development pool may overlap final training. Reporting records have been inspected previously, and are not called untouched.',
        mean_search='Fourteen additional smooth mean specifications plus four saved boosting baselines. Select independently for every response, using validation MSE and apparent-training gap. Use the same five-fold assignments as the saved mean baselines; final predictions use the full fitted mean.',
        mean_families='Constant, standardized ridge, quadratic additive/tensor-product splines with ridge penalties, and strongly regularized shallow histogram boosting. Constants are controls, not automatic winners: conditional predictive quality must also pass.',
        mean_plans=[.03,.06,.10],mean_selection='For each response, retain base-mean validation MSE within10% of the best. Prefer candidates whose average relative gap is at most the plan limit. Within one descriptive split SE of best eligible validation MSE, prefer simpler means. Overlapping splits give descriptive SEs, not independent uncertainty.',
        development_gate=dict(mean_factor_gap=.10,individual_factor_gap=.20,test_factor_mse_cost=.10,conditional_energy_cost=.10),
        pilot_gate=dict(mean_factor_gap=.10,individual_factor_gap=.20,test_factor_mse_cost=.10,test_w1_cost=.10,conditional_energy_cost=.10,w1_relative_gap_floor=.05),
        copying_gate='Generated tolerance-match rate no greater than held-out real control rate; mean CT no lower than empirical fifth percentile of real-versus-real controls. Pilot controls use disjoint halves of the4000 reporting records, matched2000-record Q and P sizes, with16 random repartitions per fit. Repartitions overlap; this is an operational convention, not a published privacy or memorization cutoff.',
        no_coefficient_selection=True,full_run_requires_pilot_gate=True,gate_limits_are_operational_not_published_cutoffs=True,
        mean_candidates={f'g{g}_n{n}':configurations(n)+[dict(family='legacy',**c) for c in previous.mean_configs(g,n)] for g in range(3) for n in [500,2000,8000]},
        protected_sha256={str(p):sha(p) for p in protected},development_sources=source['development_sources'],
        housing_development_indices=source['housing_development_indices'],reporting_records=source['reporting_records'],
        sources={str(ROOT/name):sha(ROOT/name) for name in ['conditional_mean_models.py','conditional_mean_repair.py','conditional_structure_models.py']})
    atomic(path,protocol);return protocol


def mean_task(t):
    g,n,s,c=t;start=time.time();folder=mean_folder(t);folder.mkdir(parents=True,exist_ok=True);train,valid,_=dev_data(g,n,s);k=2 if not g else 3
    spec=read(RUN/'protocol.json')['mean_candidates'][f'g{g}_n{n}'][c]
    if spec['family']=='legacy':
        source=previous.mean_folder((g,n,s,c-len(configurations(n))))/'context.joblib';context=joblib.load(source)
    else:
        means,residual=fit_means(train,[spec]*k,previous.seed(5,g,n,s));context=dict(means=means,residual=residual,response_scale=train[:,:k].std(0))
    joblib.dump(context,folder/'context.joblib');means,scale=context['means'],context['response_scale']
    losses=[((np.column_stack([m.predict(x[:,k:]) for m in means])-x[:,:k])/scale)**2 for x in [train,valid]]
    result=dict(g=g,n=n,split=s,candidate=c,config=spec,train_mse=losses[0].mean(0).tolist(),validation_mse=losses[1].mean(0).tolist(),
        relative_gap=(losses[1].mean(0)/losses[0].mean(0)-1).tolist(),context_sha256=sha(folder/'context.joblib'),seconds=time.time()-start)
    atomic(folder/'complete.json',result);return result


def complexity(c):
    f=c['family']
    if f=='constant':return 0
    if f=='ridge':return 1+1/(1+c['penalty'])
    if f=='spline':return 3+int(c['interactions'])+1/(1+c['penalty'])
    return 6+np.log1p(c['max_iter']*c['max_leaf_nodes'])


def mean_plans(g,n):
    configs=read(RUN/'protocol.json')['mean_candidates'][f'g{g}_n{n}'];k=2 if not g else 3;records=[]
    for c in range(len(configs)):
        rr=[read(mean_folder((g,n,s,c))/'complete.json') for s in range(3)]
        records.append(dict(c=c,validation=np.mean([x['validation_mse'] for x in rr],0),se=np.std([x['validation_mse'] for x in rr],0,ddof=1)/np.sqrt(3),gap=np.mean([x['relative_gap'] for x in rr],0)))
    plans=[]
    for limit in [.03,.06,.10]:
        chosen=[];flags=[]
        for j in range(k):
            eligible=[x for x in records if x['gap'][j]<=limit]
            flags.append(bool(eligible))
            if not eligible:eligible=sorted(records,key=lambda x:x['gap'][j])[:1]
            optimum=min(eligible,key=lambda x:x['validation'][j]);eligible=[x for x in eligible if x['validation'][j]<=optimum['validation'][j]+optimum['se'][j]]
            chosen.append(min(eligible,key=lambda x:(complexity(configs[x['c']]),x['validation'][j]))['c'])
        if chosen not in [x['candidates'] for x in plans]:plans.append(dict(candidates=chosen,base_mean_gap_limit=limit,base_mean_gap_feasible=flags))
    return plans


def baseline(g,n,s):
    choice=read(BASE/'selections_frozen.json')['choices'][f'g{g}_n{n}']['choice'];folder=BASE/'development'/f'g{g}_n{n}_c{choice["candidate"]}_s{s}'
    train,valid,_=dev_data(g,n,s);model=joblib.load(folder/'response.joblib');v=read(folder/'metrics.json')
    return dict(train=model.score(train)['mse'].mean(0),valid=model.score(valid)['mse'].mean(0),energy=v['validation_energy'])


def residual_specs():
    result=[dict(family='gaussian',components=1,updates=0),dict(family='gmm',components=3,updates=0)]
    for d,updates in [(dict(width=16,components=1,dropout=.3,minimum_scale=.15,weight_decay=.03,lr=.001,horizon=2000),[100,500,2000]),
                      (dict(width=32,components=3,dropout=.4,minimum_scale=.1,weight_decay=.03,lr=.001,horizon=2000),[250,1000,2000])]:
        result += [dict(family='mdn',components=d['components'],updates=u,neural=d) for u in updates]
    return result


def development_group(t):
    g,n=t;start=time.time();folder=RUN/'search'/f'g{g}_n{n}';folder.mkdir(parents=True,exist_ok=True);plans=mean_plans(g,n);specs=residual_specs();baselines=[baseline(g,n,s) for s in range(3)]
    atomic(folder/'progress.json',dict(completed_splits=0,total_splits=len(plans)*3))
    all_results=[]
    for p,plan in enumerate(plans):
        for s in range(3):
            train,valid,_=dev_data(g,n,s);contexts=[joblib.load(mean_folder((g,n,s,c))/'context.joblib') for c in plan['candidates']]
            means=[ctx['means'][j] for j,ctx in enumerate(contexts)];residual=np.column_stack([ctx['residual'][:,j] for j,ctx in enumerate(contexts)]);scale=train[:,:len(means)].std(0)
            neural_cache={}
            for c,spec in enumerate(specs):
                target=RUN/'development'/f'g{g}_n{n}_p{p}_c{c}_s{s}';target.mkdir(parents=True,exist_ok=True)
                if (target/'metrics.json').exists():continue
                if spec['family']=='mdn':
                    name=json.dumps(spec['neural'],sort_keys=True)
                    if name not in neural_cache:
                        checkpoints=[v['updates'] for v in specs if v.get('neural')==spec['neural']]
                        neural_cache[name]=fit_neural(means,residual,train,scale,spec['neural'],seed(1,g,n,s,p,spec['components']),checkpoints)
                    model=neural_cache[name][spec['updates']]
                else:model=fit_global(means,residual,scale,spec['components'],seed(2,g,n,s,p,c))
                joblib.dump(model,target/'response.joblib');scores=[model.score(x)['mse'].mean(0) for x in [train,valid]]
                z=np.load(previous.dev_z_folder((g,n,s))/'draws.npz')['z'];q=model.given_z(z,seed(3,g,n,s));ref=previous.reference_context(g,n,s);cq=(q-ref['loc'])/ref['sd']
                ct=[reference_score(ref['train'],ref['reference'],b,ref['tl'],ref['pl'],ref['km'].predict(b))['ct'] for b in np.split(cq,8)]
                dataset,outcome=GROUPS[g];tp,vp,qp=[physical(x,dataset,outcome) for x in [train,valid,q]]
                value=dict(g=g,n=n,split=s,plan=p,candidate=c,train_by_factor=scores[0].tolist(),validation_by_factor=scores[1].tolist(),gap_by_factor=(scores[1]/scores[0]-1).tolist(),
                    validation_energy=energy(model,valid,scale,seed(4,g,n,s)),ct_mean=float(np.mean(ct)),null_ct=ref['null_ct'],
                    tolerance_matches=int(interval_mask(tp,qp,dataset,outcome).sum()),real_matches=int(interval_mask(tp,vp,dataset,outcome).sum()),
                    validation_nll=float(model.score(valid)['nll'].mean()),model_sha256=sha(target/'response.joblib'))
                atomic(target/'metrics.json',value)
            atomic(folder/'progress.json',dict(completed_splits=p*3+s+1,total_splits=len(plans)*3))
        for c,spec in enumerate(specs):
            rr=[read(RUN/'development'/f'g{g}_n{n}_p{p}_c{c}_s{s}/metrics.json') for s in range(3)]
            train=np.mean([v['train_by_factor'] for v in rr],0);valid=np.mean([v['validation_by_factor'] for v in rr],0);gap=np.mean([v['gap_by_factor'] for v in rr],0)
            base_valid=np.mean([v['valid'] for v in baselines],0);energy_value=float(np.mean([v['validation_energy'] for v in rr]));ct=float(np.mean([v['ct_mean'] for v in rr]));floor=float(np.quantile(np.concatenate([v['null_ct'] for v in rr]),.05))
            conditions=dict(mean_factor_gap=bool(np.max(gap)<=.10),individual_factor_gap=bool(np.max([v['gap_by_factor'] for v in rr])<=.20),
                heldout_factor_quality=bool(np.all(valid<=1.10*base_valid)),conditional_energy=bool(energy_value<=1.10*np.mean([v['energy'] for v in baselines])),
                copying=bool(ct>=floor),tolerance=bool(sum(v['tolerance_matches'] for v in rr)/12000<=sum(v['real_matches'] for v in rr)/3000))
            all_results.append(dict(plan=p,candidate=c,spec=spec,mean_candidates=plan['candidates'],mean_configs=[read(RUN/'protocol.json')['mean_candidates'][f'g{g}_n{n}'][j] for j in plan['candidates']],
                train_by_factor=train.tolist(),validation_by_factor=valid.tolist(),relative_gap_by_factor=gap.tolist(),validation_y_mse=float(valid[-1]),validation_mse=float(valid.mean()),
                validation_y_se=float(np.std([v['validation_by_factor'][-1] for v in rr],ddof=1)/np.sqrt(3)),validation_energy=energy_value,validation_nll=float(np.mean([v['validation_nll'] for v in rr])),
                ct_mean=ct,null_ct_floor=floor,conditions=conditions,eligible=all(conditions.values())))
    eligible=[v for v in all_results if v['eligible']];passed=bool(eligible)
    if not eligible:eligible=sorted(all_results,key=lambda v:(sum(not x for x in v['conditions'].values()),max(v['relative_gap_by_factor']),v['validation_y_mse']))[:1]
    best=min(eligible,key=lambda v:v['validation_y_mse']);eligible=[v for v in eligible if v['validation_y_mse']<=best['validation_y_mse']+best['validation_y_se']]
    choice=min(eligible,key=lambda v:(v['validation_energy'],v['validation_mse']))
    result=dict(g=g,n=n,choice=choice,development_gate_passed=passed,plans=plans,candidates=all_results,seconds=time.time()-start);atomic(folder/'complete.json',result);return result


def freeze():
    choices={f'g{g}_n{n}':read(RUN/'search'/f'g{g}_n{n}/complete.json') for g in range(3) for n in [500,2000,8000]}
    snapshot=RUN/'source_snapshot';snapshot.mkdir(exist_ok=True);sources={}
    for name in ['conditional_mean_models.py','conditional_mean_repair.py','conditional_structure_models.py','conditional_structure_finish.py']:
        target=snapshot/name
        if not target.exists():shutil.copy2(ROOT/name,target)
        assert sha(target)==sha(ROOT/name);sources[str(target)]=sha(target)
    value=dict(choices=choices,protocol_sha256=sha(RUN/'protocol.json'),implementation_sha256=sources,selection_before_final_coefficients=not bool(list((RUN/'cells').glob('*.json'))),frozen_unix=time.time())
    path=RUN/'selections_frozen.json'
    if path.exists():assert read(path)['choices']==choices
    else:atomic(path,value)


def fit_case(t):
    g,n,r=t;start=time.time();folder=model_folder(t);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return read(folder/'complete.json')
    if r>=2:require_pilot_pass()
    train=data(*t)[0];choice=read(RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}']['choice'];means,residual=fit_means(train,choice['mean_configs'],previous.seed(20,g,n,r));scale=train[:,:len(means)].std(0);c=choice['spec']
    if c['family']=='mdn':model=fit_neural(means,residual,train,scale,c['neural'],seed(5,g,n,r),[c['updates']])[c['updates']]
    else:model=fit_global(means,residual,scale,c['components'],seed(5,g,n,r))
    joblib.dump(model,folder/'response.joblib');source=old.RUN/'models'/key(*t)/'model.npz';extract_marginal(source).save(folder/'marginal.npz')
    wrapper=ConditionalStructureRelease(str(folder/'marginal.npz'),str(folder/'response.joblib'));joblib.dump(wrapper,folder/'conditional.joblib')
    value=dict(g=g,n=n,replication=r,config=c,mean_configs=choice['mean_configs'],training_sha256=shared.legacy.fingerprint(train),
        model_sha256=sha(folder/'conditional.joblib'),response_sha256=sha(folder/'response.joblib'),marginal_sha256=sha(folder/'marginal.npz'),marginal_source=str(source),marginal_source_sha256=sha(source),selection_sha256=sha(RUN/'selections_frozen.json'),seconds=time.time()-start)
    atomic(folder/'complete.json',value);return value


def diagnose(t):
    shared.run=sys.modules[__name__];return shared.evaluate(t)


def downstream(t):
    shared.run=sys.modules[__name__];return shared.downstream(t)


def real_controls(t):
    g,n,r=t;target=RUN/'real_controls'/f'{key(*t)}.json';target.parent.mkdir(exist_ok=True)
    if target.exists():return read(target)
    train,test,other=data(*t);held=np.concatenate((test,other));loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.);a=(train-loc)/sd;scores=[]
    for j in range(16):
        order=np.random.default_rng(seed(6,g,n,r,j)).permutation(len(held));b,c=[(held[ix]-loc)/sd for ix in [order[:2000],order[2000:]]]
        km,tl,pl,_=partition(a,b,seed(7,g,n,r,j));scores.append(reference_score(a,b,c,tl,pl,km.predict(c))['ct'])
    value=dict(g=g,n=n,replication=r,real_CT=scores,source_sha256=shared.legacy.fingerprint(held),overlapping_repartitions=True);atomic(target,value);return value


def gate():
    start=time.time();status(5,0,1,start);rows=[];sources={}
    for g in range(3):
        for n in [500,2000,8000]:
            tasks=[(g,n,r) for r in [0,1]];rr=[read(diag_folder(t)/'metrics.json') for t in tasks];baseline=[read(BASE/'diagnostics/conditional'/key(*t)/'metrics.json') for t in tasks]
            factor_gap=np.mean([np.asarray(v['test_mse_by_factor'])/v['train_mse_by_factor']-1 for v in rr],0);new_mse=np.mean([v['test_mse_by_factor'] for v in rr],0);old_mse=np.mean([v['test_mse_by_factor'] for v in baseline],0)
            floor=float(np.quantile(np.concatenate([real_controls(t)['real_CT'] for t in tasks]),.05));ct=float(np.mean([v['ct_mean'] for v in rr]));tw=float(np.mean([v['train_w1'] for v in rr]));vw=float(np.mean([v['test_w1'] for v in rr]));old_tw=float(np.mean([v['train_w1'] for v in baseline]));old_vw=float(np.mean([v['test_w1'] for v in baseline]));energy_new=float(np.mean([v['test_energy'] for v in rr]));energy_old=float(np.mean([v['test_energy'] for v in baseline]))
            matches=sum(v['tolerance_matches'] for v in rr);real_matches=sum(v['heldout_tolerance_matches'] for v in rr)
            checks=dict(development_gate=read(RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}']['development_gate_passed'],
                average_factor_gap=bool(np.max(factor_gap)<=.10),individual_factor_gap=bool(np.max([np.asarray(v['test_mse_by_factor'])/v['train_mse_by_factor']-1 for v in rr])<=.20),
                heldout_factor_quality=bool(np.all(new_mse<=1.10*old_mse)),test_w1_quality=bool(vw<=1.10*old_vw),w1_gap=bool(vw/tw-1<=max(.05,old_vw/old_tw-1)),
                conditional_energy=bool(energy_new<=1.10*energy_old),copying=bool(ct>=floor),tolerance=bool(matches/40000<=real_matches/8000))
            rows.append(dict(g=g,dataset=GROUPS[g][0],outcome=GROUPS[g][1],n=n,replications=2,passed=all(checks.values()),conditions=checks,
                relative_factor_gaps=factor_gap.tolist(),train_mse=float(np.mean([v['train_mse'] for v in rr])),test_mse=float(np.mean([v['test_mse'] for v in rr])),test_factor_mse_ratio=(new_mse/old_mse).tolist(),
                train_w1=tw,test_w1=vw,ct_mean=ct,real_CT_floor=floor,tolerance_matches=matches,generated_records_searched=40000,test_energy=energy_new,old_test_energy=energy_old))
            for t in tasks:
                model=model_folder(t)/'complete.json';metric=diag_folder(t)/'metrics.json';sources[str(model)]=sha(model);sources[str(metric)]=sha(metric)
    result=dict(passed=all(v['passed'] for v in rows),groups=rows,selection_sha256=sha(RUN/'selections_frozen.json'),pilot_source_sha256=sources,limits=read(RUN/'protocol.json')['pilot_gate'],full_run_allowed=all(v['passed'] for v in rows))
    atomic(RUN/'pilot_gate.json',result);write_csv(RUN/'pilot_diagnostics.csv',[{k:(json.dumps(v) if isinstance(v,(dict,list)) else v) for k,v in row.items()} for row in rows])
    status(5,1,1,start,state='pilot_passed' if result['passed'] else 'pilot_failed',full_run_allowed=result['passed'])
    print(json.dumps(result),flush=True);return result


def require_pilot_pass():
    path=RUN/'pilot_gate.json'
    if not path.exists():raise RuntimeError('Full run blocked: the eighteen-case pilot gate has not been evaluated.')
    value=read(path)
    if not value['passed'] or not value['full_run_allowed']:raise RuntimeError('Full run blocked: at least one pilot gate failed.')
    assert value['selection_sha256']==sha(RUN/'selections_frozen.json'),'Pilot gate belongs to a different selection'
    for p,s in value['pilot_source_sha256'].items():assert sha(p)==s,'Pilot model or diagnostics changed after the gate'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','means','search','freeze','pilot','gate','launch','full']);parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();old.initialize()
    if args.command=='prepare':prepare()
    elif args.command=='means':
        tasks=[(g,n,s,c) for g in range(3) for n in [500,2000,8000] for s in range(3) for c in range(len(read(RUN/'protocol.json')['mean_candidates'][f'g{g}_n{n}']))];batch(0,tasks,mean_task,lambda t:mean_folder(t)/'complete.json',args.workers)
    elif args.command=='search':batch(1,[(g,n) for g in range(3) for n in [500,2000,8000]],development_group,lambda t:RUN/'search'/f'g{t[0]}_n{t[1]}/complete.json',min(9,args.workers))
    elif args.command=='freeze':freeze()
    elif args.command=='pilot':
        tasks=pilot_tasks();batch(2,tasks,fit_case,lambda t:model_folder(t)/'complete.json',args.workers);verify_reference();batch(3,tasks,diagnose,lambda t:diag_folder(t)/'metrics.json',args.workers)
        batch(4,[(*t,20*t[1]) for t in tasks],downstream,lambda t:RUN/'cells'/f'{key(*t[:3])}_m{t[3]}.json',min(6,args.workers))
    elif args.command=='gate':gate()
    elif args.command=='full':
        require_pilot_pass();raise RuntimeError('Pilot passed. Full execution must use the reviewed full-run entry point, which is not enabled by this pilot launcher.')
    else:
        import subprocess
        for step in ['prepare','means','search','freeze','pilot','gate']:
            RUN.mkdir(parents=True,exist_ok=True)
            with (RUN/(step+'.log')).open('a',encoding='utf-8') as stream:
                result=subprocess.run([sys.executable,'-u','-m','Simulations.current_results.conditional_mean_repair',step,'--workers',str(args.workers)],stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'{step} failed; see {RUN/(step+".log")}')
            print('Completed '+step,flush=True)
        print('Pilot stages finished. Inspect pilot_gate.json before any full run.',flush=True)


if __name__=='__main__':
    from Simulations.current_results.conditional_mean_repair import main as canonical_main
    canonical_main()
