"""Freeze development-only model choices before any revised coefficient run."""
import json
import time
from .tune import RUN,ROOT,CONFIGS,sha,summarize
from .pipeline import SIM,NHANES,NN,SPLINE
from Simulations.nhanes_design.context import atomic_json
from Simulations.real_data.observed_memorization_w1 import write_csv

POLICY={
    'user_priority':'User explicitly prioritized reducing copying while accepting a modest denoising-MSE cost.',
    'maximum_relative_validation_mse_increase':.10,
    'fit_quality':'Eligible validation MSE <=1.10 times the smallest mean validation MSE. The10% limit is a stated practical interpretation of modest cost, not a published acceptable gap.',
    'copying_preference':'Within the MSE limit, prefer candidates with nonnegative mean C_T when any exist. Among that direction-preferred set (or all MSE-eligible fits if none are nonnegative), find the smallest abs(mean C_T), then retain scores within one across-split SE of that reference magnitude. This avoids rewarding increasingly positive underfitting scores or chasing tiny score differences.',
    'distribution_quality':'Among copying-comparable fits, find the best validation MSE and retain fits within one across-split SE of it. Choose smallest mean validation W1; ties favor validation MSE, earlier stopping, then candidate index.',
    'meaning':'This is an explicitly specified tuning heuristic following the stated user priority. The zero sign preference is directional model selection, not a hypothesis-test threshold or published-method pass. One-SE allowances express development variability, not formal confidence intervals because reserve splits overlap. C_T retains its published definition. No guarantee of no copying or memorization percentage is inferred.',
    'reporting':'Report all development curves and whether residual copying-direction scores remain. Do not relabel any candidate as a published-method pass.'}


def main():
    policy=RUN/'selection_policy.json'
    if policy.exists():assert json.loads(policy.read_text())==POLICY
    else:atomic_json(policy,POLICY)
    rows=summarize()
    expected=4*sum(len(c.get('checkpoints',[500,1000,2000,4000,8000,12000,20000])) for c in CONFIGS)
    assert len(rows)==expected,(len(rows),expected)
    assert len(list((RUN/'development').glob('*/complete.json')))==12*len(CONFIGS)
    selections={};frontier=[]
    for o in range(2):
        for n in [500,2000]:
            group=[r for r in rows if (r['outcome'],r['n'])==(o,n)]
            best=min(group,key=lambda r:(r['validation_mse'],r['updates'],r['candidate']))
            loss_limit=best['validation_mse']*(1+POLICY['maximum_relative_validation_mse_increase'])
            eligible=[r for r in group if r['validation_mse']<=loss_limit]
            positive=[r for r in eligible if r['ct_mean']>=0]
            direction=positive if positive else eligible
            bc=min(direction,key=lambda r:abs(r['ct_mean']))
            ct_limit=abs(bc['ct_mean'])+bc['ct_mean_split_se']
            comparable=[r for r in direction if abs(r['ct_mean'])<=ct_limit]
            bm=min(comparable,key=lambda r:r['validation_mse'])
            final=[r for r in comparable if r['validation_mse']<=bm['validation_mse']+bm['validation_mse_split_se']]
            chosen=min(final,key=lambda r:(r['validation_w1'],r['validation_mse'],r['updates'],r['candidate']))
            selections[f'o{o}_n{n}']=dict(candidate=chosen['candidate'],updates=chosen['updates'],config=CONFIGS[chosen['candidate']],
                                          development_metrics=chosen,best_validation_mse=best['validation_mse'],mse_eligibility_limit=loss_limit,
                                          actual_relative_validation_mse_cost_percent=100*(chosen['validation_mse']/best['validation_mse']-1),
                                          directional_preference_available=bool(positive),copying_comparable_abs_ct_limit=ct_limit,
                                          mse_eligible_candidates=len(eligible),joint_quality_eligible_candidates=len(final))
            for r in group:
                frontier.append(dict(r,mse_eligible=r in eligible,direction_preferred=r in direction,copying_comparable=r in comparable,joint_quality_eligible=r in final,selected=r is chosen))
    write_csv(RUN/'development_selection_options.csv',frontier)
    sources=list(ROOT.glob('*.py'))+[NHANES/'selection/observed_0.json',NHANES/'selection/observed_1.json',
              NN/'selections_frozen.json',SPLINE/'selections_frozen.json',SIM/'nhanes_design/models.py',
              SIM/'nn_frozen_extension/run.py',SIM/'spline_frozen_extension/model.py',SIM/'nn_component_tuning/model.py',
              SIM/'real_data/published_copying.py',SIM/'real_data/ddpm_memorization.py',SIM/'real_data/recording_precision_lookup.py',SIM/'real_data/observed_memorization_w1.py',
              RUN/'protocol.json',RUN/'selection_policy.json',RUN/'development_summary.csv']
    record=dict(groups=selections,policy=POLICY,frozen_unix=time.time(),source_sha256={str(p.resolve()):sha(p) for p in sources},
                reporting_holdout_used=False,coefficient_results_used=False,development_fits=12*len(CONFIGS))
    dest=RUN/'selections_frozen.json'
    assert not dest.exists(),'Frozen selections already exist; do not silently replace them'
    atomic_json(dest,record)
    for key,r in selections.items():print(json.dumps(dict(group=key,updates=r['updates'],config=r['config'],metrics=r['development_metrics'])),flush=True)


if __name__=='__main__':main()
