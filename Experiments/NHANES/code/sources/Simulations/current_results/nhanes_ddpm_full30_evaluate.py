"""NHANES analyses and staged exports; importing this module starts no work."""
import json
import math
from pathlib import Path
import time
import numpy as np
import ot
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from . import nhanes_ddpm_full30 as p
from . import conditional_diffusion_common as c
from Simulations.real_data.observed_memorization_w1 import exact_w1,cost_matrix
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,PROFILES


def physical_values(values,outcome,z_only=False):
    if z_only:values=np.column_stack((np.zeros((len(values),3)),values))
    return physical(values,'nhanes',outcome)


def diagnostics(case,train,test,other,q,release,anchor,z_only=False):
    g,n,r=case;outcome=p.OUTCOMES[g];w=[]
    for sampling in anchor['w1_sampling']:
        a,b,z=[x[ix] for x,ix in zip([train,test,q],sampling['indices'])]
        if z_only:
            mass=np.full(500,1/500);w.append([float(ot.emd2(mass,mass,cdist(a,z),numThreads=1)),float(ot.emd2(mass,mass,cdist(b,z),numThreads=1))])
        else:w.append([exact_w1(a,z,'nhanes'),exact_w1(b,z,'nhanes')])
    location=train.mean(0);scale=np.maximum(train.std(0),1e-8)
    a,b,z,control=[(x-location)/scale for x in [train,test,q,other]]
    km,tl,pl,_=partition(a,b,anchor['partition_seed']);ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(z,10)]
    rng=np.random.default_rng(c.seed(2026112391,g,n,r,int(z_only)));null=[]
    for _ in range(20):
        block=control[rng.integers(len(control),size=2000)];null.append(reference_score(a,b,block,tl,pl,km.predict(block))['ct'])
    tp,qp,hp,rp=[physical_values(x,outcome,z_only) for x in [train,q,np.vstack((test,other)),release]]
    counts={name:dict(generated=int(interval_mask(tp,qp,'nhanes',outcome,factor).sum()),heldout=int(interval_mask(tp,hp,'nhanes',outcome,factor).sum())) for name,factor in PROFILES.items()}
    tw,vw=np.mean(w,0);result=dict(train_w1=float(tw),test_w1=float(vw),w1_gap_percent=float(100*(vw/tw-1)),ct=float(np.mean(ct)),ct_draws=ct,
        real_control_ct_draws=null,ct_control_lower5=float(np.quantile(null,.05)),ct_control_upper95=float(np.quantile(null,.95)),
        tolerance_matches=counts['primary']['generated'],heldout_matches=counts['primary']['heldout'],generated_records=len(q),heldout_records=len(hp),
        tolerance_sensitivity=counts,actual_release_matches=int(interval_mask(tp,rp,'nhanes',outcome).sum()),actual_release_records=len(release))
    if r==2:
        ix=anchor['w1_sampling'][0]['indices'];aa,bb,zz=[x[j] for x,j in zip([train,test,q],ix)]
        for actual,truth in zip(w[0],[aa,bb]):
            cost=cdist(truth,zz) if z_only else cost_matrix(truth,zz,'nhanes');ii,jj=linear_sum_assignment(cost)
            np.testing.assert_allclose(cost[ii,jj].mean(),actual,rtol=1e-11,atol=1e-12)
    return result


def support(values,outcome):
    x=physical_values(values,outcome)
    return dict(BMI_outside_cohort_fraction=float(np.mean((x[:,0]<18.5)|(x[:,0]>=35))),
        nonpositive_waist_fraction=float(np.mean(x[:,1]<=0)),nonpositive_outcome_fraction=float(np.mean(x[:,2]<=0)))


def analyze_case(case):
    p.require_started();g,n,r=case;k=p.key(*case);out=p.RUN/'analysis'/f'{k}.json';out.parent.mkdir(exist_ok=True)
    if out.exists():return c.read(out)
    import joblib
    from Simulations.nhanes_design.models import oof_means,coefficient
    verify_reference();started=time.time();train,test,other=c.data(*case);spec=c.read(p.RUN/'analysis_manifest.json')[k]
    path=p.RUN/'models'/k/'draws.npz';arrays=np.load(path);q,release=arrays['generated'],arrays['release'];z=np.load(p.RUN/'Z'/p.zkey(n,r)/f'draws_g{g}.npz')
    if q.shape!=(20000,21) or release.shape!=(20*n,21):raise ValueError('Unexpected NHANES release dimensions.')
    np.testing.assert_array_equal(q[:,3:],z['diagnostic']);np.testing.assert_array_equal(release[:,3:],z['release'])
    selected=c.read(c.SIM/'nhanes_design/run_v1/selection'/f'observed_{g-1}.json')
    prediction=oof_means(release,selected['means'],spec['analysis_seed'])[0]
    beta,gram=coefficient(release,None,spec['analysis_seed'],prediction=prediction)
    residual=release[:,:3]-prediction;replay=np.linalg.lstsq(residual[:,:2],residual[:,2],rcond=None)[0]
    np.testing.assert_allclose(beta,replay,rtol=1e-10,atol=1e-12)
    np.savez_compressed(out.with_suffix('.npz'),matrix=release,predictions=prediction)
    anchor=c.read(p.REFERENCE/'diagnostics/joint_ddpm'/f'{k}.json');rd=diagnostics(case,train,test,other,q,release,anchor)
    zd=diagnostics(case,train[:,3:],test[:,3:],other[:,3:],q[:,3:],release[:,3:],anchor,True)
    model=c.read(p.RUN/'models'/k/'complete.json');zmodel=c.read(p.RUN/'Z'/p.zkey(n,r)/'complete.json')
    for d,native in [(rd,model['native']),(zd,zmodel['native'])]:
        d['train_mse']=native['train_mse'];d['test_mse']=native['test_mse'];d['mse_gap_percent']=100*(d['test_mse']/d['train_mse']-1)
    target=np.array(spec['target_beta']);record=dict(g=g,dataset='nhanes',outcome=g-1,outcome_name=p.OUTCOMES[g],n=n,replication=r,m=20*n,method='conditional',
        estimate=beta.tolist(),target_beta=target.tolist(),mean_squared_coordinate_error=float(np.mean((beta-target)**2)),squared_coordinate_errors=((beta-target)**2).tolist(),
        release_seed=spec['release_seed'],analysis_seed=spec['analysis_seed'],gram=gram,response_diagnostics=rd,Z_diagnostics=zd,raw_conditional_mean=model['raw_conditional_mean'],
        physical_support=support(q,p.OUTCOMES[g]),physical_release_support=support(release,p.OUTCOMES[g]),selection_sha256=c.sha(p.RUN/'selections_frozen.json'),
        response_model_sha256=model['model_sha256'],Z_model_sha256=zmodel['model_sha256'],samples_sha256=c.sha(out.with_suffix('.npz')),explicitly_reused_pilot=False,seconds=time.time()-started)
    c.atomic(out,record);return record


def diagnostic_tex(rows,z_only=False):
    label='tab:nhanes-z-ddpm-diagnostics' if z_only else 'tab:memorization-observed-nhanes'
    text=[r'\begin{table}[!h]',r'\centering\small',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{|lr|rr|rr|r|r|}',r'\hline',
        r'Outcome & $n$ & \multicolumn{2}{c|}{Denoising MSE} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Approximate matches\\',
        r' & & Train & Test & Train & Test & & \\',r'\hline']
    for row in rows:
        text.append(' & '.join([row['outcome'].upper(),str(row['n']),*[f'{row[k]:.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']],f"{row['ct']:.3f}",f"${row['tolerance_matches']}/600{{,}}000$"])+r'\\')
    caption=r'NHANES marginal-$Z$ DDPM diagnostics. HDL and SBP share each fitted marginal model; the two rows use their original separate generated-sample streams.' if z_only else r'NHANES Remedy~1 diagnostics for the original boosted-mean residual conditional DDPM, using the same method as Housing.'
    caption+=r' Each row averages 30 fitted models at $m=20n$. MSE predicts injected Gaussian noise over 200 diffusion steps and two draws; it is not conditional-mean prediction MSE. Matched $W_1$ uses three comparisons of 500 generated records with 500 training or held-out records per fit. $C_T$ uses the pinned published implementation: negative values indicate excess training closeness, and positive values can indicate underfitting in the selected geometry. Counts pool 600,000 diagnostic draws. All replicates, including diagnostic exceptions, remain included.'
    if z_only:caption+=r' Matches in this table concern $Z$ only; compare their rates with independent real-control overlap in the CSV rather than interpreting them as complete-record copies.'
    text += [r'\hline',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}']
    return '\n'.join(text)+'\n'


def combined_diagnostic_tex(baseline,response):
    first=diagnostic_tex(baseline);second=diagnostic_tex(response)
    prefix=first[:first.index(r'\hline')]+r'\hline'+'\n'
    def rows(text):
        return '\n'.join(line for line in text.splitlines() if any(line.startswith(x+' &') for x in ['HDL','SBP']))
    header=r'Outcome & $n$ & \multicolumn{2}{c|}{Denoising MSE} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Approximate matches\\'+'\n'+r' & & Train & Test & Train & Test & & \\'+'\n'+r'\hline'+'\n'
    body=prefix+r'\multicolumn{8}{|c|}{Joint DDPM}\\'+'\n'+r'\hline'+'\n'+header+rows(first)+'\n'+r'\hline'+'\n'
    body+=r'\multicolumn{8}{|c|}{Remedy 1: boosted residual conditional DDPM}\\'+'\n'+r'\hline'+'\n'+header+rows(second)+'\n'+r'\hline'+'\n'+r'\end{tabular}'+'\n'
    body+=r'\caption{NHANES denoising and distribution/copying diagnostics over 30 fitted models per outcome and training size. Both MSE pairs predict injected noise; the joint model noises all 21 coordinates, while the conditional model noises the three OOF response residuals given clean real $Z$. Test residuals use full-training fitted means. $W_1$ uses the same three matched 500-record selections per pair. $C_T$ is the published statistic; high positive values can reflect underfitting and are not labeled better fit. Approximate-match counts pool 600,000 complete generated records per row. Raw conditional-mean prediction MSE is reported separately and descriptively.}'+'\n'
    return body+r'\label{tab:memorization-observed-nhanes}'+'\n'+r'\end{table}'+'\n'


def export():
    """Write staged reports only; do not replace active Housing/NHANES result files."""
    p.require_started()
    from .report import csv_rows,write_csv,statistics,main as main_tables
    records=[c.read(p.RUN/'analysis'/f'{p.key(*case)}.json') for case in p.CASES];assert len(records)==180
    protocol=c.read(p.RUN/'protocol.json')
    for name in ['source_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==value for path,value in protocol[name].items()),name
    tables=p.RUN/'tables';tables.mkdir(exist_ok=True);summary=[];diag=[];zdiag=[];baseline_diag=[];comparison=[]
    before=csv_rows(p.RUN/'before/coefficient_raw.csv');baseline_override=c.read(Path(c.read(p.RUN/'before/current_remedy1_manifest.json')['result_overrides']))
    for g in [1,2]:
        for n in [500,2000,8000]:
            rr=[x for x in records if x['g']==g and x['n']==n];assert len(rr)==30 and {x['replication'] for x in rr}==set(range(30))
            errors=[x['mean_squared_coordinate_error'] for x in rr];rms,mcse=statistics(errors)
            summary.append(dict(outcome=p.OUTCOMES[g],n=n,m=20*n,replications=30,MSE=float(math.fsum(errors)/30),MSE_MCSE=float(np.std(errors,ddof=1)/np.sqrt(30)),RMS=rms,RMS_MCSE=mcse))
            for arm in ['ordinary','conditional','calibrated','constrained_spline','constrained_nn']:
                if arm=='conditional':q=errors
                else:
                    old=[x for x in before if x['dataset']=='nhanes' and int(x['outcome'])==g-1 and int(x['n'])==n and x['method']==arm]
                    assert len(old)==30;q=[float(x['mean_squared_coordinate_error']) for x in old]
                rms,mcse=statistics(q);comparison.append(dict(outcome=p.OUTCOMES[g],n=n,arm=arm,replications=30,MSE=float(math.fsum(q)/30),MSE_MCSE=float(np.std(q,ddof=1)/np.sqrt(30)),RMS=rms,RMS_MCSE=mcse))
            base=[c.read(p.REFERENCE/'diagnostics/joint_ddpm'/f'{p.key(g,n,r)}.json') for r in range(30)]
            row=dict(outcome=p.OUTCOMES[g],n=n,models=30)
            for name in ['train_mse','test_mse','train_w1','test_w1','ct']:row[name]=float(np.mean([x[name] for x in base]))
            row['tolerance_matches']=sum(x['tolerance_matches'] for x in base);baseline_diag.append(row)
            for kind,target in [('response_diagnostics',diag),('Z_diagnostics',zdiag)]:
                row=dict(outcome=p.OUTCOMES[g],n=n,models=30)
                for name in ['train_mse','test_mse','train_w1','test_w1','ct']:row[name]=float(np.mean([x[kind][name] for x in rr]))
                for name in ['tolerance_matches','generated_records','heldout_matches','heldout_records','actual_release_matches','actual_release_records']:row[name]=sum(x[kind][name] for x in rr)
                row['mse_gap_percent']=100*(row['test_mse']/row['train_mse']-1);row['w1_gap_percent']=100*(row['test_w1']/row['train_w1']-1)
                row['models_W1_gap_above20']=sum(x[kind]['w1_gap_percent']>20 for x in rr)
                target.append(row)
    for row in records:
        g,n,r=row['g'],row['n'],row['replication'];k=p.key(g,n,r);source=p.RUN/'analysis'/f'{k}.json'
        baseline_override[f'nhanes_o{g-1}_n{n}_r{r}_m{20*n}']=dict(estimate=row['estimate'],target_beta=row['target_beta'],source=str(source),sha256=c.sha(source))
        model=c.read(p.RUN/'models'/k/'complete.json');marginal=c.read(p.RUN/'Z'/p.zkey(n,r)/'complete.json')
        assert c.sha(p.RUN/'models'/k/'model.npz')==model['model_sha256']
        assert c.sha(p.RUN/'Z'/p.zkey(n,r)/'model.npz')==marginal['model_sha256']
        arrays=np.load(p.RUN/'models'/k/'draws.npz');z=np.load(p.RUN/'Z'/p.zkey(n,r)/f'draws_g{g}.npz')
        np.testing.assert_array_equal(arrays['release'][:,3:],z['release']);np.testing.assert_array_equal(arrays['generated'][:,3:],z['diagnostic'])
    c.atomic(p.RUN/'result_overrides.json',baseline_override);main_tables(output_directory=tables,conditional_override_path=p.RUN/'result_overrides.json')
    untouched=lambda x:not (x['dataset']=='nhanes' and x['method']=='conditional')
    assert [x for x in csv_rows(tables/'coefficient_raw.csv') if untouched(x)]==[x for x in before if untouched(x)]
    write_csv(tables/'nhanes_coefficient_summary.csv',summary);write_csv(tables/'nhanes_coefficient_comparison.csv',comparison)
    write_csv(tables/'nhanes_residual_diagnostics_summary.csv',diag);write_csv(tables/'nhanes_z_diagnostics_summary.csv',zdiag)
    (tables/'nhanes_residual_diagnostics.tex').write_text(diagnostic_tex(diag),encoding='utf-8');(tables/'nhanes_z_diagnostics.tex').write_text(diagnostic_tex(zdiag,True).replace(r'$m=20n$',r'the original marginal generator'),encoding='utf-8')
    (tables/'memorization_nhanes_combined.tex').write_text(combined_diagnostic_tex(baseline_diag,diag),encoding='utf-8')
    flat=[]
    for x in records:
        row={k:x[k] for k in ['g','outcome_name','n','replication','m','mean_squared_coordinate_error']}
        row['estimate']=json.dumps(x['estimate']);row['target_beta']=json.dumps(x['target_beta'])
        for prefix,name in [('response','response_diagnostics'),('Z','Z_diagnostics')]:
            for k,v in x[name].items():
                if not isinstance(v,(list,dict)):row[prefix+'_'+k]=v
        for k,v in x['physical_support'].items():row[k]=v
        row['raw_mean_train_mse']=x['raw_conditional_mean']['train_mse'];row['raw_mean_test_mse']=x['raw_conditional_mean']['test_mse'];flat.append(row)
    write_csv(tables/'nhanes_diagnostic_models.csv',flat)
    c.atomic(p.RUN/'summary.json',dict(coefficients=summary,response_diagnostics=diag,Z_diagnostics=zdiag))
    c.atomic(p.RUN/'verification.json',dict(passed=True,response_cases=180,shared_Z_models=90,replications_per_outcome_per_n=30,
        original_Housing_model_class_used=True,all_generated_Z_arrays_verified=True,coefficient_independent_lstsq_replays=True,Housing_and_other_methods_unchanged=True,
        CT_not_interpreted_as_higher_is_better=True,current_results_not_modified=True,completed_unix=time.time()))
    c.atomic(p.RUN/'complete.json',dict(completed=True,response_cases=180,replications_per_outcome_per_n=30,staged_exports=True,promoted=False,completed_unix=time.time()))
