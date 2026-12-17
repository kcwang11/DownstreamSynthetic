"""Audit the frozen conditional repair and replace only its affected results."""
import difflib
import hashlib
import html
import json
import shutil
import subprocess
import time
import zipfile
import joblib
import numpy as np
from . import conditional_structure_pipeline as run
from . import conditional_structure_finish as finish
from .report import csv_rows,write_csv,statistics,table
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.recording_precision_lookup import physical,interval_mask
from Simulations.real_data.observed_memorization_w1 import cost_matrix
from scipy.optimize import linear_sum_assignment

TABLES=run.ROOT/'run_v1/tables'


def audit():
    frozen=run.read(run.RUN/'selections_frozen.json');assert frozen['selection_before_final_coefficients'];assert frozen['protocol_sha256']==run.sha(run.RUN/'protocol.json')
    for p,s in frozen['implementation_sha256'].items():assert run.sha(p)==s,p
    protocol=run.read(run.RUN/'protocol.json')
    for section in ['development_sources','sources']:
        for p,s in protocol[section].items():assert run.sha(p)==s,p
    for p,s in frozen['source_sha256'].items():assert run.sha(p)==s,p
    before=csv_rows(run.RUN/'before/coefficient_raw.csv');assert run.sha(run.RUN/'before/coefficient_raw.csv')==protocol['protected_main_nonR1_source_sha256']
    from Simulations.real_data.data import load_california_housing_split
    full_housing=load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
    rows=csv_rows(run.RUN/'before/main_results.csv');raw=[dict(x) for x in before];overrides={};checks=[];changes=[]
    for g,n,r in run.case_tasks():
        t=g,n,r;train,test,other=run.data(*t);m=20*n;record=run.read(run.RUN/'cells'/f'{run.key(*t)}_m{m}.json');model=run.read(finish.folder(t)/'complete.json')
        assert model['selection_sha256']==record['selection_sha256']==run.sha(run.RUN/'selections_frozen.json')
        assert model['response_sha256']==run.sha(finish.folder(t)/'response.joblib');assert model['marginal_sha256']==run.sha(finish.folder(t)/'marginal.npz')
        assert model['marginal_source_sha256']==run.sha(model['marginal_source'])
        assert model['training_sha256']==finish.legacy.fingerprint(train) and len(train)==n
        previous_fit=run.read(run.old.RUN/'models'/run.key(*t)/'complete.json')
        assert previous_fit['training_sha256']==model['training_sha256']
        assert previous_fit['model_sha256']==model['marginal_source_sha256']
        if not g:
            report=next(x for x in protocol['reporting_records'] if (x['g'],x['n'],x['replication'])==t)
            np.testing.assert_array_equal(train,full_housing[report['training_indices']])
            np.testing.assert_array_equal(np.concatenate((test,other)),full_housing[report['indices']])
            assert not set(report['indices'])&set(report['training_indices'])
            assert not set(report['indices'])&set(protocol['housing_development_indices'])
        oldrecord=run.read(run.old.RUN/'cells'/f'{run.key(*t)}_m{m}.json')
        for field in ['release_seed','analysis_seed','target_beta']:assert record[field]==oldrecord[field],field
        with np.load(run.RUN/'cells'/f'{run.key(*t)}_m{m}.npz') as d:
            matrix,pred=d['matrix'],d['predictions'];assert len(matrix)==m;resid=matrix[:,:pred.shape[1]]-pred
            beta=np.linalg.lstsq(resid[:,:-1],resid[:,-1],rcond=None)[0];np.testing.assert_allclose(beta,record['estimate'],atol=1e-11,rtol=0)
            assert finish.legacy.fingerprint(matrix)==record['release_sha256']
            np.testing.assert_allclose(np.mean((beta-record['target_beta'])**2),record['mean_squared_coordinate_error'],rtol=1e-10,atol=1e-15)
        assert record['samples_sha256']==run.sha(run.RUN/'cells'/f'{run.key(*t)}_m{m}.npz')
        dataset,outcome=run.GROUPS[g];o=0 if not g else g-1
        row=next(x for x in raw if (x['dataset'],int(x['outcome']),int(x['n']),int(x['replication']),x['method'])==(dataset,o,n,r,'conditional'))
        np.testing.assert_array_equal(json.loads(row['target']),record['target_beta'])
        row['estimate']=json.dumps(record['estimate']);row['mean_squared_coordinate_error']=str(record['mean_squared_coordinate_error']);row['reused']='False'
        overrides[f'{dataset}_o{o}_n{n}_r{r}_m{m}']=dict(estimate=record['estimate'],target_beta=record['target_beta'],source=str(run.RUN/'cells'/f'{run.key(*t)}_m{m}.json'),sha256=run.sha(run.RUN/'cells'/f'{run.key(*t)}_m{m}.json'))
        paired=[]
        for family in ['conditional','ddpm']:
            d=run.read(finish.diagnostic_folder(t,family)/'metrics.json');assert d['training_sha256']==model['training_sha256'];assert d['test_sha256']==finish.legacy.fingerprint(np.concatenate((test,other)))
            assert d['samples_sha256']==run.sha(d['samples_source']);paired.append(d)
        assert paired[0]['partition_seed']==paired[1]['partition_seed']
        assert [x['indices'] for x in paired[0]['w1_sampling']]==[x['indices'] for x in paired[1]['w1_sampling']]
        if r==0:
            with np.load(paired[0]['samples_source']) as d:
                q=d['generated'];response=joblib.load(finish.folder(t)/'response.joblib')
                for prefix,x in [('train',train),('test',np.concatenate((test,other)))]:
                    score=response.score(x)
                    for field in ['mse','nll']:np.testing.assert_array_equal(score[field],d[prefix+'_'+field])
                np.testing.assert_array_equal(joblib.load(finish.folder(t)/'conditional.joblib').generate(20000,paired[0]['generation_seed']),q)
                assert int(interval_mask(physical(train,dataset,outcome),physical(q,dataset,outcome),dataset,outcome).sum())==paired[0]['tolerance_matches']
                for w in paired[0]['w1_sampling']:
                    a,b,c=map(np.asarray,w['indices'])
                    for field,x in [('train_w1',train[a]),('test_w1',test[b])]:
                        costs=cost_matrix(x,q[c],dataset);ii,jj=linear_sum_assignment(costs);np.testing.assert_allclose(costs[ii,jj].mean(),w[field],atol=1e-12)
                loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.);a,b,c=[(x-loc)/sd for x in [train,test,q]]
                km,tl,pl,_=partition(a,b,paired[0]['partition_seed']);ct=[reference_score(a,b,x,tl,pl,km.predict(x))['ct'] for x in np.split(c,10)]
                np.testing.assert_array_equal(ct,paired[0]['ct_draws']);copy=a[np.arange(2000)%len(a)]
                control=reference_score(a,b,copy,tl,pl,km.predict(copy))['ct'];assert control < -5
                assert interval_mask(physical(train,dataset,outcome),physical(train[:100],dataset,outcome),dataset,outcome).all()
            checks.append(dict(g=g,n=n,sampler_replay=True,coefficient_reconstruction=True,assignment_W1=True,authors_CT_replay=True,known_copy_CT=control,known_tolerance_copies=100))
    for row in rows:
        rr=[x for x in raw if (x['dataset'],x['outcome'],x['n'],x['method'])==(row['dataset'],row['outcome'],row['n'],'conditional')]
        rms,se=statistics([float(x['mean_squared_coordinate_error']) for x in rr]);changes.append(dict(dataset=row['dataset'],outcome=row['outcome'],n=row['n'],old=row['conditional_rms_difference'],old_se=row['conditional_mcse'],new=rms,new_se=se))
        row['conditional_rms_difference']=rms;row['conditional_mcse']=se
    assert [x for x in raw if x['method']!='conditional']==[x for x in before if x['method']!='conditional']
    write_csv(TABLES/'coefficient_raw.csv',raw);write_csv(TABLES/'main_results.csv',rows);write_csv(run.RUN/'remedy1_table_changes.csv',changes)
    for dataset in ['housing','nhanes']:
        typed=[{k:(int(v) if k in ['n','outcome'] else float(v) if k not in ['dataset'] else v) for k,v in x.items()} for x in rows if x['dataset']==dataset]
        (TABLES/f'{dataset}_observed.tex').write_text(table(dataset,typed),encoding='utf-8')
    run.atomic(run.RUN/'result_overrides.json',overrides)
    value=dict(models=270,downstream_cells=270,m20n_only=True,nonR1_records_unchanged=1080,selection_before_coefficients=True,paired_references=True,
        implementation_checks=run.read(run.RUN/'implementation_checks.json'),independent_cases=checks,authors_commit=verify_reference()['commit'])
    run.atomic(run.RUN/'audit.json',value);return rows


def summarize(family):
    records=[run.read(finish.diagnostic_folder(t,family)/'metrics.json') for t in run.case_tasks()];summary=[]
    fields=['dataset','outcome','n','replication','train_mse','test_mse','relative_mse_gap_percent','train_w1','test_w1','ct_mean','tolerance_matches','generated_records_searched','heldout_tolerance_matches','heldout_records_searched','generated_training_z_fraction']
    write_csv(TABLES/('conditional_memorization_models.csv' if family=='conditional' else 'memorization_models.csv'),[{k:x[k] for k in fields} for x in records])
    for g,n in [(g,n) for g in range(3) for n in [500,2000,8000]]:
        rr=[x for x in records if x['g']==g and x['n']==n];row=dict(dataset=run.GROUPS[g][0],outcome=run.GROUPS[g][1],n=n,models=30)
        for f in ['train_mse','test_mse','relative_mse_gap_percent','train_w1','test_w1','ct_mean','generated_training_z_fraction']+(['train_nll','test_nll','nll_gap','train_y_mse','test_y_mse','test_energy'] if family=='conditional' else []):row[f]=float(np.mean([x[f] for x in rr]))
        for f in ['tolerance_matches','generated_records_searched','heldout_tolerance_matches','heldout_records_searched']:row[f]=sum(x[f] for x in rr)
        summary.append(row)
    write_csv(TABLES/('conditional_memorization_summary.csv' if family=='conditional' else 'memorization_summary.csv'),summary)
    return summary


def diagnostics_table(sections,label,caption):
    lines=[r'\begin{table}[!h]',r'\centering\small',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{|r|rr|rr|r|r|}',r'\hline']
    for title,rows,loss in sections:
        lines += [r'\multicolumn{7}{|c|}{'+title+r'}\\',r'\hline',r'$n$ & \multicolumn{2}{c|}{'+loss+r'} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Tolerance matches\\',r'\cline{2-5}',r' & Training & Test & Training & Test & & \\',r'\hline']
        for x in rows:
            if x['n']==500:lines += [r'\multicolumn{7}{|c|}{'+('California Housing' if x['dataset']=='housing' else 'NHANES: '+('HDL cholesterol' if x['outcome']=='hdl' else 'Systolic blood pressure'))+r'}\\',r'\hline']
            lines.append(' & '.join([str(x['n'])]+[f'{x[k]:.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']]+[f'{x["ct_mean"]:.3f}',f'${x["tolerance_matches"]}/600'+r'{,}000$'])+r'\\')
            if x['n']==8000:lines.append(r'\hline')
    lines += [r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'];return '\n'.join(lines)+'\n'


def settings_table():
    lines=[r'\begin{table}[!h]',r'\centering\small',r'\begin{tabular}{|l|r|l|rrr|}',r'\hline',r'Dataset & $n$ & Residual law & Trees & Leaves & Min. leaf\\',r'\hline']
    for g in range(3):
        for n in [500,2000,8000]:
            c=run.read(run.RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}'];spec=c['choice']['spec'];m=c['mean_config']
            lines.append(' & '.join([['Housing','NHANES HDL','NHANES SBP'][g],str(n),{'gaussian':'Gaussian AR','gmm':'3-component GMM AR','mdn':'Residual MDN AR'}[spec['family']],str(m['max_iter']),str(m['max_leaf_nodes']),str(m['min_samples_leaf'])])+r'\\')
    lines += [r'\hline',r'\end{tabular}',r'\caption{Frozen conditional response settings. Trees is the maximum number of boosting iterations; early stopping is disabled. Residuals for density fitting use five-fold out-of-fold mean predictions. The fitted autoregressive distribution of $Z$ is retained from the preceding run. Full density-network settings and development scores are saved with the frozen selections.}',r'\label{tab:autoregressive-settings}',r'\end{table}'];return '\n'.join(lines)+'\n'


def supplementary():
    selected=[]
    for g in range(3):
        for n in [500,2000,8000]:
            value=run.read(run.RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}'];c=value['choice'];s=c['spec'];d=s.get('neural',{});m=value['mean_config']
            selected.append(dict(dataset=run.GROUPS[g][0],outcome=run.GROUPS[g][1],n=n,family=s['family'],components=s['components'],updates=s['updates'],
                width=d.get('width',0),dropout=d.get('dropout',0),minimum_scale=d.get('minimum_scale',0),weight_decay=d.get('weight_decay',0),learning_rate=d.get('lr',0),horizon=d.get('horizon',0),
                mean_max_iter=m['max_iter'],mean_learning_rate=m['learning_rate'],mean_leaves=m['max_leaf_nodes'],mean_min_leaf=m['min_samples_leaf'],mean_l2=m['l2_regularization'],
                validation_y_mse=c['validation_y_mse'],validation_energy=c['validation_energy'],validation_nll=c['validation_nll'],development_CT=c['ct_mean'],real_null_CT_floor=c['null_ct_floor'],copying_control_comparable=value['copying_control_comparable']))
    write_csv(TABLES/'conditional_structure_settings.csv',selected)
    rows=csv_rows(TABLES/'conditional_memorization_summary.csv')
    parts=[r'\begin{table}[!h]',r'\centering\small',r'\begin{tabular}{|l|r|rr|rr|r|}',r'\hline',r'Dataset & $n$ & \multicolumn{2}{c|}{Outcome MSE} & \multicolumn{2}{c|}{Response NLL} & Energy\\',r' & & Training & Test & Training & Test & Test\\',r'\hline']
    for row in rows:
        name='Housing' if row['dataset']=='housing' else 'NHANES '+row['outcome'].upper()
        parts.append(' & '.join([name,row['n']]+[f'{float(row[k]):.4f}' for k in ['train_y_mse','test_y_mse','train_nll','test_nll','test_energy']])+r'\\')
    parts += [r'\hline',r'\end{tabular}',r'\caption{Conditional response validation. Outcome MSE evaluates the fitted mean of $Y$ given observed $X$ and $Z$, with prediction errors divided before squaring by the real-training standard deviation of $Y$. Response NLL averages raw-coordinate conditional density losses over response factors. Energy evaluates joint response draws conditional on observed reporting covariates, standardized by real-training response standard deviations. Smaller scores indicate better predictions or distributions. None is a coefficient-calibration objective.}',r'\label{tab:conditional-structure-validation}',r'\end{table}']
    (TABLES/'conditional_structure_validation.tex').write_text('\n'.join(parts)+'\n',encoding='utf-8')
    parts=[r'\begin{table}[!h]',r'\centering\small',r'\begin{tabular}{|l|r|rr|r|}',r'\hline',r'Dataset & $n$ & Training NLL & Test NLL & Test $-$ training\\',r'\hline']
    for row in rows:
        name='Housing' if row['dataset']=='housing' else 'NHANES '+row['outcome'].upper()
        parts.append(' & '.join([name,row['n']]+[f'{float(row[k]):.4f}' for k in ['train_nll','test_nll','nll_gap']])+r'\\')
    parts += [r'\hline',r'\end{tabular}',r'\caption{Conditional response negative log likelihood in the original experiment coordinates, averaged over response factors and 30 fitted models. Observed preceding residuals are used, and target-scale Jacobians are included.}',r'\label{tab:conditional-nll-observed}',r'\end{table}']
    (TABLES/'conditional_nll_observed.tex').write_text('\n'.join(parts)+'\n',encoding='utf-8')


def export_sections():
    text=(run.SIM.parent/'current_working_draft.tex').read_text(encoding='utf-8')
    a=text.index(r'\section{Conditional-generator regularization and memorization diagnostics}');b=text.index(r'\section{',a+10)
    (TABLES/'autoregressive_appendix.tex').write_text(text[a:b],encoding='utf-8')
    a=text.index(r'\subsection{Check for overfitting and data memorization}');b=text.index(r'\section{',a+10)
    (TABLES/'memorization_subsection_current.tex').write_text(text[a:b],encoding='utf-8')
    (run.ROOT/'memorization_subsection.tex').write_text(text[a:b],encoding='utf-8')


def entry_points():
    changes=[]
    for path in [run.ROOT/'README.txt',run.SIM.parent/'CURRENT_RESULTS.txt']:
        previous=path.read_text(encoding='utf-8')
        text='''Current observed results: conditional mean and residual autoregression

Housing and NHANES HDL/SBP; n=500,2000,8000; 30 replications; m=20n.
Targets are the paired real-training coefficient estimates. Other remedies
and the GroupSort implementation are retained. Semisynthetic experiments
and constrained ReLU are excluded.

Remedy 1 first draws Z from its fitted autoregressive distribution, then
generates responses using boosted conditional means and a fitted joint
residual autoregression. It never selects an observed conditioning row.
Global Gaussian/GMM residual laws assume residuals independent of Z;
neural residual factors allow dependence on Z and earlier residuals.

Current run: Simulations/current_results/conditional_structure_revision/run_v1
Tables: Simulations/current_results/run_v1/tables/results.html
PDF: Simulations/current_results/run_v1/tables/conditional_structure_tables.pdf
Draft: current_working_draft.tex
Exact writing edits: conditional_structure_revision/run_v1/writing_changes.txt
Numeric changes: conditional_structure_revision/run_v1/remedy1_table_changes.csv
Protocol, selections, per-model records and audit are in the current run.

Main DDPM W1 and non-Remedy-1 coefficient results are unchanged. Diagnostic
references and sampling are paired between generator families. Housing
diagnostic references now exclude the expanded 10000-record development
pool; its unchanged DDPMs are rescored on these references. NHANES retains
its original reporting holdout. Previously examined holdouts are not
claimed to be untouched. Diagnostic MSE tasks differ between families.
No universal acceptable gap or anonymity guarantee is asserted.

Monitor: python -u -m Simulations.current_results.conditional_structure_progress --watch
Resume: python -u -m Simulations.current_results.conditional_structure_pipeline launch --workers 12

Earlier runs and model files remain for provenance; their Remedy 1 results
are superseded by this run. Raw arrays and weights remain in the workspace.
'''
        if previous!=text:
            path.write_text(text,encoding='utf-8');changes.append(dict(file=str(path),old=previous,new=text,reason='Replace superseded raw-response Remedy 1 entry points, mechanism and progress command with the conditional mean and residual repair.'))
    if changes and not (run.RUN/'entry_point_changes.json').exists():run.atomic(run.RUN/'entry_point_changes.json',changes)


def update_draft(rows,conditional,ddpm):
    path=run.SIM.parent/'current_working_draft.tex';before=(run.RUN/'before/current_working_draft.tex').read_text(encoding='utf-8');text=before;changes=[]
    def replace(old,new,reason):
        nonlocal text
        assert old in text,reason
        if old!=new:text=text.replace(old,new);changes.append(dict(old=old,new=new,reason=reason))
    def block(label):
        p=text.index(r'\label{'+label+'}');a=text.rfind(r'\begin{table}',0,p);b=text.index(r'\end{table}',p)+len(r'\end{table}');return text[a:b]
    for name,label in [('housing_observed','tab:housing-observed'),('nhanes_observed','tab:nhanes-observed')]:
        replace(block(label),(TABLES/(name+'.tex')).read_text().rstrip(),'Replace Remedy 1 RMS differences and standard errors. Preserve all other numeric columns, the caption, label and table layout.')
    replace(block('tab:memorization-observed'),(TABLES/'memorization_observed.tex').read_text().rstrip(),'Update paired-reference diagnostic W1 and CT, and Housing reporting denoising MSE. Add a Joint DDPM heading and small table font; replace the caption with the matched-reference and same-record tolerance definitions. Preserve the label.')
    old=r'In Remedy 1, we fit a separate autoregressive generator to the same training sample, learning the distribution of $Z$ and then generating the predictors and outcome conditionally on the preceding generated variables.'
    new=r'In Remedy 1, we retain the fitted autoregressive distribution of $Z$, fit boosted regressions for the conditional means of the predictors and outcome given $Z$, and generate their residuals sequentially from a fitted joint residual distribution.'
    replace(old,new,'Replace the raw-response generator description with the learned-Z, fitted-mean and residual autoregression used in this revision; applies to both applications.')
    opening=r'The joint DDPM supplies releases for the other remedies. Remedy~1 requires a separate fitted distribution that generates covariates before generating the responses conditionally. We fit and select this full autoregressive distribution as follows.'
    newopening=r'The joint DDPM supplies releases for the other remedies. The preceding raw-response autoregression did not preserve the response relationships well enough. We retain its fitted distribution of $Z$ and replace its response factors with fitted conditional means and a joint residual autoregression, selected as described in Appendix~\ref{app:conditional-diagnostics}.'
    # Replace each application-specific generator paragraph block, keeping its subsection heading.
    import re
    pattern=r'(\\subsection\{Conditional generator for Remedy 1\}\s+)(.*?)(?=\\subsection\{)'
    matches=list(re.finditer(pattern,text,flags=re.S))
    for match in reversed(matches):
        oldbody=match.group(2);newbody=newopening+'\n\n'+r'We estimate each response mean given $Z$ using histogram gradient boosting and obtain residuals by five-fold cross-fitting. We compare a zero-mean Gaussian joint residual law, a zero-mean three-component Gaussian mixture, and sequential residual mixture-density networks. The first two assume that the joint residual distribution is independent of $Z$; they preserve the fitted conditional means by construction but do not impose a coefficient target. Neural residual factors can depend on $Z$ and preceding residuals. Sampling first draws a new $Z$ from its fitted distribution, then draws the response residuals in sequence and adds the full-sample fitted conditional means. No observed covariate row is resampled.'+'\n\n'
        replace(oldbody,newbody,'Replace superseded application-specific raw-response factor details with the current conditional mean and joint residual mechanism; delete obsolete settings in this block.')
    a=text.index(r'\section{Conditional-generator regularization and memorization diagnostics}');b=text.index(r'\section{',a+10)
    appendix=r'\section{Conditional-generator regularization and memorization diagnostics}\label{app:conditional-diagnostics}'+'\n\n'
    appendix+=r'The raw-response autoregressive fits gave poor coefficient agreement, and controlled response-model swaps identified the conditional response model as an important source of error. We therefore retain the fitted distribution of $Z$ and compare response models that explicitly estimate conditional means and joint residual distributions. We select settings from held-out conditional prediction and distribution scores, then evaluate coefficient agreement and memorization after freezing those settings.'+'\n\n'
    appendix+=r'For each dataset, outcome and training size, we use three partitions of a fixed 10,000-record development pool. Each partition has $n$ fitting records, 1,000 validation records and 1,000 separate reference records for the three-sample statistic. This pool includes the earlier development reserve and can overlap the final training samples. NHANES reporting uses the original 4,000-record holdout. For each Housing fit, we select 4,000 reporting records outside its training sample and the entire expanded development pool. These reporting records were examined in earlier work and are not described as untouched. We score the unchanged Housing DDPMs on these new reporting records as well, so both generator families use the same references and matched $W_1$ sampling indices.'+'\n\n'
    appendix+=r'We compare four boosting specifications and Gaussian, three-component Gaussian-mixture, and neural residual laws. We evaluate 16 configurations per group: the eight Gaussian and mixture baselines and the previous residual-network settings are mandatory; additional configurations are chosen by Gaussian-process expected improvement in validation outcome conditional-mean MSE. Conditional prediction errors are evaluated in the original experiment coordinates and divided by the corresponding real-training response standard deviations before squaring. Conditional energy scores evaluate joint response draws at the observed validation covariates. Conditional log likelihood includes the target-scale Jacobian.'+'\n\n'
    appendix+=r'We retain configurations with outcome conditional-mean MSE within 10\% of the best and conditional energy score within the larger of 2\% of the best absolute score or one descriptive split standard error. We prefer models whose mean published $C_T$ is above the empirical fifth percentile of real-versus-real controls and whose generated tolerance-match rate does not exceed that of validation records. If none satisfies both copying checks, we select the candidate closest to that $C_T$ reference among those meeting the prediction and energy criteria and record that the copying preference was not met. Among eligible candidates, conditional log likelihood breaks ties, with simpler residual laws preferred within one descriptive split standard error. These are declared tuning choices, not published acceptance cutoffs. Overlapping development partitions do not supply independent replication uncertainty. No downstream coefficient error enters selection.'+'\n\n'
    appendix+=r'Neural residual factors have two hidden SiLU layers and are fitted separately by conditional negative log likelihood, using AdamW, batches of 512, a gradient-norm bound of 5 per factor, and a cosine learning-rate schedule. Widths, mixture counts, dropout, scale floors, weight decay, update counts and schedule horizons are saved for every selected model.'+'\n\n'
    appendix+=settings_table()+'\n'+r'After freezing the settings, we fit 30 response models for each dataset, outcome and training size and draw one release per model at $m=20n$. We retain the original real-training samples, coefficient targets, downstream regressions and analysis seeds. Only the Remedy~1 coefficient entries change. The main DDPM $W_1$ and all other remedy coefficient entries are unchanged.'+'\n\n'
    appendix+=(TABLES/'conditional_structure_validation.tex').read_text()+'\n'
    appendix+=r'The following diagnostics compare training and reporting prediction MSE, matched-size $W_1$, the unmodified published $C_T$, and complete-record tolerance matches. Conditional MSE uses observed preceding response residuals and the original real-training response standard deviations; it is a different prediction task from DDPM denoising MSE. Negative $C_T$ is the copying direction, while a large positive score can reflect poor distributional fit. Zero tolerance matches does not establish anonymity. We report these values without a universal acceptable cutoff.'+'\n\n'+(TABLES/'conditional_memorization_observed.tex').read_text()+'\n'
    gaps=[x['relative_mse_gap_percent'] for x in conditional if x['dataset']=='housing'];small=[x['relative_mse_gap_percent'] for x in conditional if x['dataset']=='nhanes' and x['n']==500]
    nh2=[x for x in conditional if x['dataset']=='nhanes' and x['n']==2000];copies=sum(x['tolerance_matches'] for x in conditional);searched=sum(x['generated_records_searched'] for x in conditional)
    appendix+=f'The conditional generators produce {copies} tolerance matches among {searched:,} generated records. Training--test response MSE gaps nevertheless range from approximately {min(gaps):.0f}\\% to {max(gaps):.0f}\\% in Housing and are approximately {np.mean(small):.0f}\\% for NHANES at $n=500$. At $n=2000$, mean NHANES $C_T$ is {nh2[0]["ct_mean"]:.3f} for HDL and {nh2[1]["ct_mean"]:.3f} for SBP. These results leave evidence of predictive overfitting and some copying direction, even though no generated record meets the complete-record tolerance criterion.'+'\n\n'
    replace(text[a:b],appendix,'Replace the previous raw-response tuning appendix with actual residual-model development, assumptions, frozen settings and new diagnostics; retain the section label.')
    replacements=[(r'With the full autoregressive generator, conditional generation gives a smaller discrepancy than No remedy at 1 of the three training sizes.',f'With the conditional mean and residual generator, conditional generation gives a smaller discrepancy than No remedy at {sum(float(x["conditional_rms_difference"])<float(x["ordinary_rms_difference"]) for x in rows if x["dataset"]=="housing")} of the three training sizes.'),
        (r'With the full autoregressive generator, conditional generation gives a smaller discrepancy than No remedy in 0 of the six combinations of outcome and training size.',f'With the conditional mean and residual generator, conditional generation gives a smaller discrepancy than No remedy in {sum(float(x["conditional_rms_difference"])<float(x["ordinary_rms_difference"]) for x in rows if x["dataset"]=="nhanes")} of the six combinations of outcome and training size.'),
        ('In the real data experiments, the full autoregressive generator gives a smaller coefficient discrepancy than No remedy in 1 of the nine combinations of dataset, outcome, and training size.',f'In the real data experiments, the conditional mean and residual generator gives a smaller coefficient discrepancy than No remedy in {sum(float(x["conditional_rms_difference"])<float(x["ordinary_rms_difference"]) for x in rows)} of the nine combinations of dataset, outcome, and training size.')]
    for old,new in replacements:replace(old,new,'Update the factual Remedy 1 comparison from the recomputed table.')
    for dataset,index in [('housing',0),('nhanes',1)]:
        subset=[x for x in rows if x['dataset']==dataset];methods=['ordinary','conditional','calibrated','constrained_spline','constrained_nn']
        count=sum(float(x['calibrated_rms_difference'])<=min(float(x[m+'_rms_difference']) for m in methods) for x in subset)
        if count<len(subset):
            anchor=replacements[index][1];sentence=r'Calibration comes closest to its intended target, $\widehat\beta_n$.'
            replace(anchor+' '+sentence,anchor+f' Calibration gives the smallest discrepancy in {count} of the {len(subset)} comparisons.','Correct the calibration ranking where the new Remedy 1 values change it.')
    old=r'For the autoregressive generators, we instead compare response-factor prediction MSE using observed preceding variables in fitted training-standardized numeric coordinates, after the fitted rank transformation when selected; these generators have no denoising loss. We save corresponding numeric-covariate prediction losses separately.'
    new=r'For Remedy~1, we instead compare response-factor prediction MSE using observed preceding residuals, dividing prediction errors in the original experiment coordinates by the corresponding real-training response standard deviations before squaring; this generator has no denoising loss.'
    replace(old,new,'Correct the conditional MSE definition and remove the obsolete response rank-coordinate definition.')
    path.write_text(text,encoding='utf-8',newline='\n');run.atomic(run.RUN/'writing_changes.json',changes)
    (run.RUN/'writing_changes.txt').write_text('\n\n'.join(f'{i}. {x["reason"]}\nOLD ->\n{x["old"]}\nNEW ->\n{x["new"]}' for i,x in enumerate(changes,1)),encoding='utf-8')
    (run.RUN/'working_draft.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),text.splitlines(True),fromfile='before/current_working_draft.tex',tofile='current_working_draft.tex')),encoding='utf-8')


def main():
    start=time.time();run.status(7,0,4,start);TABLES.mkdir(exist_ok=True)
    import platform,sys,sklearn,scipy
    run.atomic(run.RUN/'runtime.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,torch=run.torch.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,backend='cpu',inner_threads=1,workers=12))
    rows=audit();conditional=summarize('conditional');ddpm=summarize('ddpm');run.status(7,1,4,start)
    caption=r'Diagnostics averaged over 30 models at each $n$. Each $W_1$ comparison uses 500 records per side. $C_T$ uses the unmodified published method. Tolerance counts pool 600,000 complete generated records per row. Numeric tolerances and exact categorical agreement must hold for one common training record. Both generator families use the same real references and $W_1$ sampling indices.'
    (TABLES/'memorization_observed.tex').write_text(diagnostics_table([('Joint DDPM',ddpm,'Denoising MSE')],'tab:memorization-observed',caption),encoding='utf-8')
    (TABLES/'conditional_memorization_observed.tex').write_text(diagnostics_table([('Remedy 1: fitted conditional means and residual AR',conditional,'Response MSE')],'tab:conditional-memorization-observed',caption+r' Conditional MSE uses observed preceding residuals and original real-training response standard deviations; it is not DDPM denoising MSE. Covariates are generated from their fitted distribution.'),encoding='utf-8')
    (TABLES/'memorization_nhanes_combined.tex').write_text(diagnostics_table([('Joint DDPM',[x for x in ddpm if x['dataset']=='nhanes'],'Denoising MSE'),('Remedy 1: conditional means and residual AR',[x for x in conditional if x['dataset']=='nhanes'],'Response MSE')],'tab:memorization-observed-nhanes',caption+r' The two halves have different MSE prediction tasks.'),encoding='utf-8')
    (TABLES/'autoregressive_settings.tex').write_text(settings_table(),encoding='utf-8')
    supplementary();update_draft(rows,conditional,ddpm);entry_points();export_sections();run.status(7,2,4,start)
    content=['<!doctype html><meta charset="utf-8"><title>Current observed results</title><style>body{font:15px system-ui;margin:30px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #bbb;text-align:right}</style><h1>Current observed results</h1>']
    for title,rr in [('Coefficient results',rows),('Joint DDPM diagnostics',ddpm),('Conditional generator diagnostics',conditional)]:
        content+=['<h2>'+title+'</h2><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rr[0])+'</tr>']
        for x in rr:content.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in x.values())+'</tr>')
        content.append('</table>')
    (TABLES/'results.html').write_text('\n'.join(content),encoding='utf-8')
    names=['housing_observed.tex','nhanes_observed.tex','memorization_observed.tex','conditional_memorization_observed.tex','memorization_nhanes_combined.tex','autoregressive_settings.tex','conditional_structure_validation.tex']
    source='\n'.join([r'\documentclass[11pt]{article}',r'\setlength{\textwidth}{6.5in}',r'\setlength{\oddsidemargin}{0in}',r'\setlength{\textheight}{9in}',r'\setlength{\topmargin}{-0.5in}',r'\begin{document}',('\n'+r'\clearpage'+'\n').join((TABLES/n).read_text() for n in names),r'\end{document}'])
    (TABLES/'conditional_structure_tables.tex').write_text(source,encoding='utf-8')
    result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-disable-installer','-no-shell-escape','conditional_structure_tables.tex'],cwd=TABLES,capture_output=True,text=True)
    (run.RUN/'latex_build.txt').write_text(result.stdout+result.stderr,encoding='utf-8');assert result.returncode==0,result.stdout[-4000:];assert 'Overfull' not in result.stdout
    run.status(7,3,4,start)
    active=names+['main_results.csv','coefficient_raw.csv','memorization_models.csv','memorization_summary.csv','conditional_memorization_models.csv','conditional_memorization_summary.csv','conditional_structure_settings.csv','matching_tolerances.tex','results.html','conditional_structure_tables.pdf','conditional_structure_tables.tex','conditional_nll_observed.tex','autoregressive_appendix.tex','memorization_subsection_current.tex']
    files=[TABLES/name for name in active]+list(run.ROOT.glob('*.py'))+[run.SIM.parent/'current_working_draft.tex']
    files+=list(run.RUN.glob('*.json'))+list(run.RUN.glob('*.csv'))+list(run.RUN.glob('*.txt'))+list(run.RUN.glob('*.diff'))
    files+=list((run.RUN/'source_snapshot').glob('*.py'))+list((run.RUN/'development').glob('*/metrics.json'))
    files+=list((run.RUN/'conditional_comparison').glob('*.json'))
    files+=list((run.RUN/'before').glob('*.csv'))+list((run.RUN/'before').glob('*.tex'))
    files+=list((run.RUN/'search').glob('*/trial_*.json'))+list((run.RUN/'diagnostics').glob('*/*/metrics.json'))+list((run.RUN/'models').glob('*/complete.json'))+list((run.RUN/'cells').glob('*.json'))
    manifest={str(p.relative_to(run.SIM.parent)).replace('\\','/'):run.sha(p) for p in files}
    archive=run.ROOT/'run_v1/current_observed_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(run.SIM.parent)).replace('\\','/'))
        z.writestr('content_sha256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,expected in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==expected
    run.atomic(run.RUN/'export_ready.json',dict(state='awaiting_visual_review',archive_files=len(manifest),models=270,cells=270,diagnostic_models=540))
    run.status(7,3,4,start);print('Numerical export complete; PDF visual review remains.',flush=True)
