"""Audited Housing-only replacement of current tables after the full30 run."""
import csv
import difflib
import html
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile
import numpy as np
from . import housing_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .report import csv_rows,write_csv,statistics,main as main_tables


def average(x):return float(math.fsum(float(v) for v in x)/len(x))
def se(x):return float(np.std(x,ddof=1)/np.sqrt(len(x)))


def summaries(records):
    original=csv_rows(p.RUN/'before/coefficient_raw.csv');coef=[];diag=[];zdiag=[];means=[];accuracy=[]
    for n in [500,2000,8000]:
        rr=[x for x in records if x['n']==n];assert len(rr)==30
        for arm in ['ordinary','conditional','calibrated','constrained_spline','constrained_nn']:
            if arm=='conditional':errors=[x['mean_squared_coordinate_error'] for x in rr];d=[x['difference'] for x in rr]
            else:
                old=[x for x in original if x['dataset']=='housing' and int(x['n'])==n and x['method']==arm]
                assert len(old)==30;errors=[float(x['mean_squared_coordinate_error']) for x in old];d=[float(json.loads(x['estimate'])[0])-float(json.loads(x['target'])[0]) for x in old]
            rms,mcse=statistics(errors);coef.append(dict(n=n,m=20*n,arm=arm,replications=30,MSE=average(errors),MSE_MCSE=se(errors),RMS=rms,RMS_MCSE=mcse,mean_difference=average(d)))
        baseline=[c.read(p.BASE/'diagnostics/joint_ddpm'/f'{p.key(n,r)}.json') for r in range(30)]
        for family,rows in [('joint_ddpm',baseline),('conditional',[x['response_diagnostics'] for x in rr]),('Z_DDPM',[x['Z_diagnostics'] for x in rr])]:
            row=dict(n=n,family=family,models=30)
            for name in ['train_mse','test_mse','train_w1','test_w1','ct']:row[name]=average([x[name] for x in rows])
            row['mse_gap_percent']=100*(row['test_mse']/row['train_mse']-1);row['w1_gap_percent']=100*(row['test_w1']/row['train_w1']-1)
            row['tolerance_matches']=sum(x['tolerance_matches'] for x in rows);row['generated_records']=sum(x['generated_records'] for x in rows)
            row['heldout_tolerance_matches']=sum(x.get('heldout_matches',x.get('heldout_tolerance_matches',0)) for x in rows);row['heldout_records']=sum(x['heldout_records'] for x in rows)
            row['models_W1_gap_above20']=sum(100*(x['test_w1']/x['train_w1']-1)>20 for x in rows)
            row['models_with_tolerance_matches']=sum(x['tolerance_matches']>0 for x in rows)
            if family!='joint_ddpm':
                row['ct_floor']=average([x['ct_floor'] for x in rows]);row['models_CT_below_control']=sum(x['ct']<x['ct_floor'] for x in rows)
                row['actual_release_matches']=sum(x['actual_release_matches'] for x in rows);row['actual_release_records']=sum(x['actual_release_records'] for x in rows)
            else:
                for name in ['ct_floor','models_CT_below_control','actual_release_matches','actual_release_records']:row[name]=''
            (zdiag if family=='Z_DDPM' else diag).append(row)
        row=dict(n=n,models=30,train_mse=average([x['raw_conditional_mean']['train_mse'] for x in rr]),test_mse=average([x['raw_conditional_mean']['test_mse'] for x in rr]))
        row['gap_percent']=100*(row['test_mse']/row['train_mse']-1);row['test_mse_MCSE']=se([x['raw_conditional_mean']['test_mse'] for x in rr]);means.append(row)
        cw=[x['approximate_conditional_W1'] for x in rr];a=dict(n=n,models=30,queries_per_model=256,response_draws_per_query=64)
        for k in [32,64,128]:a[f'conditional_W1_k{k}']=average([x['neighbor_sensitivity'][str(k)] for x in cw])
        a['conditional_W1_MCSE']=se([x['approx_A5a_W1'] for x in cw]);a['mean_neighbor_radius']=average([x['mean_neighbor_radius'] for x in cw]);accuracy.append(a)
    return coef,diag,zdiag,means,accuracy


def tex_table(headers,body,caption,label,columns=None):
    return '\n'.join([r'\begin{table}[!h]',r'\centering\small',r'\renewcommand{\arraystretch}{1.15}',
        r'\begin{tabular}{@{}'+(columns or 'r'*len(headers))+r'@{}}',r'\toprule',' & '.join(headers)+r'\\',r'\midrule',
        *[' & '.join(map(str,row))+r'\\' for row in body],r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'])+'\n'


def sci(x):
    mantissa,exponent=f'{x:.3e}'.split('e');return f'${mantissa}\\times10^{{{int(exponent)}}}$'


def build_tables(records,coef,diag,zdiag,means,accuracy):
    root=p.RUN/'tables';root.mkdir(exist_ok=True)
    overrides=c.read(Path(c.read(p.RUN/'before/current_remedy1_manifest.json')['result_overrides']))
    for row in records:
        n,r=row['n'],row['replication'];source=p.RUN/'analysis'/f'{p.key(n,r)}.json'
        overrides[f'housing_o0_n{n}_r{r}_m{20*n}']=dict(estimate=row['estimate'],target_beta=row['target_beta'],source=str(source),sha256=c.sha(source))
    c.atomic(p.RUN/'result_overrides.json',overrides);main_tables(output_directory=root,conditional_override_path=p.RUN/'result_overrides.json')
    arms=['ordinary','conditional','calibrated','constrained_spline','constrained_nn'];body=[]
    for n in [500,2000,8000]:
        rr=[next(x for x in coef if x['n']==n and x['arm']==a) for a in arms]
        body.append([str(n),*[sci(x['MSE']) for x in rr]])
        body.append(['',*['('+sci(x['MSE_MCSE'])+')' for x in rr]])
    mse=tex_table([r'$n$','No remedy','Remedy 1','Remedy 2','R3 spline','R3 GroupSort'],body,
        r'Housing coefficient mean-squared differences from the paired real-training estimate $\widehat\beta_n$, over 30 replicates at each $n$ with $m=20n$. Monte Carlo standard errors of the mean squared differences appear in parentheses. Remedy~1 uses the original fitted-$Z$ DDPM and boosted-mean residual conditional DDPM. These targets are estimated from data.',
        'tab:housing-coefficient-mse')
    (root/'housing_coefficient_mse.tex').write_text(mse,encoding='utf-8')
    parts=[r'\begin{table}[!h]',r'\centering\small',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{|r|rr|rr|r|r|}',r'\hline']
    for family,title in [('joint_ddpm','Joint DDPM'),('conditional','Remedy 1: boosted residual conditional DDPM')]:
        parts += [r'\multicolumn{7}{|c|}{'+title+r'}\\',r'\hline',r'$n$ & \multicolumn{2}{c|}{Denoising MSE} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Tolerance matches\\',r'\cline{2-5}',r' & Training & Test & Training & Test & & \\',r'\hline']
        for row in diag:
            if row['family']!=family:continue
            parts.append(' & '.join([str(row['n']),*[f'{row[k]:.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']],f"{row['ct']:.3f}",f"${row['tolerance_matches']}/600{{,}}000$"])+r'\\')
        parts.append(r'\hline')
    parts += [r'\end{tabular}',r'\caption{California Housing overfitting and copying diagnostics, averaged over 30 fitted models at each $n$. Both MSE columns predict injected Gaussian noise, averaged over 200 diffusion steps and two noise draws. The joint DDPM noises all five coordinates; the residual DDPM noises the two response residuals while holding real $Z$ fixed. Its training residuals use five-fold out-of-fold boosted means, and its test residuals use full-training fitted means. Absolute MSE values therefore concern different targets. Each empirical $W_1$ comparison uses the same 500 generated records against 500 training or 500 held-out records, repeated three times per fit. $C_T$ uses the unmodified published method. Match counts pool 600,000 complete generated records and require all public recording tolerances for one common training record.}',
        r'\label{tab:memorization-observed-housing}',r'\label{tab:memorization-observed}',r'\end{table}']
    counts=[x['models_W1_gap_above20'] for x in diag if x['family']=='conditional']
    parts[-4]=parts[-4][:-1]+f" The matched-$W_1$ gap exceeds the descriptive $20\\%$ allowance in {counts[0]}, {counts[1]}, and {counts[2]} Remedy~1 fits at the three increasing training sizes; all fits remain in these averages."+'}'
    (root/'memorization_housing_combined.tex').write_text('\n'.join(parts)+'\n',encoding='utf-8')
    zbody=[[str(x['n']),*[f'{x[k]:.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']],f"{x['ct']:.3f}",f"${x['tolerance_matches']}/600{{,}}000$",f"${x['heldout_tolerance_matches']}/120{{,}}000$"] for x in zdiag]
    (root/'housing_z_diagnostics.tex').write_text(tex_table([r'$n$',r'MSE train',r'MSE test',r'$W_1$ train',r'$W_1$ test',r'$C_T$',r'$Z$ matches',r'Real matches'],zbody,
        r'Original marginal Housing $Z$-DDPM diagnostics over 30 fits per training size. MSE is Gaussian-noise prediction error. Matched empirical $W_1$ uses Euclidean distance on the three scaled covariates with the same three 500-record selections per fit. Match boxes have half-widths $0.005$ degrees for latitude and longitude and $0.5$ years for age. The last columns compare generated-$Z$ overlap with independent real held-out overlap; these are three-covariate matches, not complete-record copies.'+f" The matched-$W_1$ gap exceeds $20\\%$ in {zdiag[0]['models_W1_gap_above20']}, {zdiag[1]['models_W1_gap_above20']}, and {zdiag[2]['models_W1_gap_above20']} fits at the three increasing training sizes.",
        'tab:housing-z-ddpm-diagnostics'),encoding='utf-8')
    body=[]
    for x,a in zip(means,accuracy):body.append([str(x['n']),f"{x['train_mse']:.4f}",f"{x['test_mse']:.4f}",f"{x['gap_percent']:.1f}\\%",*[f"{a[f'conditional_W1_k{k}']:.4f}" for k in [32,64,128]]])
    (root/'housing_conditional_accuracy.tex').write_text(tex_table([r'$n$',r'Mean MSE train',r'Mean MSE test','Gap',r'$k=32$',r'$k=64$',r'$k=128$'],body,
        r'Housing conditional prediction and distribution checks over 30 fits per training size. Mean MSE predicts observed real $(X,Y)$ from the generated conditional means given $Z$, divided by real-training response variances and averaged over coordinates. It uses 64 conditional draws with Monte Carlo variance correction, up to 1,000 training contexts and 1,000 held-out contexts per fit; its gap is descriptive and does not reject a model. The last three columns approximate expected conditional $W_1$ by comparing 64 generated response pairs at each of 256 generated-$Z$ queries with $k$ nearby held-out real pairs. Response transport cost is $|X-X^{\prime}|+|Y-Y^{\prime}|$ in original response units. The reference neighborhoods can mix different conditional means; these numbers do not verify the population A5a assumption.',
        'tab:housing-ddpm-conditional-accuracy'),encoding='utf-8')
    # Keep all unaffected diagnostic records byte-for-byte as CSV field values.
    old=csv_rows(p.RUN/'before/memorization_models.csv');fields=list(old[0]);models=[x for x in old if not (x['dataset']=='housing' and x['family']=='conditional')]
    for row in records:
        d=row['response_diagnostics'];models.append(dict(g=0,dataset='housing',outcome='medhouseval',n=row['n'],replication=row['replication'],family='conditional',
            **{k:d[k] for k in ['train_mse','test_mse','train_w1','test_w1','ct','tolerance_matches','generated_records']},full_test_w1='',mse_kind=d['mse_kind'],
            mean_given_Z_train_mse=row['raw_conditional_mean']['train_mse'],mean_given_Z_test_mse=row['raw_conditional_mean']['test_mse'],heldout_tolerance_matches=d['heldout_matches'],heldout_records=d['heldout_records']))
    models=[{k:x[k] for k in fields} for x in models];write_csv(root/'memorization_models.csv',models)
    old=csv_rows(p.RUN/'before/memorization_summary.csv');fields=list(old[0]);summ=[x for x in old if not (x['dataset']=='housing' and x['family']=='conditional')]
    for d in diag:
        if d['family']!='conditional':continue
        row=dict(g=0,dataset='housing',outcome='medhouseval',n=d['n'],family='conditional',models=30,mse_kind='Residual DDPM noise prediction; raw conditional-mean MSE reported separately',
            **{k:d[k] for k in ['train_mse','test_mse','train_w1','test_w1','ct','tolerance_matches','generated_records','heldout_tolerance_matches','heldout_records']},full_test_w1='',relative_mse_gap_percent=d['mse_gap_percent'])
        summ.append({k:row[k] for k in fields})
    write_csv(root/'memorization_summary.csv',summ)
    write_csv(root/'conditional_memorization_models.csv',[x for x in models if x['family']=='conditional']);write_csv(root/'conditional_memorization_summary.csv',[x for x in summ if x['family']=='conditional'])
    write_csv(root/'housing_coefficient_summary.csv',coef);write_csv(root/'housing_diagnostics_summary.csv',diag);write_csv(root/'housing_z_summary.csv',zdiag)
    write_csv(root/'housing_raw_mean_summary.csv',means);write_csv(root/'housing_conditional_W1_summary.csv',accuracy)
    zmodels=[];responses=[]
    for x in records:
        base=dict(n=x['n'],replication=x['replication'],m=x['m'],coefficient=x['estimate'][0],real_target=x['target_beta'][0],coefficient_squared_difference=x['mean_squared_coordinate_error'])
        zmodels.append(dict(base,**{k:v for k,v in x['Z_diagnostics'].items() if not isinstance(v,(list,dict))},model_sha256=x['source_Z_model_sha256']))
        row=dict(base,**{k:v for k,v in x['response_diagnostics'].items() if not isinstance(v,(list,dict))},model_sha256=x['source_response_model_sha256'])
        for name in ['train_mse','test_mse','gap_percent']:row['raw_mean_'+name]=x['raw_conditional_mean'][name]
        for k in [32,64,128]:row[f'conditional_W1_k{k}']=x['approximate_conditional_W1']['neighbor_sensitivity'][str(k)]
        responses.append(row)
    write_csv(root/'housing_z_models.csv',zmodels);write_csv(root/'housing_response_models.csv',responses)
    for name in ['nhanes_observed.tex','memorization_nhanes_combined.tex']:
        if name.startswith('memorization'):shutil.copy2(p.RUN/'before'/name,root/name)
    # The full-record conditional fidelity comparison is no longer a Housing criterion.
    for name in ['matched_fidelity_summary.csv','fidelity_summary.csv','fidelity_models.csv']:
        source=p.RUN/'before'/name
        if source.exists():
            rr=csv_rows(source);kept=[x for x in rr if str(x.get('dataset','')).lower()!='housing']
            if kept:write_csv(root/name,kept)
    return root


def table_block(text,label):
    blocks=[m for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}',text,re.S) if '\\label{'+label+'}' in m.group(0)]
    assert len(blocks)==1,(label,len(blocks));return blocks[0]


def replace_table(text,label,replacement):
    m=table_block(text,label);return text[:m.start()]+replacement.strip()+text[m.end():]


def caption(block,text):
    start=block.index('\\caption{')+len('\\caption{');depth=1;end=start
    while depth:
        if block[end]=='{':depth+=1
        elif block[end]=='}':depth-=1
        end+=1
    return block[:start]+text+block[end-1:]


def stage_draft(root):
    before=(p.RUN/'before/current_working_draft.tex').read_text(encoding='utf-8');s=before
    for label,name in [('tab:housing-observed','housing_observed.tex'),('tab:memorization-observed-housing','memorization_housing_combined.tex')]:s=replace_table(s,label,(root/name).read_text())
    # Apply the method replacement requested before this full30 expansion.
    method=(c.ROOT/'remedy1_original_ddpm_description_20261123.tex').read_text()
    method=method.replace('\\label{tab:housing-mean-selection}','\\label{tab:housing-mean-selection}\n\\label{tab:conditional-housing-settings}\n\\label{tab:autoregressive-settings}')
    method=method.replace('\\label{tab:housing-conditional-density-settings}','\\label{tab:housing-conditional-density-settings}\n\\label{tab:conditional-housing-density-settings}')
    start=s.index(r'\subsection{Conditional generator for Remedy 1}');end=s.index(r'\subsection{Coefficient estimation}',start)
    s=s[:start]+method.rstrip()+'\n\n'+s[end:]
    old='In Remedy 1, we draw $Z$ from a fitted geographic mixture with a conditional age model, fit spatial and age terms for the response means, and generate joint log residuals from a separate conditional density fitted to out-of-fold residuals.'
    new='In Remedy 1, we draw $Z$ from a fitted marginal DDPM, fit boosted regressions for the response means, and generate the two additive residuals jointly from a conditional DDPM fitted to five-fold out-of-fold residuals.'
    assert s.count(old)==1;s=s.replace(old,new)
    start=s.index(r'\subsection{Housing generator}');end=s.index(r'\subsection{NHANES generator}',start)
    housing='''\\subsection{Housing generator}

The main Housing comparison uses the original marginal-$Z$ DDPM and boosted-mean residual conditional DDPM. The construction and selected settings are given in Tables~\\ref{tab:housing-generator-means-settings}--\\ref{tab:housing-ddpm-selected-settings}. The marginal model and mean regressions fit real data separately; the conditional DDPM learns the joint additive residual law given observed real $Z$. Generation draws fresh $Z$ from the fitted DDPM before drawing the response residual pair.

We retain the original Gaussian-reference noise predictor plus learned correction, rather than the plain neural noise predictor used in a later exploratory retry. Settings are fixed from the original construction search at each $n$. The 30-replication expansion reuses the two original pilot fits and adds 28 fits at each training size, with the original real samples, targets, fitting seeds, release sizes, and analysis seeds. The large conditional-mean prediction gap is reported descriptively; neither it nor absolute full-record $W_1$ is used to reject or retune these Housing fits.

'''
    s=s[:start]+housing+s[end:]
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('The search was expanded adaptively'))
    keep=oldparagraph[oldparagraph.index('NHANES selection additionally'):]
    s=s.replace(oldparagraph,'The retained NHANES generator was selected through the earlier adaptive construction search. '+keep+' Housing uses the fixed original DDPM-pilot selection described above.')
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('For the final Housing $n=2000$ selection'))
    s=s.replace(oldparagraph+'\n\n','')
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('Before the final fits, the prospective checks require'))
    newparagraph=oldparagraph.replace('Before the final fits, the prospective checks require','The retained NHANES fits were obtained under prospective checks requiring',1)
    newparagraph=newparagraph.replace('Housing also receives a $Z$-only check using the same published statistic and coordinatewise recording tolerances. ','')
    s=s.replace(oldparagraph,newparagraph)
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('After freezing these settings and checking pilots'))
    oldpart='After freezing these settings and checking pilots at every required $n$, we fit 30 Housing generators per training size. Each initial pilot has two replications; the final $n=2000$ residual-shape candidate receives one fixed eight-case validation expansion that includes both already evaluated cases. '
    assert oldparagraph.startswith(oldpart)
    newparagraph='For Housing, we expand the original two-replication DDPM pilot to 30 generators per training size without changing its selected settings. '+oldparagraph[len(oldpart):]
    s=s.replace(oldparagraph,newparagraph)
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('Table~\\ref{tab:conditional-structure-validation} checks'))
    newparagraph=oldparagraph.replace('checks both','checks both for NHANES',1).replace(', including the Housing price cap','')
    newparagraph+=' Housing conditional-mean prediction and generated-$Z$-weighted conditional-distribution checks are reported separately in Table~\\ref{tab:housing-ddpm-conditional-accuracy}.'
    s=s.replace(oldparagraph,newparagraph)
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('We also compute the fitted sequential conditional CDF'))
    newparagraph=oldparagraph.replace('We also compute','For the retained NHANES law, we also compute',1).replace(', including after randomization within the Housing price-cap atom','')
    s=s.replace(oldparagraph,newparagraph)
    label='tab:conditional-structure-validation';block=table_block(s,label).group(0);block='\n'.join(x for x in block.splitlines() if not x.startswith('Housing &'))
    block=caption(block,r'NHANES conditional prediction and distribution checks for the retained Remedy~1 generators, averaged over 30 fitted models per row. The first MSE pair predicts all response means given $Z$; the second predicts $Y$ given both $X$ and $Z$ using the fitted joint density. Errors are divided by the corresponding real-training response standard deviations before squaring. Energy evaluates eight joint response draws at each held-out $Z$. The final column is the held-out fraction inside the fitted central 90\% probability interval for $Y$ given $X,Z$, whose reference value is $0.90$. Housing checks are reported separately in Table~\ref{tab:housing-ddpm-conditional-accuracy}.')
    s=replace_table(s,label,block+'\n\n'+(root/'housing_conditional_accuracy.tex').read_text())
    label='tab:conditional-matched-fidelity';block=table_block(s,label).group(0);block='\n'.join(x for x in block.splitlines() if not x.startswith('Housing &'))
    block=caption(block,r'Paired full-record fidelity comparison for the retained NHANES generators over 30 fitted models per row. Both generators use the same 4,000 real reference records, generated-record selections, and original experiment ground distance. The ratio is the mean Remedy~1 distance divided by the mean joint-DDPM distance. The main application tables retain their original joint-DDPM $W_1$ values. Absolute joint-$W_1$ fidelity is not used as a requirement for the Housing DDPM generator.')
    s=replace_table(s,label,block)
    oldparagraph=next(x for x in s.split('\n\n') if x.startswith('Table~\\ref{tab:memorization-observed-housing} compares'))
    newparagraph=r'Table~\ref{tab:memorization-observed-housing} compares the Housing joint and residual DDPMs using their native denoising MSE, and Table~\ref{tab:housing-z-ddpm-diagnostics} reports the marginal-$Z$ DDPM separately. Housing raw conditional-mean prediction MSE is reported descriptively in Table~\ref{tab:housing-ddpm-conditional-accuracy}. For NHANES, Table~\ref{tab:memorization-observed-nhanes} retains the response-factor mean MSE given $Z$ and preceding observed responses, standardized by real-training response variances. The $W_1$, published $C_T$, and complete-record tolerance calculations retain the same paired real references and sampling indices. These tasks remain distinct across generator families.'
    s=s.replace(oldparagraph,newparagraph)
    m=table_block(s,'tab:memorization-observed-housing');s=s[:m.end()]+'\n\n'+(root/'housing_z_diagnostics.tex').read_text()+s[m.end():]
    (p.RUN/'staged_current_working_draft.tex').write_text(s,encoding='utf-8')
    diff=''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='before/current_working_draft.tex',tofile='staged_current_working_draft.tex'))
    (p.RUN/'writing_changes.diff').write_text(diff,encoding='utf-8')
    # Refresh existing copyable exports as well as the inline manuscript tables.
    for filename,label in [('conditional_housing_settings.tex','tab:housing-mean-selection'),
            ('conditional_matched_fidelity.tex','tab:conditional-matched-fidelity')]:
        (root/filename).write_text(table_block(s,label).group(0)+'\n',encoding='utf-8')
    (root/'conditional_housing_density_settings.tex').write_text(table_block(s,'tab:housing-conditional-density-settings').group(0)+'\n\n'+table_block(s,'tab:housing-ddpm-selected-settings').group(0)+'\n',encoding='utf-8')
    (root/'conditional_structure_validation.tex').write_text(table_block(s,'tab:conditional-structure-validation').group(0)+'\n\n'+(root/'housing_conditional_accuracy.tex').read_text(),encoding='utf-8')
    selected=c.read(p.RUN/'selections_frozen.json');settings=csv_rows(p.RUN/'before/conditional_structure_settings.csv')
    for row in settings:
        if row['dataset']!='housing':continue
        n=int(row['n']);response=selected['conditional'][f'g0_n{n}_boosted_residual'];z=selected['z']['choices'][f'd0_n{n}']
        row['settings']=json.dumps(dict(family='boosted_OOF_additive_residual_DDPM',mean_configs=selected['means']['choices'][f'g0_n{n}']['boosted']['configs'],config=response['config'],updates=response['updates'],Gaussian_reference_skip=True))
        row['Z_settings']=json.dumps(dict(family='marginal_DDPM',config=z['config'],updates=z['updates'],empirical_Z_resampling=False))
    write_csv(root/'conditional_structure_settings.csv',settings)
    old=csv_rows(p.RUN/'before/conditional_CDF_strata_summary.csv');retained=[x for x in old if x['dataset'].lower()!='housing']
    write_csv(root/'conditional_CDF_strata_summary.csv',retained)
    (p.RUN/'writing_changes.txt').write_text('Old -> new changes\n\n- Housing geographic-mixture/log-residual method -> original Gaussian-reference Z-DDPM plus boosted additive-residual conditional DDPM, using the separately requested replacement subsection.\n- Housing Remedy1 result cells -> full30results with the original settings. All other methods and NHANES result cells are unchanged.\n- Housing diagnostic response-factor MSE label -> residual-DDPM denoising MSE; raw conditional-mean prediction MSE moved to a separate descriptive table.\n- Added marginal-Z diagnostics and generated-Z-weighted conditional-W1 approximation.\n- Removed obsolete Housing rows from analytic outcome-CDF and full-record fidelity tables and exported CSVs; NHANES rows remain unchanged. Restricted related historical selection/analytic-CDF prose to NHANES.\n- Removed superseded Housing neighbor-mixture settings and shortlist prose. Existing applicable labels are retained as aliases on the replacement method tables. Refreshed the existing settings and validation export filenames.\n- Table captions and references updated for the changed models and sample counts. Paragraphs added or revised occupy one physical line each.\n\nSee writing_changes.diff for every wording, numeric and whitespace change.\n',encoding='utf-8')


def html_report(coef,diag,zdiag,means,accuracy):
    labels=dict(ordinary='No remedy',conditional='Original residual DDPM',calibrated='Remedy2',constrained_spline='R3 spline',constrained_nn='R3 GroupSort')
    def table(rows,keys):
        return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{x[k]:.6g}' if isinstance(x[k],float) else str(x[k]))+'</td>' for k in keys)+'</tr>' for x in rows)+'</table>'
    body='<h1>Housing: original residual DDPM, 30 replicates per n</h1><p>The two-replicate pilot motivated this expansion. We retain its original Gaussian-reference DDPM architecture and frozen settings, reuse the six pilot fits, and add 84 new fits on the original real training samples. Each release has m=20n records. Z is drawn from a fitted marginal DDPM; no empirical Z row is resampled. No downstream result or reporting diagnostic selects or removes a fit.</p>'
    body+='<h2>Downstream coefficient agreement</h2><p>Each coefficient is compared with its own real-training estimate, not a known population coefficient. MSE averages squared differences over all 30 replicates. RMS is its square root. MSE MCSE uses variation between replicates; RMS MCSE uses the original leave-one-replicate-out jackknife. No-remedy and other-remedy results reuse the same 30 original cases.</p>'
    display=[dict(x,arm=labels[x['arm']]) for x in coef];body+=table(display,['n','arm','MSE','MSE_MCSE','RMS','RMS_MCSE','mean_difference'])
    body+='<h2>Response-generator diagnostics</h2><p>The coefficient results do not establish whether generated records favor their fitting records. The table below compares native DDPM denoising losses, matched training/test W1, the pinned published copying statistic CT, and complete-record tolerance matches. Denoising targets differ: joint records for the baseline, out-of-fold response residuals for Remedy 1. Conditional-mean prediction error is shown separately below. Counts pool 600,000 diagnostic records per row; actual release counts are retained too. The absolute joint-W1 fidelity target has been dropped.</p>'
    body+=table(diag,['n','family','train_mse','test_mse','mse_gap_percent','train_w1','test_w1','w1_gap_percent','models_W1_gap_above20','ct','models_CT_below_control','tolerance_matches','generated_records','actual_release_matches','actual_release_records'])
    body+='<h2>Marginal Z diagnostics</h2><p>The response diagnostics combine Z and response behavior. These calculations assess the frozen Z DDPM separately. Z-only matches concern latitude, longitude and age within public half-grid boxes; compare their rates with held-out real overlap. They are not complete-record copies.</p>'
    body+=table(zdiag,['n','train_mse','test_mse','mse_gap_percent','train_w1','test_w1','w1_gap_percent','models_W1_gap_above20','ct','models_CT_below_control','tolerance_matches','generated_records','heldout_tolerance_matches','heldout_records'])
    body+='<h2>Conditional-mean prediction and conditional distribution</h2><p>The preceding checks concern training closeness and copying. To describe conditional accuracy, we also estimate the actual generated means with 64 draws per real context and subtract generator Monte Carlo variance from their prediction MSE. This predicts observed outcomes, includes outcome noise, and is descriptive. The conditional-W1 calculation compares 64 response draws at each of 256 generated-Z queries with nearby held-out real responses, using L1 cost in original response units. The fixed reference geometry and 32, 64, or 128 neighbors can smooth different conditional means together. This is an empirical approximation, not verification of population A5a or its absolute-continuity assumption.</p>'
    body+=table(means,['n','train_mse','test_mse','gap_percent','test_mse_MCSE']);body+=table(accuracy,['n','conditional_W1_k32','conditional_W1_k64','conditional_W1_k128','conditional_W1_MCSE','mean_neighbor_radius'])
    body+='<h2>Retained NHANES results</h2><p>This run replaces Housing Remedy 1. The following NHANES coefficient and diagnostic values are retained from the previous completed 30-replicate run, so the current report continues to show both datasets.</p>'
    nh=[]
    for x in csv_rows(p.RUN/'tables/main_results.csv'):
        if x['dataset']!='nhanes':continue
        row=dict(outcome='HDL' if x['outcome']=='0' else 'SBP',n=x['n'])
        for arm in ['ordinary','conditional','calibrated','constrained_spline','constrained_nn']:row[labels[arm] if arm!='conditional' else 'Retained NHANES R1']=float(x[arm+'_rms_difference'])
        nh.append(row)
    body+=table(nh,['outcome','n','No remedy','Retained NHANES R1','Remedy2','R3 spline','R3 GroupSort'])
    nh=[]
    for x in csv_rows(p.RUN/'before/memorization_summary.csv'):
        if x['dataset']!='nhanes':continue
        row={k:x[k] for k in ['outcome','n','family','tolerance_matches','generated_records']}
        for k in ['train_mse','test_mse','train_w1','test_w1','ct']:row[k]=float(x[k])
        nh.append(row)
    body+=table(nh,['outcome','n','family','train_mse','test_mse','train_w1','test_w1','ct','tolerance_matches','generated_records'])
    body+='<p>Previously examined reporting references are not claimed untouched. Frozen settings, all per-fit results, matched sampling indices, independent coefficient and transport replays, and original-file hashes are retained in this run. See verification.json and the copyable LaTeX tables.</p>'
    document='<!doctype html><html><meta charset="utf-8"><style>body{font:15px system-ui;margin:30px;color:#172230}p{max-width:1150px;line-height:1.55}table{border-collapse:collapse;margin:18px 0}th,td{padding:7px;border:1px solid #ccd4da;text-align:right}th{background:#eef2f5}</style><body>'+body+'</body></html>'
    (p.RUN/'report.html').write_text(document,encoding='utf-8')


def verify(records,root):
    assert len(records)==90 and {(x['n'],x['replication']) for x in records}==set(p.CASES)
    before=csv_rows(p.RUN/'before/coefficient_raw.csv');after=csv_rows(root/'coefficient_raw.csv')
    unaffected=lambda x:not (x['dataset']=='housing' and x['method']=='conditional')
    assert [x for x in before if unaffected(x)]==[x for x in after if unaffected(x)]
    manifest=c.read(p.RUN/'analysis_manifest.json');choices=c.read(p.RUN/'selections_frozen.json')
    checks=[]
    for x in records:
        n,r=x['n'],x['replication'];k=p.key(n,r);spec=manifest[k]
        assert x['target_beta']==spec['target_beta'] and x['m']==20*n and x['analysis_seed']==spec['analysis_seed']
        model=c.read(p.RUN/'models'/k/'complete.json');zmodel=c.read(p.RUN/'Z'/k/'complete.json');mean=c.read(p.RUN/'means'/k/'complete.json')
        assert mean['configs']==choices['means']['choices'][f'g0_n{n}']['boosted']['configs']
        assert c.sha(p.RUN/'means'/k/'means.joblib')==mean['models_sha256']
        assert c.sha(p.RUN/'means'/k/'residuals.npz')==mean['residuals_sha256']
        for folder,record in [('models',model),('Z',zmodel)]:
            assert c.sha(p.RUN/folder/k/'model.npz')==record['model_sha256']
            assert c.sha(p.RUN/folder/k/'draws.npz')==record['draws_sha256']
        assert model['input_sha256']==c.sha(p.RUN/'inputs'/f'{k}.npz')
        for a,b in [(model,choices['conditional'][f'g0_n{n}_boosted_residual']),(zmodel,choices['z']['choices'][f'd0_n{n}'])]:
            assert a['config']==b['config'] and a['updates']==b['updates']
        q=np.load(p.RUN/'models'/k/'draws.npz');z=np.load(p.RUN/'Z'/k/'draws.npz')
        np.testing.assert_array_equal(q['generated'][:,2:],z['diagnostic']);np.testing.assert_array_equal(q['release'][:,2:],z['release'])
        a=np.load(p.RUN/'analysis'/f'{k}.npz');np.testing.assert_array_equal(a['matrix'],q['release']);res=a['matrix'][:,:2]-a['predictions']
        beta=float(np.linalg.lstsq(res[:,0,None],res[:,1],rcond=None)[0][0]);np.testing.assert_allclose(beta,x['estimate'][0],rtol=1e-12,atol=1e-12)
        checks.append(dict(n=n,replication=r,coefficient_replay=beta,explicitly_reused_pilot=r<2))
    proto=c.read(p.RUN/'protocol.json')
    for group in ['source_sha256','input_sha256','protected_sha256']:
        assert all(c.sha(path)==expected for path,expected in proto[group].items()),group
    main=csv_rows(root/'main_results.csv')
    for n in [500,2000,8000]:
        errors=[x['mean_squared_coordinate_error'] for x in records if x['n']==n];rms=math.sqrt(math.fsum(errors)/30)
        row=next(x for x in main if x['dataset']=='housing' and int(x['n'])==n)
        np.testing.assert_allclose(rms,float(row['conditional_rms_difference']),rtol=1e-12,atol=1e-14)
        jack=[math.sqrt(math.fsum(errors[:i]+errors[i+1:])/29) for i in range(30)];center=math.fsum(jack)/30
        mcse=math.sqrt(29/30*math.fsum((x-center)**2 for x in jack))
        np.testing.assert_allclose(mcse,float(row['conditional_mcse']),rtol=1e-10,atol=1e-14)
    c.atomic(p.RUN/'prepromotion_verification.json',dict(passed=True,cases=90,replications_per_n=30,new_fits=84,reused_pilot_fits=6,all_original_Z_DDPM_choices_and_arrays_verified=True,
        all_mean_and_residual_choices_fixed=True,all_coefficient_independent_replays=checks,non_Housing_Remedy1_records_unchanged=True,original_sources_inputs_and_protected_files_unchanged=True,completed_unix=time.time()))


def finish():
    p.register_sources([Path(__file__),c.ROOT/'report.py',c.ROOT/'remedy1_original_ddpm_description_20261123.tex'])
    records=[c.read(p.RUN/'analysis'/f'{p.key(n,r)}.json') for n,r in p.CASES]
    coef,diag,zdiag,means,accuracy=summaries(records);root=build_tables(records,coef,diag,zdiag,means,accuracy)
    html_report(coef,diag,zdiag,means,accuracy);stage_draft(root);verify(records,root)
    c.atomic(p.RUN/'summary.json',dict(downstream=coef,response_diagnostics=diag,Z_diagnostics=zdiag,raw_conditional_mean=means,conditional_W1=accuracy))
    c.atomic(p.RUN/'ready_for_render.json',dict(ready=True,created_unix=time.time()))
    # Rendering and promotion are a separate reproducible final step.
    print('All90cases complete; staged tables and manuscript are ready for render verification.',flush=True)


if __name__=='__main__':finish()
