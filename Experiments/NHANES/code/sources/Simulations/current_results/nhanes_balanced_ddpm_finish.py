"""All coefficient/diagnostic/settings tables and a rendered report for balanced NHANES."""
import argparse
import math
from pathlib import Path
import shutil
import subprocess
import time
import zipfile
import numpy as np
from . import nhanes_balanced_ddpm_full30 as q
from . import conditional_diffusion_common as c
from .report import csv_rows,write_csv


def number(value,digits=5):
    value=float(value)
    if value!=0 and abs(value)<.0001:
        exponent=math.floor(math.log10(abs(value)));return f'{value/10**exponent:.3g}'+r'\times10^{'+str(exponent)+'}'
    return f'{value:.{digits}g}'


def table(headers,rows,caption,label,align=None):
    text=[r'\begin{table}[!h]',r'\centering\small',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{'+(align or 'l'+'r'*(len(headers)-1))+'}',r'\hline',' & '.join(headers)+r'\\',r'\hline']
    text += [' & '.join(map(str,row))+r'\\' for row in rows]
    text += [r'\hline',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}']
    return '\n'.join(text)+'\n'


def tables():
    assert c.read(q.RUN/'complete.json')['completed'];root=q.RUN/'tables';comparison=csv_rows(root/'nhanes_coefficient_comparison.csv');summary=csv_rows(root/'nhanes_coefficient_summary.csv')
    rms_path=root/'nhanes_observed.tex';rms_text=rms_path.read_text();rms_text=rms_text.replace(r'Empirical $W_1$ compares',r'The empirical $W_1$ column is for the standard joint DDPM and compares');rms_path.write_text(rms_text,encoding='utf-8')
    arms=['ordinary','conditional','calibrated','constrained_spline','constrained_nn'];rows=[];simple=[]
    for outcome in ['hdl','sbp']:
        for n in [500,2000,8000]:
            rr=[next(x for x in comparison if x['outcome']==outcome and int(x['n'])==n and x['arm']==arm) for arm in arms]
            rows.append([outcome.upper(),str(n)]+['$'+number(x['MSE'])+'$' for x in rr]);rows.append(['','']+['$('+number(x['MSE_MCSE'],3)+')$' for x in rr])
            simple.append([outcome.upper(),str(n),'$'+number(rr[0]['MSE'])+'$','$'+number(rr[1]['MSE'])+'$'])
            simple.append(['','','$('+number(rr[0]['MSE_MCSE'],3)+')$','$('+number(rr[1]['MSE_MCSE'],3)+')$'])
    caption=r'NHANES coefficient MSE at $m=20n$, averaged over 30 paired replicates. Each replicate averages the squared differences across two coefficient coordinates from the fitted real-training estimate. Parentheses contain Monte Carlo standard errors of the mean MSE across replicates. The two inspected pilot replicates are included; all replicates and diagnostic exceptions remain included. Only Remedy~1 changes in this experiment.'
    (root/'nhanes_coefficient_mse_all_methods.tex').write_text(table(['Outcome',r'$n$','No remedy','Remedy 1','Remedy 2','R3: Spline','R3: NN'],rows,caption,'tab:nhanes-balanced-mse-all'),encoding='utf-8')
    (root/'nhanes_coefficient_mse.tex').write_text(table(['Outcome',r'$n$','No remedy','Remedy 1'],simple,caption,'tab:nhanes-balanced-mse'),encoding='utf-8')
    records=[c.read(q.RUN/'analysis'/f'{q.p.key(*case)}.json') for case in q.p.CASES];flags=[];exceptions=[]
    for kind,stage in [('response_diagnostics','Conditional'),('Z_diagnostics',r'Marginal $Z$')]:
        for g in [1,2]:
            for n in [500,2000,8000]:
                rr=[x for x in records if x['g']==g and x['n']==n]
                tests=dict(MSE_gap=[x['replication'] for x in rr if x[kind]['mse_gap_percent']>5],W1_gap=[x['replication'] for x in rr if x[kind]['w1_gap_percent']>20],
                    CT=[x['replication'] for x in rr if x[kind]['ct']<x[kind]['ct_control_lower5']],matches=[x['replication'] for x in rr if x[kind]['tolerance_matches']/x[kind]['generated_records']>x[kind]['heldout_matches']/x[kind]['heldout_records']])
                exceptions.append(dict(outcome=q.p.OUTCOMES[g],n=n,component=kind,**tests));flags.append([stage,q.p.OUTCOMES[g].upper(),str(n)]+[str(len(tests[k]))+'/30' for k in ['MSE_gap','W1_gap','CT','matches']])
    c.atomic(q.RUN/'diagnostic_exceptions.json',exceptions)
    (root/'nhanes_diagnostic_exceptions.tex').write_text(table(['Component','Outcome',r'$n$',r'MSE gap $>5\%$',r'$W_1$ gap $>20\%$',r'$C_T$ below control','Match-rate excess'],flags,
        r'Counts of individual fitted models exceeding the declared descriptive controls. The MSE and $W_1$ gaps are $100(\mathrm{test}/\mathrm{train}-1)$. The $C_T$ control is the fifth percentile of independent-real control draws; match rates are compared with independent-real overlap at public recording tolerances. High positive $C_T$ is not penalized. These are operational checks, not a privacy guarantee. All cases remain in every result table.','tab:nhanes-balanced-exceptions','llrrrrr'),encoding='utf-8')
    # Give Z-only matches with their real-control denominator in the copyable table.
    zz=csv_rows(root/'nhanes_z_diagnostics_summary.csv');zr=[]
    for x in zz:zr.append([x['outcome'].upper(),x['n']]+[f'{float(x[k]):.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']]+[f"{float(x['ct']):.3f}",f"${x['tolerance_matches']}/600{{,}}000$",f"${x['heldout_matches']}/120{{,}}000$"])
    (root/'nhanes_z_diagnostics.tex').write_text(table(['Outcome',r'$n$','Train MSE','Test MSE',r'Train $W_1$',r'Test $W_1$',r'$C_T$','Approx. matches','Real-control matches'],zr,
        r'Marginal-$Z$ DDPM diagnostics over 30 fitted models per training size. HDL and SBP share each fitted model and use separate freshly generated samples. MSE predicts injected Gaussian noise over 200 steps and two noise draws. Matched $W_1$ uses three comparisons of 500 records per fit. $C_T$ uses the pinned published implementation on ten blocks of 2,000 generated records. Match counts concern $Z$ only; compare the generated and independent-real rates rather than treating them as complete-record copies.','tab:nhanes-balanced-Z'),encoding='utf-8')
    selections=c.read(q.RUN/'actual_balanced_settings.json')['settings'];settings=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            row=selections[f'g{g}_n{n}'];rc,zc=row['response_config'],row['Z_config']
            settings.append([q.p.OUTCOMES[g].upper(),str(n),str(row['Z_updates']),str(zc['dropout']),str(zc['weight_decay']),str(row['response_updates']),str(rc['dropout']),str(rc['weight_decay']),'Yes' if row['family']=='white' else 'No'])
    (root/'nhanes_generator_settings.tex').write_text(table(['Outcome',r'$n$',r'$Z$ updates',r'$Z$ dropout',r'$Z$ weight decay','Residual updates','Residual dropout','Residual weight decay','Joint whitening'],settings,
        r'Frozen balanced generator settings. All DDPMs use the original Gaussian-reference noise predictor plus learned correction, three width-64 SiLU layers, 200 cosine diffusion steps, AdamW with initial learning rate $0.001$, batch size 512, gradient norm cap 5, and a 4,000-update cosine learning-rate horizon. Sampling uses fixed-small reverse variance. Whitening is estimated from the real OOF residual triple and inverted after sampling; no coefficient target enters model fitting.','tab:nhanes-balanced-settings'),encoding='utf-8')
    means=[]
    for n in [500,2000,8000]:
        cfg=c.read(q.RUN/'selections_frozen.json')['means']['choices'][f'g1_n{n}']['boosted']['configs']
        assert cfg==c.read(q.RUN/'selections_frozen.json')['means']['choices'][f'g2_n{n}']['boosted']['configs']
        for j,name in enumerate(['BMI','Waist','Outcome']):
            x=cfg[j];means.append([str(n),name,str(x['max_iter']),str(x['learning_rate']),str(x['max_leaf_nodes']),str(x['min_samples_leaf']),str(x['l2_regularization'])])
    (root/'nhanes_generation_mean_settings.tex').write_text(table([r'$n$','Response','Iterations','Learning rate','Leaves','Min. leaf size',r'$L_2$ penalty'],means,
        r'Real-data boosted mean regressions used by the generator for both outcomes. The settings are unchanged from the original mean selection by three-split heldout prediction MSE. Five-fold OOF predictions form the residual fitting targets; generation adds the full-training fitted means. The downstream coefficient regressions retain their original separate settings.','tab:nhanes-balanced-means'),encoding='utf-8')
    extra=csv_rows(root/'nhanes_pilot_and_additional_results.csv');pilot=c.read(q.PILOT/'summary.json');rr=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            data={x['scope']:x for x in extra if x['outcome']==q.p.OUTCOMES[g] and int(x['n'])==n};pr=next(x for x in pilot if x['g']==g and x['n']==n)
            rr.append([q.p.OUTCOMES[g].upper(),str(n),'$'+number(pr['MSE'])+'$','$'+number(data['additional28']['MSE'])+'$','$'+number(data['all30']['MSE'])+'$'])
    (root/'nhanes_pilot_additional_results.tex').write_text(table(['Outcome',r'$n$','Selection pilot (2)','Additional cases (28)','All cases (30)'],rr,
        r'Coefficient MSE separating the two inspected selection-pilot replicates from the additional 28 runs after settings were frozen. All original datasets and earlier model diagnostics had been inspected during failure diagnosis; this table makes no claim of untouched-test hyperparameter selection. The complete 30-replicate averages include the pilot cases.','tab:nhanes-balanced-pilot-additional'),encoding='utf-8')
    old_moments=c.read(q.AUDIT/'moment_summary.json');old_errors=csv_rows(q.SOURCE/'tables/nhanes_coefficient_summary.csv');dependence=[];dep_rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            corr=[];real_corr=[];old_corr=[]
            for r in range(30):
                k=q.p.key(g,n,r)
                with np.load(q.RUN/'models'/k/'draws.npz') as draw,np.load(q.RUN/'inputs'/f'{k}.npz') as inp:residual=draw['release'][:,:3]-inp['release_mean']
                corr.append(np.corrcoef(residual.T))
                previous=c.read(q.AUDIT/'moments'/f'{k}.json')
                for name,destination in [('real_OOF',real_corr),('synthetic_raw',old_corr)]:
                    v=previous['stages'][name];cov=np.array(v['second_moment'])-np.outer(v['mean'],v['mean']);sd=np.sqrt(np.diag(cov));destination.append(cov/np.outer(sd,sd))
            old=next(x for x in old_moments if x['outcome']==q.p.OUTCOMES[g] and x['n']==n);before=next(x for x in old_errors if x['outcome']==q.p.OUTCOMES[g] and int(x['n'])==n);after=next(x for x in summary if x['outcome']==q.p.OUTCOMES[g] and int(x['n'])==n)
            real_matrix=np.mean(real_corr,0);old_matrix=np.mean(old_corr,0);new_matrix=np.mean(corr,0)
            row=dict(outcome=q.p.OUTCOMES[g],n=n,real_OOF_correlation=float(real_matrix[0,1]),original_generated_correlation=float(old_matrix[0,1]),balanced_generated_correlation=float(new_matrix[0,1]),original_MSE=float(before['MSE']),balanced_MSE=float(after['MSE']))
            for pair,label in [((0,2),'BMI_outcome'),((1,2),'waist_outcome')]:
                for matrix,name in [(real_matrix,'real'),(old_matrix,'original'),(new_matrix,'balanced')]:row[name+'_'+label+'_correlation']=float(matrix[pair])
            dependence.append(row);dep_rows.append([row['outcome'].upper(),str(n)]+[f"{row[x]:.4f}" for x in ['real_OOF_correlation','original_generated_correlation','balanced_generated_correlation']]+['$'+number(row['original_MSE'])+'$','$'+number(row['balanced_MSE'])+'$'])
    write_csv(root/'nhanes_residual_dependence_comparison.csv',dependence)
    (root/'nhanes_residual_dependence_comparison.tex').write_text(table(['Outcome',r'$n$','Real residual corr.','Original gen. corr.','Balanced gen. corr.','Original R1 MSE','Balanced R1 MSE'],dep_rows,
        r'BMI--waist residual correlations and downstream coefficient errors over the same 30 replicates. Real residuals use the OOF boosted means fitted for generation. Generated residuals subtract the corresponding fitted generation means from each released response. Correlations are calculated per fit and then averaged; they describe pooled residual dependence, not a known population conditional covariance. The MSE columns use the downstream coefficient procedure. This comparison checks whether the residual generator preserves the strong predictor dependence identified in the failure audit.','tab:nhanes-balanced-dependence'),encoding='utf-8')
    # Explicit coordinate note in the stand-alone conditional diagnostic caption.
    path=root/'nhanes_residual_diagnostics.tex';text=path.read_text();text=text.replace(r'\caption{',r'\caption{Selected groups use joint covariance whitening of the real OOF residual triple before diffusion; the transform is inverted during generation. ');path.write_text(text,encoding='utf-8')
    groups=[('NHANES: coefficient RMS',['nhanes_observed.tex']),('NHANES: coefficient MSE',['nhanes_coefficient_mse_all_methods.tex']),
        ('NHANES: joint and conditional generator diagnostics',['memorization_nhanes_combined.tex']),('NHANES: marginal Z diagnostics',['nhanes_z_diagnostics.tex']),
        ('NHANES: diagnostic exceptions',['nhanes_diagnostic_exceptions.tex']),('NHANES: frozen generator settings',['nhanes_generator_settings.tex','nhanes_generation_mean_settings.tex']),
        ('NHANES: pilot and additional runs',['nhanes_pilot_additional_results.tex']),('NHANES: residual dependence and coefficient errors',['nhanes_residual_dependence_comparison.tex'])]
    folder=q.RUN/'render';folder.mkdir(exist_ok=True)
    for x in (c.SIM.parent/'tmp/remedy1_ddpm_description_check').iterdir():
        if x.suffix in ['.pfb','.tfm','.fd']:shutil.copy2(x,folder/x.name)
    preamble=r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[letterpaper,landscape,margin=0.65in]{geometry}
\usepackage{amsmath,amssymb,booktabs}
\setlength{\emergencystretch}{2em}
\begin{document}
'''
    def body(prefix):return '\n'.join((r'\clearpage' if i else '')+'\n'+r'\section*{'+title+'}\n'+'\n'.join(r'\input{'+prefix+name+'}' for name in names) for i,(title,names) in enumerate(groups))
    for path,prefix in [(root/'all_tables.tex',''),(folder/'all_tables.tex','../tables/')]:path.write_text(preamble+body(prefix)+'\n\\end{document}\n',encoding='utf-8')
    with (folder/'compiler-output.txt').open('w',encoding='utf-8') as log:subprocess.run(['tectonic','-C','--keep-logs','--keep-intermediates','-o',str(folder),str(folder/'all_tables.tex')],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log=(folder/'all_tables.log').read_text(errors='replace');assert 'Overfull' not in log and 'undefined references' not in log,log[-4000:]
    shutil.copy2(folder/'all_tables.pdf',root/'all_tables.pdf')
    subprocess.run(['pdftoppm','-scale-to','1500','-png',str(root/'all_tables.pdf'),str(folder/'page')],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def audit():
    assert c.read(q.RUN/'complete.json')['completed']
    if not (q.RUN/'sampler_replay.json').exists():
        with (q.RUN/'sampler_replay.log').open('a',encoding='utf-8') as log:subprocess.run([c.GPU,'-u','-m','Simulations.current_results.nhanes_balanced_ddpm_audit'],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert c.read(q.RUN/'sampler_replay.json')['passed']


def package():
    root=q.RUN/'tables';qa=c.read(q.RUN/'visual_QA.json');assert qa['passed'] and qa['PDF_sha256']==c.sha(root/'all_tables.pdf')
    spec=c.read(q.RUN/'protocol.json')
    for name in ['source_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==h for path,h in spec[name].items()),name
    extras=[Path(__file__),c.ROOT/'nhanes_balanced_ddpm_audit.py',c.ROOT/'nhanes_balanced_ddpm_progress.py']
    for source in extras:shutil.copy2(source,q.RUN/'source_snapshot'/source.name)
    verification=c.read(q.RUN/'verification.json');verification.update(independent_sampler_replay=True,correct_whitening_inverse=True,all30_and_additional28_tables=True,diagnostic_exceptions_retained=True,
        original_Housing_and_other_methods_unchanged=True,PDF_visual_QA_passed=True,supplementary_sources={str(x):c.sha(x) for x in extras},completed_unix=time.time())
    c.atomic(q.RUN/'verification.json',verification)
    output=c.SIM.parent/'output/pdf/nhanes_balanced_ddpm_full30_tables.pdf';output.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/'all_tables.pdf',output)
    with zipfile.ZipFile(q.RUN/'all_results_and_tables.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['protocol.json','analysis_manifest.json','actual_balanced_settings.json','selections_frozen.json','selection_provenance.txt','summary.json','verification.json','sampler_replay.json','diagnostic_exceptions.json','visual_QA.json','complete.json']:
            archive.write(q.RUN/name,name)
        if (q.RUN/'reporting_fix.json').exists():archive.write(q.RUN/'reporting_fix.json','reporting_fix.json')
        for path in (q.RUN/'source_snapshot_before_reporting_fix').glob('*.py'):archive.write(path,str(path.relative_to(q.RUN)))
        for directory in ['tables','source_snapshot']:
            for path in (q.RUN/directory).iterdir():
                if path.suffix in ['.tex','.csv','.pdf','.py']:archive.write(path,str(path.relative_to(q.RUN)))
        for name in ['protocol.json','summary.json','complete.json']:archive.write(q.PILOT/name,'selection_pilot/'+name)
    with zipfile.ZipFile(q.RUN/'all_results_and_tables.zip') as archive:assert archive.testzip() is None
    c.atomic(q.RUN/'final_complete.json',dict(passed=True,response_cases=180,Z_models=90,PDF=str(output),results_bundle=str(q.RUN/'all_results_and_tables.zip'),current_manuscript_tables_not_replaced=True,completed_unix=time.time()))
    print('Balanced full30 tables and PDF packaged.',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['audit','tables','package']);args=parser.parse_args();globals()[args.phase]()


if __name__=='__main__':main()
