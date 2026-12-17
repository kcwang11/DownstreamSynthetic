"""NHANES tables on4000-record test comparisons, keeping selected coefficient results."""
import argparse
import difflib
import shutil
import subprocess
import time
import numpy as np
from . import nhanes_w1_4000 as a
from . import conditional_diffusion_common as c
from .report import csv_rows,write_csv


def summary():
    records=[c.read(a.RUN/'cases'/f'{a.key(*case)}.json') for case in a.CASES];rows=[]
    for g in [1,2]:
        for n in [500,2000,8000]:
            rr=[d for d in records if d['g']==g and d['n']==n];assert len(rr)==30
            for family in ['joint_ddpm','conditional','Z_DDPM']:
                tw=[d['components'][family]['train_w1'] for d in rr];vw=[d['components'][family]['test_w1'] for d in rr]
                rows.append(dict(outcome=a.prior.p.OUTCOMES[g],n=n,family=family,models=30,train_records=min(n,4000),test_records=4000,W1_generated_records=4000,draws=3,train_w1=float(np.mean(tw)),test_w1=float(np.mean(vw)),train_w1_MCSE=float(np.std(tw,ddof=1)/np.sqrt(30)),test_w1_MCSE=float(np.std(vw,ddof=1)/np.sqrt(30))))
    return records,rows


def replace_caption(text,caption):return '\n'.join(r'\caption{'+caption+'}' if line.startswith(r'\caption{') else line for line in text.splitlines())+'\n'


def tables():
    assert c.read(a.RUN/'computation_complete.json')['passed'];records,rows=summary();root=a.RUN/'tables';root.mkdir(exist_ok=True);changes=[]
    write_csv(root/'nhanes_full4000_W1_summary.csv',rows);c.atomic(a.RUN/'summary.json',rows)
    flat=[]
    for row in records:
        for family,value in row['components'].items():flat.append(dict(outcome=row['outcome'],n=row['n'],replication=row['replication'],family=family,train_records=row['train_records'],test_records=4000,generated_records_per_comparison=4000,train_w1=value['train_w1'],test_w1=value['test_w1']))
    write_csv(root/'nhanes_full4000_W1_models.csv',flat)
    old_summary=c.read(a.SOURCE/'summary.json');diagnostics=[]
    for family,name in [('conditional','response_diagnostics'),('Z_DDPM','Z_diagnostics')]:
        for previous in old_summary[name]:
            row=dict(previous);full=next(x for x in rows if x['outcome']==row['outcome'] and x['n']==row['n'] and x['family']==family)
            row.update(family=family,legacy500_train_w1=row['train_w1'],legacy500_test_w1=row['test_w1'],legacy500_w1_gap_percent=row['w1_gap_percent'])
            row.update(full);row['w1_gap_percent']='';row['models_W1_gap_above20']='';row['W1_gap_control']='Earlier matched500controls retained separately;not applied to full-size comparisons.'
            for k in ['train_mse','test_mse','ct','tolerance_matches','generated_records','heldout_records']:assert row[k]==previous[k]
            diagnostics.append(row)
    fields=list(dict.fromkeys(k for d in diagnostics for k in d));write_csv(root/'nhanes_full4000_R1_Z_diagnostics.csv',[{k:d.get(k,'') for k in fields} for d in diagnostics])
    shutil.copy2(a.SOURCE/'diagnostic_exceptions.json',a.RUN/'diagnostic_exceptions.json')
    shutil.copy2(a.SOURCE/'tables/nhanes_diagnostic_exceptions.tex',root/'nhanes_retained_diagnostic_exceptions.tex')
    ex=root/'nhanes_retained_diagnostic_exceptions.tex';text=ex.read_text();text=text.replace(r'\caption{',r'\caption{These are the retained per-fit controls from the selected model experiment; the $W_1$ gap column concerns the earlier equal-size 500-record comparisons. ');ex.write_text(text,encoding='utf8')
    original_main=csv_rows(a.SOURCE/'tables/nhanes_coefficient_comparison.csv');write_csv(root/'nhanes_coefficient_comparison.csv',original_main)
    for name in ['nhanes_coefficient_summary.csv','nhanes_coefficient_mse_all_methods.tex','nhanes_coefficient_mse.tex','nhanes_pilot_additional_results.tex','nhanes_generator_settings.tex','nhanes_generation_mean_settings.tex']:
        source=a.SOURCE/'tables'/name
        if source.exists():shutil.copy2(source,root/name)
    source=a.SOURCE/'tables/nhanes_observed.tex';lines=source.read_text().splitlines();outcome=None
    for i,line in enumerate(lines):
        if 'HDL cholesterol' in line:outcome='hdl'
        if 'Systolic blood pressure' in line:outcome='sbp'
        if outcome and any(line.startswith(str(n)+' &') for n in [500,2000,8000]):
            cells=line.split(' & ');n=int(cells[0]);row=next(x for x in rows if x['outcome']==outcome and x['n']==n and x['family']=='joint_ddpm');before=cells[1];cells[1]=f"{row['test_w1']:.4f}";changes.append(dict(table='main',outcome=outcome,n=n,field='joint_test_W1',old=before,new=cells[1]));lines[i]=' & '.join(cells)
            cells=lines[i+1].split(' & ');before=cells[1];cells[1]=f"({row['test_w1_MCSE']:.4f})";changes.append(dict(table='main',outcome=outcome,n=n,field='joint_W1_MCSE',old=before,new=cells[1]));lines[i+1]=' & '.join(cells)
    text=replace_caption('\n'.join(lines),r'NHANES, 30 replications at each training size $n$. Empirical $W_1$ is for the standard joint DDPM and compares all 4,000 held-out real observations with 4,000 generated observations, averaged over three generated subsets per fit. The reference records, generated selections, and joint test values are exactly the same as in the updated diagnostic table. Coefficient columns give RMS differences from $\widehat\beta_n$ over replications and both coefficient coordinates at $m=20n$, using No remedy, conditional generation (R1), calibration (R2), and constrained spline or neural regression (R3). Monte Carlo standard errors appear in parentheses. The selected balanced Remedy~1 models and every coefficient result are unchanged.')
    (root/source.name).write_text(text,encoding='utf8')
    source=a.SOURCE/'tables/memorization_nhanes_combined.tex';lines=source.read_text().splitlines();family=None
    for i,line in enumerate(lines):
        if '{Joint DDPM}' in line:family='joint_ddpm'
        if '{Remedy 1:' in line:family='conditional'
        if family and line.startswith(('HDL &','SBP &')):
            cells=line.split(' & ');outcome=cells[0].lower();n=int(cells[1]);row=next(x for x in rows if x['outcome']==outcome and x['n']==n and x['family']==family)
            for j,k in [(4,'train_w1'),(5,'test_w1')]:
                before=cells[j];cells[j]=f'{row[k]:.4f}';changes.append(dict(table='diagnostic',outcome=outcome,n=n,family=family,field=k,old=before,new=cells[j]))
            lines[i]=' & '.join(cells)
    text=replace_caption('\n'.join(lines),r'NHANES diagnostics over 30 fitted models per outcome and training size. Each test $W_1$ uses all 4,000 dedicated held-out real records and 4,000 generated records, averaged over three generated subsets. Training $W_1$ uses all $n$ distinct training records when $n<4{,}000$ and 4,000 distinct training records otherwise, with uniform empirical weights. The joint and conditional models use the same real reference and generated-index selections. The joint test values also appear in the main results table. At $n=500$ and $n=2{,}000$, unequal real-sample sizes prevent applying the earlier matched-size gap control to these differences. Denoising MSE, $C_T$, and approximate matches are unchanged. MSE predicts injected Gaussian noise over 200 diffusion steps; the joint DDPM noises all 21 coordinates, while Remedy~1 noises the three OOF response residual coordinates given real $Z$, with joint covariance whitening for the selected groups. Match counts pool 600,000 complete generated records per row. Earlier equal-size 500-record comparisons are retained separately.')
    (root/source.name).write_text(text,encoding='utf8');shutil.copy2(source,root/'nhanes_matched500_legacy_diagnostics.tex')
    source=a.SOURCE/'tables/nhanes_z_diagnostics.tex';lines=source.read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith(('HDL &','SBP &')):
            cells=line.split(' & ');outcome=cells[0].lower();n=int(cells[1]);row=next(x for x in rows if x['outcome']==outcome and x['n']==n and x['family']=='Z_DDPM')
            for j,k in [(4,'train_w1'),(5,'test_w1')]:
                before=cells[j];cells[j]=f'{row[k]:.4f}';changes.append(dict(table='Z',outcome=outcome,n=n,field=k,old=before,new=cells[j]))
            lines[i]=' & '.join(cells)
    text=replace_caption('\n'.join(lines),r'NHANES marginal-$Z$ DDPM diagnostics over 30 fitted models per training size. HDL and SBP share each fitted marginal model and use their separate saved generated samples. Test $W_1$ uses all 4,000 held-out covariate rows and 4,000 generated covariate rows, averaged over three generated subsets. Training $W_1$ uses $\min(n,4{,}000)$ distinct training rows with uniform empirical weights. The normalized Euclidean ground distance is unchanged. Smaller-$n$ training and test empirical sample sizes differ, so their raw W1 difference is descriptive. Denoising MSE, $C_T$, and recording-tolerance matches are unchanged. Generated-$Z$ overlap is compared with independent-real overlap and does not count complete-record copies.')
    (root/source.name).write_text(text,encoding='utf8');shutil.copy2(source,root/'nhanes_Z_matched500_legacy_diagnostics.tex')
    # Keep all non-W1 cells exactly as in the selected result files.
    for name,indices in [('nhanes_observed.tex',[1]),('memorization_nhanes_combined.tex',[4,5]),('nhanes_z_diagnostics.tex',[4,5])]:
        before=[x.split(' & ') for x in (a.SOURCE/'tables'/name).read_text().splitlines() if ' & ' in x];after=[x.split(' & ') for x in (root/name).read_text().splitlines() if ' & ' in x];assert len(before)==len(after)
        for left,right in zip(before,after):
            assert len(left)==len(right)
            for j in range(len(left)):
                if j not in indices:assert left[j]==right[j],(name,left,right)
    c.atomic(a.RUN/'table_changes.json',dict(changes=changes,caption_changes='Explain full4000heldout comparisons,three generated subsets,and min(n,4000)training sizes. All coefficient values,native MSE,CT,match counts,labels,and layouts are unchanged.'))
    diffs=[]
    for name in ['nhanes_observed.tex','memorization_nhanes_combined.tex','nhanes_z_diagnostics.tex']:diffs.extend(difflib.unified_diff((a.SOURCE/'tables'/name).read_text().splitlines(True),(root/name).read_text().splitlines(True),fromfile='previous/'+name,tofile='full4000/'+name))
    (a.RUN/'writing_changes.diff').write_text(''.join(diffs),encoding='utf8')
    render=a.RUN/'render';render.mkdir(exist_ok=True)
    for path in (c.SIM.parent/'tmp/remedy1_ddpm_description_check').iterdir():
        if path.suffix in ['.pfb','.tfm','.fd']:shutil.copy2(path,render/path.name)
    groups=[('NHANES: coefficient RMS and joint W1','nhanes_observed.tex'),('NHANES: W1 using 4,000 records','memorization_nhanes_combined.tex'),('NHANES: marginal Z diagnostics','nhanes_z_diagnostics.tex'),('Earlier 500-record comparisons: full records','nhanes_matched500_legacy_diagnostics.tex'),('Earlier 500-record comparisons: marginal Z','nhanes_Z_matched500_legacy_diagnostics.tex'),('Retained per-fit diagnostic controls','nhanes_retained_diagnostic_exceptions.tex')]
    preamble='\\documentclass[11pt]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage{lmodern}\n\\usepackage[letterpaper,landscape,margin=0.65in]{geometry}\n\\usepackage{amsmath,amssymb,booktabs}\n\\setlength{\\emergencystretch}{2em}\n\\begin{document}\n'
    for path,prefix in [(root/'all_tables.tex',''),(render/'all_tables.tex','../tables/')]:
        body='\n'.join((r'\clearpage'+'\n' if i else '')+r'\section*{'+title+'}\n'+(r'\begingroup\renewcommand{\label}[1]{}'+'\n' if i>=3 else '')+r'\input{'+prefix+name+'}\n'+(r'\endgroup'+'\n' if i>=3 else '') for i,(title,name) in enumerate(groups));path.write_text(preamble+body+'\\end{document}\n',encoding='utf8')
    with (render/'compiler-output.txt').open('w',encoding='utf8') as log:subprocess.run(['tectonic','-C','--keep-logs','--keep-intermediates','-o',str(render),str(render/'all_tables.tex')],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log=(render/'all_tables.log').read_text(errors='replace');assert 'Overfull' not in log and 'multiply defined' not in log,log[-2500:]
    shutil.copy2(render/'all_tables.pdf',root/'all_tables.pdf');subprocess.run(['pdftoppm','-scale-to','1500','-png',str(root/'all_tables.pdf'),str(render/'page')],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));c.atomic(a.RUN/'tables_complete.json',dict(passed=True,completed_unix=time.time()));print('NHANES4000tables and page renders generated.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['tables']);args=parser.parse_args();tables()
