"""Tables for full-size Housing empirical W1; all non-W1 entries are preserved."""
import argparse
import difflib
from pathlib import Path
import shutil
import subprocess
import time
import zipfile
import numpy as np
from . import housing_w1_5000 as a
from . import conditional_diffusion_common as c
from .report import csv_rows,write_csv


def tables():
    assert c.read(a.RUN/'computation_complete.json')['passed'];root=a.RUN/'tables';root.mkdir(exist_ok=True)
    rows=[c.read(a.RUN/'cases'/f'{a.key(n,r)}.json') for n,r in a.CASES];summary=[];changes=[]
    for family in ['joint_ddpm','conditional','Z_DDPM']:
        for n in [500,2000,8000]:
            rr=[x for x in rows if x['n']==n];tw=[d['components'][family]['train_w1'] for d in rr];vw=[d['components'][family]['test_w1'] for d in rr]
            summary.append(dict(n=n,family=family,models=30,train_real_records=min(n,5000),test_real_records=5000,generated_records=5000,draws=3,train_w1=float(np.mean(tw)),test_w1=float(np.mean(vw)),train_w1_MCSE=float(np.std(tw,ddof=1)/np.sqrt(30)),test_w1_MCSE=float(np.std(vw,ddof=1)/np.sqrt(30))))
    write_csv(root/'housing_full5000_W1_summary.csv',summary)
    flat=[]
    for row in rows:
        for family,value in row['components'].items():flat.append(dict(n=row['n'],replication=row['replication'],family=family,train_real_records=row['real_train_records'],test_real_records=5000,generated_records=5000,train_w1=value['train_w1'],test_w1=value['test_w1']))
    write_csv(root/'housing_full5000_W1_models.csv',flat)
    previous=c.read(a.SOURCE/'summary.json');diagnostics=[]
    for old in previous['response_diagnostics']+previous['Z_diagnostics']:
        row=dict(old);full=next(x for x in summary if x['family']==old['family'] and x['n']==old['n'])
        row.update(legacy500_train_w1=old['train_w1'],legacy500_test_w1=old['test_w1'],legacy500_w1_gap_percent=old['w1_gap_percent'],legacy500_models_W1_gap_above20=old['models_W1_gap_above20'])
        row.update({k:v for k,v in full.items() if k!='generated_records'});row['W1_generated_records']=5000;row['w1_gap_percent']='';row['models_W1_gap_above20']='';row['W1_gap_control']='Earlier matched500control retained separately;not applied to the full-size comparisons.'
        for k in ['train_mse','test_mse','ct','tolerance_matches','generated_records','heldout_records']:assert row[k]==old[k]
        diagnostics.append(row)
    fields=list(dict.fromkeys(k for row in diagnostics for k in row));write_csv(root/'housing_full5000_diagnostics.csv',[{k:r.get(k,'') for k in fields} for r in diagnostics])
    main=csv_rows(a.SOURCE/'tables/main_results.csv')
    for row in main:
        if row['dataset']=='housing':
            full=next(x for x in summary if x['family']=='joint_ddpm' and x['n']==int(row['n']));row['joint_w1']=full['test_w1'];row['joint_w1_mcse']=full['test_w1_MCSE']
    write_csv(root/'main_results.csv',main);shutil.copy2(a.SOURCE/'tables/coefficient_raw.csv',root/'coefficient_raw.csv')
    shutil.copy2(a.SOURCE/'tables/housing_diagnostics_summary.csv',root/'housing_matched500_legacy_diagnostics.csv');shutil.copy2(a.SOURCE/'tables/housing_z_summary.csv',root/'housing_Z_matched500_legacy_diagnostics.csv')
    full_caption=r'Housing DDPM overfitting and memorization diagnostics over 30 fitted models at each training size. Each test $W_1$ uses all 5,000 held-out real records and 5,000 generated records, averaged over three generated subsets. Training $W_1$ uses all $n$ distinct training records when $n<5{,}000$ and 5,000 distinct training records otherwise; empirical weights are uniform and training records are not resampled. The joint and conditional models use the same real reference and the same generated-index selections; the joint test values are also used in the main results table. At $n=500$ and $n=2{,}000$, unequal real-sample sizes prevent interpreting the raw train/test difference using the earlier matched-size gap control. Denoising MSE, $C_T$, and approximate-match counts are unchanged. MSE predicts injected Gaussian noise; the joint model noises all five variables and Remedy~1 noises only the two response residuals given real $Z$. Match counts pool 600,000 complete generated records per row. Earlier equal-size 500-record diagnostics are retained separately.'
    source=a.SOURCE/'tables/memorization_housing_combined.tex';original=source.read_text();lines=original.splitlines();family=None
    for i,line in enumerate(lines):
        if '{Joint DDPM}' in line:family='joint_ddpm'
        if '{Remedy 1:' in line:family='conditional'
        if family and any(line.startswith(str(n)+' &') for n in [500,2000,8000]):
            cells=line.split(' & ');n=int(cells[0]);row=next(x for x in summary if x['family']==family and x['n']==n)
            for j,name in [(3,'train_w1'),(4,'test_w1')]:
                before=cells[j];cells[j]=f'{row[name]:.4f}';changes.append(dict(table='diagnostic',family=family,n=n,field=name,old=before,new=cells[j]))
            lines[i]=' & '.join(cells)
        if line.startswith(r'\caption{'):lines[i]=r'\caption{'+full_caption+'}'
    (root/source.name).write_text('\n'.join(lines)+'\n',encoding='utf8');shutil.copy2(source,root/'memorization_housing_matched500_legacy.tex')
    source=a.SOURCE/'tables/housing_z_diagnostics.tex';lines=source.read_text().splitlines()
    for i,line in enumerate(lines):
        if any(line.startswith(str(n)+' &') for n in [500,2000,8000]):
            cells=line.split(' & ');n=int(cells[0]);row=next(x for x in summary if x['family']=='Z_DDPM' and x['n']==n)
            for j,name in [(3,'train_w1'),(4,'test_w1')]:
                before=cells[j];cells[j]=f'{row[name]:.4f}';changes.append(dict(table='Z',n=n,field=name,old=before,new=cells[j]))
            lines[i]=' & '.join(cells)
        if line.startswith(r'\caption{'):lines[i]=r'\caption{Marginal Housing $Z$-DDPM diagnostics over 30 fits per training size. Test $W_1$ uses all 5,000 real reference covariate rows and 5,000 generated covariate rows, averaged over three generated subsets. Training $W_1$ uses $\min(n,5{,}000)$ distinct training rows with uniform empirical weights. The original normalized Euclidean ground distance is unchanged. The smaller-$n$ training and test empirical sample sizes differ, so their raw W1 gap is descriptive. Denoising MSE, $C_T$, and recording-tolerance matches are unchanged. Generated-$Z$ matches are compared with independent-real overlap and are not complete-record copies.}'
    (root/source.name).write_text('\n'.join(lines)+'\n',encoding='utf8');shutil.copy2(source,root/'housing_z_matched500_legacy.tex')
    source=a.SOURCE/'tables/housing_observed.tex';lines=source.read_text().splitlines()
    for i,line in enumerate(lines):
        if any(line.startswith(str(n)+' &') for n in [500,2000,8000]):
            cells=line.split(' & ');n=int(cells[0]);row=next(x for x in summary if x['family']=='joint_ddpm' and x['n']==n);before=cells[1];cells[1]=f"{row['test_w1']:.4f}";changes.append(dict(table='main',n=n,field='joint_test_w1',old=before,new=cells[1]));lines[i]=' & '.join(cells)
            cells=lines[i+1].split(' & ');before=cells[1];cells[1]=f"({row['test_w1_MCSE']:.4f})";changes.append(dict(table='main',n=n,field='joint_W1_MCSE',old=before,new=cells[1]));lines[i+1]=' & '.join(cells)
        if line.startswith(r'\caption{'):lines[i]=r'\caption{California Housing, 30 replications at each training size $n$. Empirical $W_1$ is for the joint DDPM and compares 5,000 generated and 5,000 held-out real observations, averaged over three generated subsets per fit. It uses exactly the same reference, generated selections, and test values as the full-size diagnostic table. Coefficient columns give RMS differences from $\widehat\beta_n$ at $m=20n$, using No remedy, conditional generation (R1), calibration (R2), and constrained spline or neural regression (R3). Monte Carlo standard errors appear in parentheses. All fitted models and coefficient results are unchanged.}'
    (root/source.name).write_text('\n'.join(lines)+'\n',encoding='utf8')
    shutil.copy2(a.SOURCE/'tables/housing_coefficient_mse.tex',root/'housing_coefficient_mse.tex')
    # Record exact text/numeric changes, including the expanded captions.
    diffs=[]
    for name in ['housing_observed.tex','memorization_housing_combined.tex','housing_z_diagnostics.tex']:
        diffs.extend(difflib.unified_diff((a.SOURCE/'tables'/name).read_text().splitlines(True),(root/name).read_text().splitlines(True),fromfile='previous/'+name,tofile='full5000/'+name))
    (a.RUN/'writing_changes.diff').write_text(''.join(diffs),encoding='utf8');c.atomic(a.RUN/'table_changes.json',dict(changes=changes,caption_changes=['Main: common5000reference and exact diagnostic equality;Diagnostic:5000test/min(n,5000)train and unequal-size interpretation;Z:the same5000protocol.'],unchanged='All fitted models, coefficients, native denoisingMSE,C_T,match counts,labels and table layouts. Earlier500tables copied unchanged.'))
    # Verify that only the intended numeric cells changed.
    for name,indices in [('housing_observed.tex',[1]),('memorization_housing_combined.tex',[3,4]),('housing_z_diagnostics.tex',[3,4])]:
        before=[line for line in (a.SOURCE/'tables'/name).read_text().splitlines() if ' & ' in line];after=[line for line in (root/name).read_text().splitlines() if ' & ' in line];assert len(before)==len(after)
        for left,right in zip(before,after):
            aa,bb=left.split(' & '),right.split(' & ');assert len(aa)==len(bb)
            for j in range(len(aa)):
                if j not in indices:assert aa[j]==bb[j],(name,left,right)
    c.atomic(a.RUN/'summary.json',summary)
    render=a.RUN/'render';render.mkdir(exist_ok=True)
    for file in (c.SIM.parent/'tmp/remedy1_ddpm_description_check').iterdir():
        if file.suffix in ['.pfb','.tfm','.fd']:shutil.copy2(file,render/file.name)
    groups=[('Housing: results with full-size W1','housing_observed.tex'),('Housing: full-size W1 diagnostics','memorization_housing_combined.tex'),('Housing: full-size marginal Z diagnostics','housing_z_diagnostics.tex'),('Earlier equal-size comparisons: full records','memorization_housing_matched500_legacy.tex'),('Earlier equal-size comparisons: marginal Z','housing_z_matched500_legacy.tex')]
    preamble='\\documentclass[11pt]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage{lmodern}\n\\usepackage[letterpaper,landscape,margin=0.65in]{geometry}\n\\usepackage{amsmath,amssymb,booktabs}\n\\setlength{\\emergencystretch}{2em}\n\\begin{document}\n'
    for path,prefix in [(root/'all_tables.tex',''),(render/'all_tables.tex','../tables/')]:
        body='\n'.join((r'\clearpage'+'\n' if i else '')+r'\section*{'+title+'}\n'+(r'\begingroup\renewcommand{\label}[1]{}'+'\n' if i>=3 else '')+r'\input{'+prefix+name+'}\n'+(r'\endgroup'+'\n' if i>=3 else '') for i,(title,name) in enumerate(groups));path.write_text(preamble+body+'\\end{document}\n',encoding='utf8')
    with (render/'compiler-output.txt').open('w',encoding='utf8') as log:subprocess.run(['tectonic','-C','--keep-logs','--keep-intermediates','-o',str(render),str(render/'all_tables.tex')],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log=(render/'all_tables.log').read_text(errors='replace');assert 'Overfull' not in log and 'multiply defined' not in log,log[-2500:]
    shutil.copy2(render/'all_tables.pdf',root/'all_tables.pdf');subprocess.run(['pdftoppm','-scale-to','1500','-png',str(root/'all_tables.pdf'),str(render/'page')],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    c.atomic(a.RUN/'tables_complete.json',dict(passed=True,completed_unix=time.time()));print('Tables and page images generated.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['tables']);args=parser.parse_args();tables()
