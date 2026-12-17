"""Render regenerated full30 tables,then promote the verified Housing change."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile
import numpy as np
from . import housing_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .report import csv_rows,main as main_tables


def render():
    assert c.read(p.RUN/'prepromotion_verification.json')['passed']
    p.register_sources([Path(__file__),c.ROOT/'housing_ddpm_full30_sampler_audit.py',c.ROOT/'housing_ddpm_full30_progress.py'])
    if not (p.RUN/'sampler_replay.json').exists():
        with (p.RUN/'sampler_replay.log').open('a',encoding='utf-8') as log:
            subprocess.run([c.GPU,'-u','-m','Simulations.current_results.housing_ddpm_full30_sampler_audit'],cwd=c.SIM.parent,stdout=log,stderr=subprocess.STDOUT,
                check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    root=p.RUN/'tables';folder=p.RUN/'render';folder.mkdir(exist_ok=True)
    font_source=c.SIM.parent/'tmp/remedy1_ddpm_description_check'
    for path in font_source.iterdir():
        if path.suffix in ['.pfb','.tfm','.fd']:shutil.copy2(path,folder/path.name)
    preamble=r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath,amssymb,booktabs,setspace}
\setstretch{1.05}
\setlength{\parskip}{0.3em}
\setlength{\emergencystretch}{2em}
\begin{document}
'''
    groups=[('Housing: coefficient agreement',['housing_observed.tex','housing_coefficient_mse.tex']),
        ('Housing: generator diagnostics',['memorization_housing_combined.tex','housing_z_diagnostics.tex']),
        ('Housing: conditional accuracy',['housing_conditional_accuracy.tex']),
        ('NHANES: retained coefficient results',['nhanes_observed.tex']),
        ('NHANES: retained generator diagnostics',['memorization_nhanes_combined.tex'])]
    def body(prefix):
        return '\n'.join((r'\clearpage' if i else '')+'\n'+r'\section*{'+title+'}\n'+'\n'.join(r'\input{'+prefix+name+'}' for name in names) for i,(title,names) in enumerate(groups))
    (root/'all_tables.tex').write_text(preamble+body('')+'\n\\end{document}\n',encoding='utf-8')
    (folder/'all_tables.tex').write_text(preamble+body('../tables/')+'\n\\end{document}\n',encoding='utf-8')
    with (folder/'compiler-output.txt').open('w',encoding='utf-8') as log:
        subprocess.run(['tectonic','-C','--keep-logs','--keep-intermediates','-o',str(folder),str(folder/'all_tables.tex')],cwd=c.SIM.parent,
            stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log=(folder/'all_tables.log').read_text(errors='replace');assert 'Overfull' not in log and 'undefined references' not in log,log[-2000:]
    shutil.copy2(folder/'all_tables.pdf',root/'current_tables.pdf')
    print('Table PDF compiled; render its pages and write visual_QA.json before promotion.',flush=True)


def promote():
    root=p.RUN/'tables';active=c.ROOT/'run_v1/tables'
    assert c.read(p.RUN/'prepromotion_verification.json')['passed'] and c.read(p.RUN/'sampler_replay.json')['passed']
    qa=c.read(p.RUN/'visual_QA.json');assert qa['passed'] and qa['PDF_sha256']==c.sha(root/'current_tables.pdf')
    if (p.RUN/'promotion_complete.json').exists():print('Already promoted.',flush=True);return
    proto=c.read(p.RUN/'protocol.json')
    for group in ['source_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==v for path,v in proto[group].items()),group
    before=csv_rows(p.RUN/'before/coefficient_raw.csv');expected=csv_rows(root/'main_results.csv')
    untouched=lambda x:not (x['dataset']=='housing' and x['method']=='conditional')
    assert [x for x in csv_rows(root/'coefficient_raw.csv') if untouched(x)]==[x for x in before if untouched(x)]
    backup=p.RUN/'production_before';backup.mkdir(exist_ok=True)
    for source in [c.SIM.parent/'current_working_draft.tex',c.SIM.parent/'CURRENT_RESULTS.txt',c.ROOT/'current_remedy1_manifest.json',c.ROOT/'README.txt',
            *[x for x in active.iterdir() if x.is_file() and x.suffix in ['.csv','.tex','.html','.pdf']]]:shutil.copy2(source,backup/source.name)
    for path in root.iterdir():
        if path.suffix in ['.csv','.tex','.pdf']:shutil.copy2(path,active/path.name)
    for dest,source in [('memorization_observed.tex','memorization_housing_combined.tex'),('conditional_memorization_observed.tex','memorization_nhanes_combined.tex'),
            ('conditional_structure_tables.tex','all_tables.tex'),('conditional_structure_tables.pdf','current_tables.pdf')]:shutil.copy2(active/source,active/dest)
    (active/'memorization.tex').write_text((root/'memorization_housing_combined.tex').read_text()+'\n'+(root/'memorization_nhanes_combined.tex').read_text(),encoding='utf-8')
    shutil.copy2(p.RUN/'report.html',active/'results.html');shutil.copy2(p.RUN/'staged_current_working_draft.tex',c.SIM.parent/'current_working_draft.tex')
    manifest=dict(run=str(p.RUN),scope='Housing: original DDPM-generated Z plus boosted residual conditional DDPM,30replicates per n,m20n. NHANES and all other remedies retained unchanged.',
        result_overrides=str(p.RUN/'result_overrides.json'),result_overrides_sha256=c.sha(p.RUN/'result_overrides.json'),selections=str(p.RUN/'selections_frozen.json'),
        selections_sha256=c.sha(p.RUN/'selections_frozen.json'),selection_scope='Housing only',retained_NHANES_run=str(p.BASE),scientific_checks=str(p.RUN/'prepromotion_verification.json'),
        independent_audit=str(p.RUN/'sampler_replay.json'),promoted_unix=time.time())
    c.atomic(c.ROOT/'current_remedy1_manifest.json',manifest)
    # Exercise the ordinary rebuild entry point using the new active manifest.
    main_tables();assert csv_rows(active/'main_results.csv')==expected
    assert [x for x in csv_rows(active/'coefficient_raw.csv') if untouched(x)]==[x for x in before if untouched(x)]
    assert (active/'nhanes_observed.tex').read_bytes()==(p.RUN/'before/nhanes_observed.tex').read_bytes()
    assert (active/'memorization_nhanes_combined.tex').read_bytes()==(p.RUN/'before/memorization_nhanes_combined.tex').read_bytes()
    output=c.SIM.parent/'output/pdf';output.mkdir(parents=True,exist_ok=True)
    for name in ['current_results_tables.pdf','housing_original_ddpm_full30_tables.pdf']:shutil.copy2(root/'current_tables.pdf',output/name)
    message=f'''Current results: Housing original residual DDPM, 30 replicates per n.

Housing Remedy 1 fits a marginal Z DDPM, boosted real-data means, and a joint
conditional DDPM on five-fold OOF additive residuals. Both DDPMs retain the
original Gaussian-reference prediction plus learned correction. Z is newly
generated by the fitted DDPM; empirical Z rows are not resampled.
Training sizes 500/2000/8000; m=20n; 30 original paired replicates each.
Six original pilot fits are explicitly reused and 84 fits are new.
No retuning or filtering uses final coefficients or reporting diagnostics.

Housing mean-prediction gaps are descriptive. The absolute joint-W1 fidelity
target has been dropped. Native denoising losses and raw generated-mean
prediction losses are labeled separately. The conditional-W1 reference is
a local empirical approximation and does not verify population A5a.

NHANES coefficients and diagnostics, and all non-Remedy-1 methods, are unchanged.
Targets are paired real-training estimates, not known population coefficients.

Active run: {p.RUN}
Results: Simulations/current_results/run_v1/tables/results.html
Tables: Simulations/current_results/run_v1/tables/housing_observed.tex
MSEs: Simulations/current_results/run_v1/tables/housing_coefficient_mse.tex
Diagnostics: memorization_housing_combined.tex and housing_z_diagnostics.tex
PDF: output/pdf/current_results_tables.pdf
Exact edits: {p.RUN/'writing_changes.diff'}
Original previous production files: {backup}
Rebuild: python -m Simulations.current_results.report
'''
    for path in [c.SIM.parent/'CURRENT_RESULTS.txt',c.ROOT/'README.txt']:path.write_text(message,encoding='utf-8')
    c.atomic(p.RUN/'verification.json',dict(passed=True,cases=90,replications_per_n=30,unchanged_NHANES_and_non_Remedy1_results=True,
        independent_sampler_replays=True,all_coefficients_replayed_with_lstsq=True,frozen_original_settings_and_generated_Z_verified=True,
        native_and_mean_prediction_losses_separated=True,table_visual_QA_passed=True,active_report_rebuild_checked=True,completed_unix=time.time()))
    outputs={str(x):c.sha(x) for x in [active/'main_results.csv',active/'housing_observed.tex',active/'memorization_housing_combined.tex',active/'housing_z_diagnostics.tex',
        c.SIM.parent/'current_working_draft.tex',c.ROOT/'current_remedy1_manifest.json',output/'current_results_tables.pdf']}
    c.atomic(p.RUN/'promotion_complete.json',dict(passed=True,outputs=outputs,completed_unix=time.time()))
    c.atomic(p.RUN/'complete.json',dict(completed=True,fits=90,replications_per_n=30,new_fits=84,reused_pilot_fits=6,verification_passed=True,promoted=True,completed_unix=time.time()))
    with zipfile.ZipFile(p.RUN/'full30_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['report.html','summary.json','protocol.json','analysis_manifest.json','selections_frozen.json','result_overrides.json','verification.json','prepromotion_verification.json',
                'sampler_replay.json','visual_QA.json','writing_changes.txt','writing_changes.diff','complete.json']:
            z.write(p.RUN/name,name)
        for folder in ['tables','source_snapshot']:
            for path in (p.RUN/folder).iterdir():
                if path.suffix in ['.csv','.tex','.pdf','.py']:z.write(path,str(path.relative_to(p.RUN)))
    print('Promoted original Housing DDPM full30results.',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['render','promote']);args=parser.parse_args();globals()[args.phase]()


if __name__=='__main__':main()
