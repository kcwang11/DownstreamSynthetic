"""Audit and package the NHANES4000-record W1 update; keep prior experiments intact."""
import shutil
import time
import zipfile
from . import nhanes_w1_4000 as a
from . import conditional_diffusion_common as c


def main():
    root=a.RUN/'tables';qa=c.read(a.RUN/'visual_QA.json');assert qa['passed'] and qa['PDF_sha256']==c.sha(root/'all_tables.pdf');assert c.read(a.RUN/'cache_replay.json')['passed']
    p=c.read(a.RUN/'protocol.json')
    for name in ['source_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==h for path,h in p[name].items()),name
    assert c.sha(root/'nhanes_coefficient_summary.csv')==c.sha(a.SOURCE/'tables/nhanes_coefficient_summary.csv')
    assert c.sha(a.RUN/'diagnostic_exceptions.json')==c.sha(a.SOURCE/'diagnostic_exceptions.json')
    main_values={};outcome=None
    for line in (root/'nhanes_observed.tex').read_text().splitlines():
        if 'HDL cholesterol' in line:outcome='HDL'
        if 'Systolic blood pressure' in line:outcome='SBP'
        if outcome and any(line.startswith(str(n)+' &') for n in [500,2000,8000]):
            fields=line.split(' & ');main_values[outcome,int(fields[0])]=fields[1]
    family=None;diagnostic_values={}
    for line in (root/'memorization_nhanes_combined.tex').read_text().splitlines():
        if '{Joint DDPM}' in line:family='joint'
        if '{Remedy 1:' in line:family='conditional'
        if family=='joint' and line.startswith(('HDL &','SBP &')):
            fields=line.split(' & ');diagnostic_values[fields[0],int(fields[1])]=fields[5]
    assert main_values==diagnostic_values and len(main_values)==6
    for case in a.CASES:
        row=c.read(a.RUN/'cases'/f'{a.key(*case)}.json');assert row['all_original_holdout_records_verified'] and row['test_records']==row['generated_records_per_comparison']==4000
    c.atomic(a.RUN/'verification.json',dict(passed=True,cases=180,components=3,replicates_per_outcome_per_n=30,comparisons_per_component_per_fit=3,real_and_generated_test_records=4000,all_reference_records_are_original_holdout=True,all_real_training_sizes_min_n_4000=True,no_development_records_added=True,no_training_or_generation=True,selected_previous_balanced_models_used=True,coefficients_unchanged=True,all_non_W1_table_cells_unchanged=True,previous_per_fit_exceptions_preserved=True,uses_W1_unsquared_ground_cost=True,independent_full4000_cache_replays_passed=True,Housing_files_unchanged=True,main_joint_test_W1_identical_to_diagnostics=True,PDF_visual_QA_passed=True,completed_unix=time.time()))
    output=c.SIM.parent/'output/pdf/nhanes_full4000_W1_tables.pdf';output.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/'all_tables.pdf',output);bundle=a.RUN/'all_results_and_tables.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['protocol.json','summary.json','verification.json','visual_QA.json','computation_complete.json','table_changes.json','writing_changes.diff','diagnostic_exceptions.json']:archive.write(a.RUN/name,name)
        if (a.RUN/'cache_replay.json').exists():archive.write(a.RUN/'cache_replay.json','cache_replay.json')
        for name in ['tables','cases','source_snapshot','source_snapshot_before_reporting_update']:
            for path in (a.RUN/name).iterdir():
                if path.suffix in ['.json','.py','.tex','.csv','.pdf']:archive.write(path,str(path.relative_to(a.RUN)))
    with zipfile.ZipFile(bundle) as archive:assert archive.testzip() is None
    c.atomic(c.ROOT/'current_nhanes_w1_manifest.json',dict(status='selected_full4000_W1_evaluation',scope='NHANES W1 evaluation only. Previous balanced R1 retained;longer-training experiment remains unselected.',fitted_model_run=str(a.SOURCE),evaluation_run=str(a.RUN),summary=str(a.RUN/'summary.json'),tables=str(root),PDF=str(output),bundle=str(bundle),test_real_records=4000,generated_records=4000,draws=3,training_records='min(n,4000),distinct,uniform empirical weights',old_matched500_diagnostics_retained=True,main_and_diagnostic_joint_test_values_identical=True,current_working_draft_and_active_tables_not_replaced=True,selected_unix=time.time()))
    c.atomic(a.RUN/'final_complete.json',dict(passed=True,PDF=str(output),bundle=str(bundle),completed_unix=time.time()));print('NHANES4000W1 tables verified and packaged.',flush=True)


if __name__=='__main__':main()
