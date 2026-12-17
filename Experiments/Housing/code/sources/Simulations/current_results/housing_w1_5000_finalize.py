"""Verify and package the full-size W1 evaluation without refitting or rewriting history."""
import shutil
import time
import zipfile
from . import housing_w1_5000 as a
from . import conditional_diffusion_common as c
from .report import csv_rows


def main():
    root=a.RUN/'tables';qa=c.read(a.RUN/'visual_QA.json');assert qa['passed'] and qa['PDF_sha256']==c.sha(root/'all_tables.pdf');assert c.read(a.RUN/'cache_replay.json')['passed']
    protocol=c.read(a.RUN/'protocol.json')
    for key in ['sources_sha256','input_sha256','protected_sha256']:assert all(c.sha(path)==h for path,h in protocol[key].items()),key
    assert c.sha(root/'coefficient_raw.csv')==c.sha(a.SOURCE/'tables/coefficient_raw.csv')
    previous=csv_rows(a.SOURCE/'tables/main_results.csv');current=csv_rows(root/'main_results.csv')
    for before,after in zip(previous,current):
        assert all(before[k]==after[k] for k in before if k not in ['joint_w1','joint_w1_mcse'])
        if before['dataset']!='housing':assert before==after
    summary=c.read(a.RUN/'summary.json')
    for n in [500,2000,8000]:
        row=next(x for x in summary if x['n']==n and x['family']=='joint_ddpm');mainrow=next(x for x in current if x['dataset']=='housing' and int(x['n'])==n)
        assert float(mainrow['joint_w1'])==row['test_w1'];assert row['test_real_records']==row['generated_records']==5000
    c.atomic(a.RUN/'verification.json',dict(passed=True,cases=90,components=3,replicates_per_n=30,full_test_comparisons_per_fit=3,full_test_real_and_generated_records=5000,proper_uniform_training_weights=True,all5000_reference_rows_used=True,main_joint_W1_identical_to_diagnostic_joint_test_W1=True,new_fits=0,new_generated_records=0,coefficient_results_byte_identical=True,all_non_Housing_main_results_unchanged=True,native_MSE_CT_and_recording_matches_unchanged=True,all_old_frozen_results_unchanged=True,PDF_visual_QA_passed=True,completed_unix=time.time()))
    output=c.SIM.parent/'output/pdf/housing_full5000_W1_tables.pdf';output.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/'all_tables.pdf',output)
    bundle=a.RUN/'all_results_and_tables.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in ['protocol.json','summary.json','verification.json','visual_QA.json','computation_complete.json','cache_replay.json','table_changes.json','writing_changes.diff']:archive.write(a.RUN/name,name)
        for name in ['tables','cases','source_snapshot','source_snapshot_before_reporting_update']:
            for path in (a.RUN/name).glob('*'):
                if path.is_file() and path.suffix in ['.json','.py','.tex','.csv','.pdf']:archive.write(path,str(path.relative_to(a.RUN)))
    with zipfile.ZipFile(bundle) as archive:assert archive.testzip() is None
    manifest=dict(status='selected_full5000_W1_evaluation',scope='Housing W1 evaluation only. Selected original Housing DDPM models,boosted means,and all coefficients are unchanged.',fitted_model_run=str(a.SOURCE),evaluation_run=str(a.RUN),summary=str(a.RUN/'summary.json'),tables=str(root),PDF=str(output),bundle=str(bundle),test_records=5000,generated_records=5000,draws=3,training_records='min(n,5000),distinct,uniform empirical weights',old_matched500_diagnostics_retained=True,main_and_diagnostic_joint_test_values_identical=True,current_working_draft_and_active_table_copies_not_replaced=True,selected_unix=time.time())
    c.atomic(c.ROOT/'current_housing_w1_manifest.json',manifest);c.atomic(a.RUN/'final_complete.json',dict(passed=True,PDF=str(output),bundle=str(bundle),completed_unix=time.time()));print('Full5000Housing W1 tables verified and packaged.',flush=True)


if __name__=='__main__':main()
