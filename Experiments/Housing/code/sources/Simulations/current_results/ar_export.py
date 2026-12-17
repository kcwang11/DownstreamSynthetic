"""Audit and publish the complete fully autoregressive Remedy 1 revision."""
from __future__ import annotations
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import joblib
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from . import ar_experiment as run
from . import ar_diagnostics as diag
from . import conditional_memorization as old
from .full_autoregressive import FullAutoregressive
from .report import csv_rows
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,radii
from Simulations.real_data.observed_memorization_w1 import cost_matrix
from Simulations.real_data.published_copying import partition,verify_reference
from Simulations.real_data.vendor.meehan_data_copying.data_copying_tests import C_T


def command(module):
    subprocess.run([sys.executable,'-u','-m','Simulations.current_results.'+module],check=True,cwd=run.SIM.parent)


def audit_inputs():
    from Simulations.nhanes_design import context as nc
    protocol=run.read(run.RUN/'protocol.json');frozen=run.read(run.RUN/'selections_frozen.json')
    assert frozen['selection_before_final_coefficients']
    assert frozen['protocol_sha256']==run.sha(run.RUN/'protocol.json')
    trace=run.read(run.RUN/'selection_implementation_provenance.json')
    assert trace['implemented_before_freeze'] and trace['documented_before_coefficient_analysis']
    assert trace['selection_sha256']==run.sha(run.RUN/'selections_frozen.json')
    assert trace['source_sha256']==run.sha(run.RUN/'source_snapshot/ar_experiment_selection.py')==run.sha(run.__file__)
    assert protocol['development_amendment_sha256']==run.sha(run.RUN/'development_amendment.json')
    for section in [protocol['data_sources'],protocol['source_sha256'],frozen['source_sha256']]:
        for path,expected in section.items():assert run.sha(path)==expected,path
    overrides={};cells=list((run.RUN/'cells').glob('*.json'));assert len(cells)==270
    details=[]
    for g in range(3):
        for n in [500,2000,8000]:
            chosen=frozen['choices'][f'g{g}_n{n}']
            for r in range(30):
                folder=run.final_folder((g,n,r));record=run.read(folder/'complete.json')
                assert record['model_sha256']==run.sha(folder/'model.npz')
                assert record['selection_sha256']==run.sha(run.RUN/'selections_frozen.json')
                assert record['config']==chosen['config'] and record['updates']==chosen['updates']
                data=np.load(run.RUN/'data'/f'final_{run.key(g,n,r)}.npz')
                train,test,other=[data[k] for k in ['train','test','other']]
                assert len(train)==n and old.fingerprint(train)==record['training_sha256']
                model=FullAutoregressive.load(folder/'model.npz')
                assert model.config==chosen['config']
                assert sorted(j for f in model.factors for j in f['columns'])==list(range(train.shape[1]))
                release=joblib.load(folder/'conditional.joblib')
                assert isinstance(release,run.ARRelease) and release.weights_sha256==record['model_sha256']
                item=run.read(diag.folder((g,n,r))/'metrics.json')
                assert item['training_sha256']==old.fingerprint(train)
                assert item['test_sha256']==old.fingerprint(np.concatenate((test,other)))
                assert item['model_sha256']==record['model_sha256']
                assert item['fully_generated_Z'] and not item['empirical_Z_resampling']
                assert item['samples_sha256']==run.sha(item['samples_source'])
                with np.load(item['samples_source']) as saved:
                    for key in ['train_mse','test_mse','train_nll','test_nll','train_z_mse','test_z_mse','train_z_nll','test_z_nll']:
                        assert float(saved[key].mean())==item[key]
                    q=saved['generated'];assert len(q)==20000
                    assert np.isfinite(q).all()
                    if g:
                        for group in protocol['groups']:
                            block=q[:,np.asarray(group)+3]
                            assert np.isin(block,[0.,1.]).all() and (block.sum(1)<=1).all()
                    count=interval_mask(physical(train,*run.GROUPS[g]),physical(q,*run.GROUPS[g]),*run.GROUPS[g]).sum()
                    assert int(count)==item['tolerance_matches']
                    k=2 if g==0 else 3;zset=set(map(tuple,train[:,k:]))
                    assert float(np.mean([tuple(z) in zset for z in q[:,k:]]))==item['generated_training_z_fraction']
    for path in cells:
        r=run.read(path);assert r['m']==20*r['n']
        assert r['selection_sha256']==run.sha(run.RUN/'selections_frozen.json')
        assert r['model_sha256']==run.sha(r['model_source'])
        assert r['samples_sha256']==run.sha(path.with_suffix('.npz'))
        if r['dataset']=='housing':
            context=torch.load(old.OLD/f'remedy1_ar_full/contexts/observed_n{r["n"]}_rep{r["replication"]}.pt',map_location='cpu',weights_only=False)
            spec=next(s for s in context['release_specs'] if s['m']==r['m'])
            assert r['release_seed']==spec['release_seed'] and r['analysis_seed']==spec['analysis_seed']
            np.testing.assert_array_equal(r['target_beta'],[context['beta_hat_real']])
        else:
            assert r['release_seed']==nc.seed(310,r['replication'],r['n'],r['m'],r['outcome'])
            assert r['analysis_seed']==nc.seed(311,r['replication'],r['n'],r['m'])
            context=joblib.load(nc.RUN/f'cases/observed_{r["outcome"]}_n{r["n"]}_r{r["replication"]}/context.joblib')
            np.testing.assert_array_equal(r['target_beta'],context['beta_real'])
        with np.load(path.with_suffix('.npz')) as saved:
            matrix,pred=saved['matrix'],saved['predictions'];assert len(matrix)==r['m']
            assert old.fingerprint(matrix)==r['release_sha256']
            residual=matrix[:,:pred.shape[1]]-pred
            reconstructed=np.linalg.lstsq(residual[:,:-1],residual[:,-1],rcond=None)[0]
            np.testing.assert_allclose(reconstructed,r['estimate'],rtol=0,atol=1e-11)
            np.testing.assert_allclose(np.mean((reconstructed-r['target_beta'])**2),r['mean_squared_coordinate_error'],rtol=1e-10,atol=1e-15)
        name=f'{r["dataset"]}_o{r["outcome"]}_n{r["n"]}_r{r["replication"]}_m{r["m"]}'
        overrides[name]=dict(estimate=r['estimate'],target_beta=r['target_beta'],source=str(path),sha256=run.sha(path))
        details.append(r)
    assert len(overrides)==270
    old.write_csv(run.RUN/'remedy1_m20n.csv',[{k:r[k] for k in ['dataset','outcome','n','replication','m','estimate','target_beta','release_seed','analysis_seed','mean_squared_coordinate_error']} for r in details])
    return overrides


@torch.no_grad()
def independent_loss(model,matrix,saved,prefix):
    x=torch.tensor(model.transform(matrix),dtype=torch.float32)
    loc=torch.tensor(model.location,dtype=torch.float32);sd=torch.tensor(model.scale,dtype=torch.float32)
    mse=[];zmse=[];loss=[];zloss=[];prior=[]
    for net,f in zip(model.networks,model.factors):
        out=net((x[:,prior]-loc[prior])/sd[prior]);cols=f['columns']
        if f['kind']=='categorical':
            label=torch.where(x[:,cols].sum(1)==0,0,x[:,cols].argmax(1)+1)
            value=-torch.distributions.Categorical(logits=out).log_prob(label)
        else:
            logits,means,raw=out.chunk(3,-1);scale=torch.nn.functional.softplus(raw)+model.config['minimum_scale']
            dist=torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=logits),torch.distributions.Normal(means,scale))
            y=(x[:,cols[0]]-loc[cols[0]])/sd[cols[0]]
            value=-dist.log_prob(y)
            (mse if f['role']=='response' else zmse).append((dist.mean-y).square().numpy())
        (loss if f['role']=='response' else zloss).append(value.numpy());prior+=cols
    for key,values in [('mse',mse),('z_mse',zmse),('nll',loss),('z_nll',zloss)]:
        np.testing.assert_allclose(np.column_stack(values),saved[prefix+'_'+key],rtol=3e-5,atol=3e-5)


def independent_checks():
    checks=[];evidence=[]
    for g,(dataset,outcome) in enumerate(run.GROUPS):
        for n in [500,2000,8000]:
            data=np.load(run.RUN/'data'/f'final_{run.key(g,n,0)}.npz');train,test,other=[data[k] for k in ['train','test','other']]
            r=run.read(diag.folder((g,n,0))/'metrics.json');model=FullAutoregressive.load(r['model_path'])
            with np.load(r['samples_source']) as saved:
                for prefix,matrix in [('train',train),('test',np.concatenate((test,other)))]:independent_loss(model,matrix,saved,prefix)
                q=saved['generated'];np.testing.assert_array_equal(model.generate(20000,r['generation_seed']),q)
                for draw in r['w1_sampling']:
                    a,b,c=map(np.asarray,draw['indices'])
                    for field,real in [('train_w1',train[a]),('test_w1',test[b])]:
                        costs=cost_matrix(real,q[c],dataset);ii,jj=linear_sum_assignment(costs)
                        np.testing.assert_allclose(costs[ii,jj].mean(),draw[field],rtol=1e-12,atol=1e-12)
                loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.)
                a,b,c=[(x-loc)/sd for x in [train,test,q]];km,tl,pl,_=partition(a,b,r['partition_seed'])
                values=[float(C_T(b,pl,block,km.predict(block),a,tl,.01)) for block in np.split(c,10)]
                np.testing.assert_array_equal(values,r['ct_draws'])
                copied=a[np.arange(2000)%len(a)];control=float(C_T(b,pl,copied,km.predict(copied),a,tl,.01));assert control < -5
                physical_train=physical(train,dataset,outcome)
                assert interval_mask(physical_train,physical_train[:100],dataset,outcome).all()
                radius=radii(dataset,outcome,physical_train[0,5 if g==0 else 7:])[0]
                inside=physical_train[:1].copy();outside=inside.copy()
                inside[0,0]+=.99*radius;outside[0,0]+=1.01*radius
                assert interval_mask(physical_train[:1],inside,dataset,outcome)[0]
                assert not interval_mask(physical_train[:1],outside,dataset,outcome)[0]
            original_train,original_test,original_other,provenance=diag.real_records(g,n,0)
            for a,b in zip([train,test,other],[original_train,original_test,original_other]):np.testing.assert_array_equal(a,b)
            if g==0:
                assert not set(provenance['test_indices'])&set(provenance['development_indices'])
                assert not set(provenance['test_indices'])&set(provenance['train_indices'])
            checks.append(dict(g=g,n=n,known_copy_ct=control,losses=True,w1_assignment=True,ct_author_replay=True,sampler_replay=True))
    for path in (diag.OUTPUT/'cases').glob('*/metrics.json'):
        r=run.read(path)
        if not r['tolerance_matches']:continue
        g=r['g'];data=np.load(run.RUN/'data'/f'final_{run.key(g,r["n"],r["replication"])}.npz')
        p=physical(data['train'],r['dataset'],r['outcome'])
        with np.load(r['samples_source']) as saved:q=physical(saved['generated'],r['dataset'],r['outcome'])
        found=np.flatnonzero(interval_mask(p,q,r['dataset'],r['outcome']));d=5 if g==0 else 7
        for index in found:
            candidates=np.flatnonzero(np.all(p[:,d:]==q[index,d:],axis=1))
            delta=np.abs(p[candidates,:d]-q[index,:d]);normalized=(delta/radii(r['dataset'],r['outcome'],q[index,d:])).max(1)
            best=int(normalized.argmin());assert normalized[best]<=1+1e-7
            evidence.append(dict(dataset=r['dataset'],outcome=r['outcome'],n=r['n'],replication=r['replication'],generated_index=int(index),training_array_index=int(candidates[best]),largest_fraction_of_tolerance=float(normalized[best])))
    if evidence:old.write_csv(diag.OUTPUT/'tables/tolerance_match_evidence.csv',evidence)
    result=dict(status='passed',fully_autoregressive_models=270,downstream_cells=270,independent_loss_cases=18,
        exact_assignment_checks=54,author_ct_blocks=90,known_copy_controls=checks,tolerance_matches_verified=len(evidence),
        published_ct_commit=verify_reference()['commit'],selection_before_coefficients=True,coefficients_reconstructed=270)
    result['source_sha256']={str(run.ROOT/name):run.sha(run.ROOT/name) for name in ['ar_experiment.py','full_autoregressive.py','autoregressive_z.py','ar_diagnostics.py','ar_export.py','conditional_downstream.py','report.py','audit.py','delivery.py']}
    run.atomic(run.RUN/'audit.json',result);run.atomic(diag.OUTPUT/'audit.json',result)
    return result


def change_tables():
    before={(r['dataset'],r['outcome'],r['n']):r for r in csv_rows(run.RUN/'before/main_results.csv')}
    changes=[]
    for r in csv_rows(run.ROOT/'run_v1/tables/main_results.csv'):
        b=before[r['dataset'],r['outcome'],r['n']]
        for k in b:
            if k not in ['conditional_rms_difference','conditional_mcse']:assert b[k]==r[k],k
        changes.append(dict(dataset=r['dataset'],outcome=r['outcome'],n=r['n'],old_value=b['conditional_rms_difference'],old_se=b['conditional_mcse'],new_value=r['conditional_rms_difference'],new_se=r['conditional_mcse']))
    old.write_csv(run.RUN/'remedy1_table_changes.csv',changes)
    lines=['Remedy 1: old -> new, with jackknife standard errors.','']
    for r in changes:lines.append(f'{r["dataset"]}, outcome={r["outcome"]}, n={r["n"]}: {float(r["old_value"]):.4f} ({float(r["old_se"]):.4f}) -> {float(r["new_value"]):.4f} ({float(r["new_se"]):.4f})')
    lines+=['','All nine Remedy 1 cells are recomputed using learned autoregressive Z and responses, at m=20n only. All other columns and paired real targets are unchanged.']
    (run.RUN/'changes.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def selected_table():
    lines=[r'\begin{table}[!h]',r'\centering\small',r'\begin{tabular}{|l|r|l|r|r|r|r|r|}',r'\hline',r'Dataset & $n$ & Transform & Width & Mix. & Dropout & Min. SD & Updates\\',r'\hline']
    for g in range(3):
        for n in [500,2000,8000]:
            c=run.read(run.RUN/'selections_frozen.json')['choices'][f'g{g}_n{n}'];d=c['config']
            lines.append(f'{["Housing","NHANES HDL","NHANES SBP"][g]} & {n} & {"Rank" if d["rank"] else "Standard"} & {d["width"]} & {d["components"]} & {d["dropout"]:g} & {d["minimum_scale"]:g} & {c["updates"]}'+r'\\')
    lines += [r'\hline',r'\end{tabular}',r'\caption{Frozen full-autoregressive Remedy 1 settings. Every factor has two hidden SiLU layers of the listed width. Mix. is the number of Gaussian components per numeric factor; categorical factors use softmax over legal levels. AdamW weight decay is $0.03$ for width 16 or dropout 0.5, $0.01$ for width 32 with dropout 0.3, $0.001$ for width 64, and $10^{-4}$ for width 128.}',r'\label{tab:autoregressive-settings}',r'\end{table}']
    return '\n'.join(lines)+'\n'


def combined_nhanes():
    tables=run.ROOT/'run_v1/tables';ddpm=csv_rows(tables/'memorization_summary.csv');ar=csv_rows(diag.OUTPUT/'tables/conditional_memorization_summary.csv')
    lines=[r'\begin{table}[!h]',r'\centering',r'\renewcommand{\arraystretch}{1.15}',r'\begin{tabular}{|r|rr|rr|r|r|}',r'\hline']
    for title,rows,loss in [('Joint DDPM',ddpm,'Denoising MSE'),('Remedy 1: full autoregressive',ar,'Factor MSE')]:
        lines += [r'\multicolumn{7}{|c|}{'+title+r'}\\',r'\hline',r'$n$ & \multicolumn{2}{c|}{'+loss+r'} & \multicolumn{2}{c|}{Empirical $W_1$} & $C_T$ & Tolerance matches\\',r'\cline{2-5}',r' & Training & Test & Training & Test & & \\',r'\hline']
        for outcome,label in [('hdl','HDL cholesterol'),('sbp','Systolic blood pressure')]:
            lines += [r'\multicolumn{7}{|c|}{'+label+r'}\\',r'\hline']
            for r in rows:
                if r['dataset']!='nhanes' or r['outcome']!=outcome:continue
                lines.append(' & '.join([r['n']]+[f'{float(r[k]):.4f}' for k in ['train_mse','test_mse','train_w1','test_w1']]+[f'{float(r["ct_mean"]):.3f}',f'${r["tolerance_matches"]}/600'+r'{,}000$'])+r'\\')
            lines.append(r'\hline')
    lines += [r'\end{tabular}',r'\caption{NHANES overfitting and memorization diagnostics, averaged over 30 models at each $n$. The first half concerns the joint DDPM; the second concerns the fully learned autoregressive Remedy 1 generator. The MSE columns measure different prediction tasks. Autoregressive MSE uses fitted standardized numeric coordinates, with the selected rank transform where applicable. Each $W_1$ comparison uses matched samples of 500 records. $C_T$ and the tolerance lookup use complete records.}',r'\label{tab:memorization-observed-nhanes}',r'\end{table}']
    (tables/'memorization_nhanes_combined.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def update_draft():
    path=run.SIM.parent/'current_working_draft.tex';marker=run.RUN/'manuscript_update.json'
    if marker.exists():
        assert run.sha(path)==run.read(marker)['after_sha256'];return
    initial=path.read_text(encoding='utf-8');text=initial;changes=[]
    def replace(oldtext,newtext,reason):
        nonlocal text
        assert text.count(oldtext)==1,(reason,text.count(oldtext))
        if oldtext==newtext:return
        text=text.replace(oldtext,newtext,1);changes.append(dict(reason=reason,old=oldtext,new=newtext))
    def block(label):
        p=text.index(r'\label{'+label+'}');a=text.rfind(r'\begin{table}',0,p);b=text.index(r'\end{table}',p)+len(r'\end{table}');return text[a:b]
    for dataset in ['housing','nhanes']:
        replace(block('tab:'+dataset+'-observed'),(run.ROOT/f'run_v1/tables/{dataset}_observed.tex').read_text().rstrip(),f'Replace the {dataset} Remedy 1 values and standard errors and mark the smallest coefficient discrepancy in bold. Preserve other numeric results, caption, label and table layout.')
    for responses in ['$X$ and $Y$', 'each predictor and the outcome']:
        sentence='In Remedy 1, we fit a separate conditional generator to the same training sample, using boosted regression trees to estimate the conditional means of '+responses+' given $Z$ and sequential conditional density networks to generate their residuals.'
        new=r'In Remedy 1, we fit a separate autoregressive generator to the same training sample, learning the distribution of $Z$ and then generating the predictors and outcome conditionally on the preceding generated variables.'
        replace(sentence,new,'Correct the application description from boosted residual generation to fully learned autoregressive covariates and responses.')
    old_m=r'Each fitted generator supplies synthetic samples of sizes $m\in\{n,5n,20n\}$.'
    new_m=r'The joint DDPM supplies synthetic samples of sizes $m\in\{n,5n,20n\}$; we recompute Remedy~1 at $m=20n$, the release size reported in the results table.'
    assert text.count(old_m)==2
    for index in range(2):
        start=text.index(old_m);text=text[:start]+new_m+text[start+len(old_m):]
        changes.append(dict(reason='State that the new Remedy 1 run uses only m=20n; preserve the joint-DDPM release sizes.',old=old_m,new=new_m))
    heading=r'\subsection{Conditional generator for Remedy 1}'
    for index,dataset in enumerate(['housing','nhanes']):
        a=text.index(heading, text.index(r'\section{Additional details for the '+('California Housing' if dataset=='housing' else 'NHANES')+' experiments}'))
        b=text.index(r'\subsection{Coefficient estimation}',a)
        if dataset=='housing':
            mechanism=r'We fit the distribution of $Z$ and then the conditional distribution of $(X,Y)$ given $Z$ with one autoregressive model. The factors generate latitude, longitude, house age, median income, and median house value in that order. Each numeric factor is a Gaussian mixture whose weights, means, and component scales are functions of the preceding variables. The first factor has no preceding variables. We draw every coordinate from these fitted factors; no observed covariate row is resampled.'
        else:
            mechanism=r'We fit the distribution of $Z$ and then the conditional distribution of BMI, waist circumference, and the outcome given $Z$ with one autoregressive model. The factors first generate the categorical covariate groups, then the four numeric covariates, then BMI, waist circumference, and the outcome. Each categorical factor uses a softmax over its legal levels; each numeric factor uses a Gaussian mixture conditional on the preceding variables. The reference category is represented by zeros in its dummy group. Every covariate and response is generated from these fitted factors; no observed covariate row is resampled.'
        replacement=heading+'\n\n'+r'The joint DDPM supplies releases for the other remedies. Remedy~1 requires a separate fitted distribution that generates covariates before generating the responses conditionally. We fit and select this full autoregressive distribution as follows.'+'\n\n'+mechanism+'\n\n'+r'We compare standard training standardization with a fitted numeric rank transformation followed by training standardization. The rank transformation is fitted using the training records only and is inverted after sampling. Standard models clip numeric covariates to their experiment range $[0,1]$; rank models invert through their fitted numeric ranges. The generator directly models the variables rather than boosted-mean residuals. Appendix~\ref{app:conditional-diagnostics} gives the development selection, frozen settings, and memorization checks. The downstream boosted regressions used for coefficient estimation are separate and retain their original settings.'+'\n\n'
        replace(text[a:b],replacement,f'Replace obsolete {dataset} empirical-Z and residual-generator description, settings tables and selection tables with the full autoregressive model. Preserve the following coefficient-estimation subsection.')
    oldsentence="For the conditional Gaussian-mixture generators, we instead compare the prediction MSE of each conditional factor's mean in its fitted training-standardized target units, using observed preceding residuals; these generators have no denoising loss."
    newsentence="For the autoregressive generators, we instead compare response-factor prediction MSE using observed preceding variables in fitted training-standardized numeric coordinates, after the fitted rank transformation when selected; these generators have no denoising loss. We save corresponding numeric-covariate prediction losses separately."
    replace(oldsentence,newsentence,'Define direct response-factor prediction MSE, including rank-transformed units, and add the separate covariate-loss check.')
    replace('Conditional-generator estimates and real-data coefficient targets are unchanged.',
        r'The DDPM refits leave the real-data coefficient targets unchanged. We refit Remedy~1 separately with the full autoregressive model in Appendix~\ref{app:conditional-diagnostics}.',
        'Clarify that the DDPM revision preserves real targets while the separate Remedy 1 revision replaces its generators and estimates.')
    tolerance_end='These increments describe recording precision rather than measurement accuracy.'
    replace(tolerance_end,tolerance_end+r' The joint-DDPM and autoregressive results are reported in Appendices~\ref{app:ddpm-diagnostics} and~\ref{app:conditional-diagnostics}, respectively.',
        'Add references from the main memorization subsection to the two diagnostic appendices.')
    anchor=r'\section{Conditional-generator regularization and memorization diagnostics}\label{app:conditional-diagnostics}'
    a=text.index(anchor);b=text.find(r'\section{',a+len(anchor));assert b>0
    section=anchor+'\n\n'
    section+=r'The joint-DDPM checks do not assess the separate generator used by Remedy~1. We therefore fit a full autoregressive distribution for the covariates and responses, select its settings using development losses and copying diagnostics, and repeat the downstream analysis and memorization checks at every training size. This appendix gives the selection procedure and resulting diagnostics.'+'\n\n'
    section+=r'We use three seeded partitions of the fixed 4,000-record development reserve for each dataset. At $n=500,2000$, each partition contains $n$ fitting records, 1,000 validation records, and 1,000 separate real records for the three-sample comparison. For the $n=8000$ setting, the reserve permits only 3,000 fitting records, 500 validation records, and 500 separate reference records; settings selected with this smaller fitting sample are then used to fit all 8,000 final training records. NHANES development records are disjoint from its final training pool and reporting holdout. Housing development records can overlap the original final training samples; final Housing diagnostic records exclude both the complete development reserve and the model training records. Previously inspected reporting records are not described as an untouched test set.'+'\n\n'
    section+=r'We initially compare six specifications: standard and rank-transformed versions of three network sizes. The numeric factors have 128 hidden units and 10 components in the original standard version or 20 components in the original rank version, 64 units and 5 components in the regularized versions, or 32 units and 3 components in the smaller versions. Their dropout probabilities are 0, 0.2, and 0.3; minimum standardized component standard deviations are 0.025, 0.05, and 0.1; AdamW weight decays are $10^{-4}$, 0.001, and 0.01, respectively. Initial checkpoints are updates 250, 500, 1,000, 2,000, and 4,000. The development results still show copying direction for NHANES, motivating an extension before any downstream coefficient analysis: we add updates 50 and 100 for every original specification, and four extra $n=500$ specifications. The latter are standard and rank versions with either 16 units, 3 components, dropout 0.4 and minimum scale 0.1, or 32 units, 3 components, dropout 0.5 and minimum scale 0.2; all four use weight decay 0.03 and checkpoints 50, 100, 250, 500, and 1,000. Each factor has two hidden SiLU layers. All models use a cosine schedule with horizon 4,000, initial learning rate 0.001, batch size 512, and a joint gradient-norm bound of 5. Training minimizes the sum of factor negative log likelihoods. Dropout is disabled for scoring and sampling.'+'\n\n'
    section+=r'Within each transformation family, we retain candidates with validation response-factor MSE at most 10\% above the best candidate. We then retain those whose native joint validation negative log likelihood is within the larger of one descriptive across-partition standard error or 10\% of the absolute best eligible loss. The original one-standard-error-only likelihood filter excluded less copying-prone candidates with comparable prediction error, motivating this explicitly recorded development amendment. We pool the remaining candidates across transformation families and retain those with original-coordinate validation $W_1$ at most 10\% above the best eligible value. Among them we retain the fewest complete-record tolerance matches over the development draws, preferring zero when available. We then prefer a nonnegative mean published $C_T$ when one is available, followed by the smallest absolute mean $C_T$. Candidates within one descriptive split standard error of that closest score are treated as comparable; we select the smallest absolute relative training--validation MSE gap among them, with validation $W_1$ breaking ties. These allowances are our stated tuning choices, not published acceptance thresholds. The development partitions overlap, so their standard errors describe variation rather than independent replication uncertainty. No downstream coefficient discrepancy or final diagnostic result enters selection.'+'\n\n'
    section+=r'Rank models evaluate MSE and native likelihood after the fitted numeric transformation and standardization. We compare these losses only within transformation families. The native likelihood does not include an original-coordinate rank-transform Jacobian. Original-coordinate $W_1$, published $C_T$, and tolerance matches remain comparable across families. We also save numeric-$Z$ prediction MSE and covariate-factor native likelihood, so fitting the covariate distribution is assessed separately from fitting the responses.'+'\n\n'
    section+=selected_table()+'\n'
    section+=r'After freezing the settings, we fit 30 models for each of the three training sizes in Housing and each NHANES outcome, for 270 models in total, on the original paired real training samples. We draw and analyze one release per model at $m=20n$. The original downstream cross-fitting settings, analysis seeds, and real-data coefficient targets are retained. Only the Remedy~1 results are replaced; the main joint-DDPM $W_1$ and the other remedy results are unchanged.'+'\n\n'
    section+=r'Table~\ref{tab:conditional-memorization-observed} reports response-factor MSE, matched-size training and test $W_1$, the unmodified published $C_T$, and complete-record tolerance matches. These checks apply to generated covariates and responses. Negative $C_T$ indicates copying direction; large positive values can indicate insufficient distributional fit. Zero tolerance matches rules out only matches within the specified intervals and does not establish anonymity or absence of memorization. Loss gaps and copying scores are reported without a universal acceptable cutoff.'+'\n\n'
    section+=(diag.OUTPUT/'tables/conditional_memorization_observed.tex').read_text().rstrip()+'\n\n'
    replace(text[a:b],section,'Replace the obsolete small-n residual-generator appendix with all-n autoregressive model selection, frozen settings and fresh diagnostics; remove empirical-Z caveats and the old multiple-m description.')
    rows=csv_rows(run.ROOT/'run_v1/tables/main_results.csv');nh=[r for r in rows if r['dataset']=='nhanes']
    housing=[r for r in rows if r['dataset']=='housing']
    old_housing=r'Conditional generation substantially improves agreement, and calibration comes closest to its intended target, $\widehat\beta_n$.'
    if old_housing in text:
        better=sum(float(r['conditional_rms_difference'])<float(r['ordinary_rms_difference']) for r in housing)
        methods=['ordinary','conditional','calibrated','constrained_spline','constrained_nn']
        best=sum(float(r['calibrated_rms_difference'])<=min(float(r[m+'_rms_difference']) for m in methods) for r in housing)
        new_housing=f'With the full autoregressive generator, conditional generation gives a smaller discrepancy than No remedy at {better} of the three training sizes. '
        new_housing+=(r'Calibration comes closest to its intended target, $\widehat\beta_n$.' if best==3 else f'Calibration gives the smallest discrepancy in {best} of the three comparisons.')
        replace(old_housing,new_housing,'Update the Housing Remedy 1 comparison and, if necessary, the calibration ranking from the new results; preserve the other result interpretations.')
    prefix='After retuning, conditional generation gives a smaller discrepancy than No remedy in '
    if prefix in text:
        start=text.index(prefix);end=text.index('.',start)+1;count=sum(float(r['conditional_rms_difference'])<float(r['ordinary_rms_difference']) for r in nh)
        replace(text[start:end],f'With the full autoregressive generator, conditional generation gives a smaller discrepancy than No remedy in {count} of the six combinations of outcome and training size.','Update the factual NHANES Remedy 1 comparison.')
    methods=['ordinary','conditional','calibrated','constrained_spline','constrained_nn']
    count=sum(float(r['calibrated_rms_difference'])<=min(float(r[m+'_rms_difference']) for m in methods) for r in nh)
    sentence=r'Calibration comes closest to its intended target, $\widehat\beta_n$.'
    if sentence in text and count!=6:replace(sentence,f'Calibration gives the smallest discrepancy in {count} of the six NHANES comparisons.','Update the remedy ranking only where the new conditional results change it.')
    abstract='Extensive simulations and real data applications support the theoretical results and the three remedies.'
    if abstract in text:
        replace(abstract,'Simulations and real data applications compare the remedies and show that improved distributional fit need not improve coefficient agreement.',
            'Replace the broad abstract claim of support for all three remedies with the concrete empirical comparison retained by the updated results.')
    better=sum(float(r['conditional_rms_difference'])<float(r['ordinary_rms_difference']) for r in rows)
    anchor='Several limitations motivate future work.'
    paragraph=f'In the real data experiments, the full autoregressive generator gives a smaller coefficient discrepancy than No remedy in {better} of the nine combinations of dataset, outcome, and training size. An autoregressive factorization alone does not ensure that the fitted conditional relationships are accurate enough to preserve the coefficient. The memorization checks ask whether models fit their training records better than held-out records and whether generated records closely match training records. These checks do not establish anonymity.'
    replace(anchor,paragraph+'\n\n'+anchor,'Add the updated real-data Remedy 1 finding to the discussion and distinguish conditional fit, coefficient agreement and memorization checks.')
    path.write_text(text,encoding='utf-8',newline='\n')
    run.atomic(run.RUN/'writing_changes.json',changes)
    (run.RUN/'writing_changes.txt').write_text('\n\n'.join(f'{i}. {c["reason"]}\nOLD:\n{c["old"]}\nNEW:\n{c["new"]}' for i,c in enumerate(changes,1))+'\n',encoding='utf-8')
    (run.RUN/'working_draft.diff').write_text(''.join(difflib.unified_diff(initial.splitlines(True),text.splitlines(True),fromfile='before/current_working_draft.tex',tofile='current_working_draft.tex')),encoding='utf-8')
    run.atomic(marker,dict(after_sha256=run.sha(path),edits=len(changes),formatting='Removed obsolete generator tables; new paragraphs use one physical line; replacement tables use the current table formatter. File written with LF line endings.'))


def preview():
    tables=run.ROOT/'run_v1/tables';names=['housing_observed.tex','nhanes_observed.tex','memorization_observed.tex','conditional_memorization_observed.tex','conditional_nll_observed.tex','memorization_nhanes_combined.tex','autoregressive_settings.tex','autoregressive_z_diagnostics.tex']
    source='\n'.join([r'\documentclass[11pt]{article}',r'\setlength{\textwidth}{6.5in}',r'\setlength{\oddsidemargin}{0in}',r'\setlength{\textheight}{9in}',r'\setlength{\topmargin}{-0.5in}',r'\begin{document}',('\n'+r'\clearpage'+'\n').join((tables/n).read_text() for n in names),r'\end{document}'])
    path=tables/'autoregressive_revision_tables.tex';path.write_text(source,encoding='utf-8')
    p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-disable-installer','-no-shell-escape',path.name],cwd=tables,capture_output=True,text=True)
    (run.RUN/'latex_build.txt').write_text(p.stdout+p.stderr,encoding='utf-8');assert p.returncode==0,p.stdout[-3000:]
    assert 'Overfull' not in p.stdout,p.stdout[-3000:]


def update_entry_points():
    readme='''Current observed-data experiments

Scope: California Housing and NHANES HDL / systolic blood pressure, n=500,
2000,8000, 30 replications per group. Coefficients are compared with the
paired real-training-sample estimate. Current tables use m=20n. The
constrained neural regression is GroupSort. Semisynthetic and constrained
ReLU experiments are excluded.

Current Remedy 1: fully learned autoregression for Z, followed by numeric
response factors conditional on preceding generated variables. Every Z and
response coordinate is generated. No training Z row is resampled and no
boosted-mean residual model is used by the generator. The downstream HGB
regressions retain the original settings, seeds and real-data targets.

autoregressive_revision/run_v1/              Protocol, development selection,
                                            270 models, 270 m=20n analyses
autoregressive_revision/run_v1/diagnostics/  Fresh checks of all 270 models
autoregressive_revision/run_v1/changes.txt   Remedy 1 old -> new entries
autoregressive_revision/run_v1/writing_changes.txt  Exact manuscript edits
autoregressive_revision/run_v1/audit.json    Independent numerical checks
run_v1/tables/results.html                  Main and diagnostic results
run_v1/tables/housing_observed.tex           Housing results table
run_v1/tables/nhanes_observed.tex            NHANES results table
run_v1/tables/memorization_observed.tex      Joint-DDPM diagnostics
run_v1/tables/conditional_memorization_observed.tex  Full-AR diagnostics
run_v1/tables/memorization_nhanes_combined.tex  DDPM then AR, NHANES only
run_v1/tables/autoregressive_settings.tex    Frozen settings
run_v1/tables/autoregressive_z_diagnostics.csv  Supplementary Z losses
run_v1/tables/autoregressive_revision_tables.pdf  Standalone table preview
run_v1/current_observed_results.zip          Tables, figures, code and metadata

Four diagnostics: training/test MSE, matched training/test W1, published CT,
and complete-record recording-tolerance matches with exact categories.
DDPM MSE predicts noise. AR MSE predicts response factors in fitted
standardized numeric coordinates, after the fitted rank transform when
selected. Native loss levels are not compared across transformation
families. Numeric Z MSE and native factor likelihoods are also saved.
Original-coordinate W1, CT and tolerance matching use complete generated
records. No universal acceptable gap or anonymity guarantee is claimed.

Only Remedy 1 entries change in this revision. Joint DDPM, calibration,
splines and GroupSort results are retained. The earlier empirical-Z
conditional runs in conditional_revision/run_v1 and the partial correction
in learned_z_revision/run_v1 are superseded. They remain for provenance.
The new archive contains source and result metadata; heavy model and data
arrays remain in the workspace and are needed for exact replay.

Monitor: python -u -m Simulations.current_results.conditional_progress --watch
Resume: python -u -m Simulations.current_results.ar_experiment launch --workers 12
'''
    pointer='''Current experiment entry points and outputs

Start with Simulations/current_results/README.txt.
Current tables: Simulations/current_results/run_v1/tables/results.html
Current paper: current_working_draft.tex
Current Remedy 1: Simulations/current_results/autoregressive_revision/run_v1

Observed Housing and NHANES only; paired real-data coefficient targets;
30 replications; m=20n tables; constrained spline and GroupSort regression.
Remedy 1 generates Z and responses from fitted autoregressive factors.
The earlier empirical-Z Remedy 1 results are superseded at every n.
Other remedy results and joint-DDPM diagnostic values are unchanged.

Older code is preserved under deprecated/code with its path/hash map.
Original data, models and result records remain available for provenance.
'''
    changes=[]
    for path,new in [(run.ROOT/'README.txt',readme),(run.SIM.parent/'CURRENT_RESULTS.txt',pointer)]:
        before=path.read_text(encoding='utf-8');path.write_text(new,encoding='utf-8')
        changes.append(dict(file=str(path),old=before,new=new,reason='Replace superseded empirical-Z entry points, scope and commands with the fully autoregressive all-n m=20n revision; preserve historical runs.'))
    if not (run.RUN/'entry_point_changes.json').exists():run.atomic(run.RUN/'entry_point_changes.json',changes)


def export_sections():
    text=(run.SIM.parent/'current_working_draft.tex').read_text(encoding='utf-8')
    tables=run.ROOT/'run_v1/tables'
    start=text.index(r'\section{Conditional-generator regularization and memorization diagnostics}')
    end=text.index(r'\section{',start+10)
    (tables/'autoregressive_appendix.tex').write_text(text[start:end],encoding='utf-8')
    start=text.index(r'\subsection{Check for overfitting and data memorization}')
    end=text.index(r'\section{',start+10)
    combined=(tables/'memorization_nhanes_combined.tex').read_text(encoding='utf-8')
    (tables/'memorization_subsection_current.tex').write_text(text[start:end].rstrip()+'\n\n'+combined,encoding='utf-8')


def archive_obsolete_tables():
    names=['conditional_memorization_before_after.csv','conditional_memorization_preview.pdf','conditional_memorization_preview.tex',
        'conditional_revision_tables.aux','conditional_revision_tables.log','conditional_revision_tables.pdf','conditional_revision_tables.tex','tolerance_match_evidence.csv']
    records=[]
    for name in names:
        source=run.ROOT/'run_v1/tables'/name;target=run.RUN/'before'/name
        assert source.resolve().is_relative_to(run.ROOT.resolve()) and target.resolve().is_relative_to(run.RUN.resolve())
        if not source.exists():continue
        if target.exists():
            # On a resumed export, a newly written tolerance-evidence file is
            # current and must not be replaced by the historical file.
            continue
        digest=run.sha(source);source.rename(target)
        records.append(dict(old=str(source),new=str(target),sha256=digest,reason='Superseded empirical-Z diagnostic artifact; retained outside active tables.'))
    if not (run.RUN/'archived_table_artifacts.json').exists():run.atomic(run.RUN/'archived_table_artifacts.json',records)


def main_export():
    run.initialize();start=time.time();run.status(5,0,6,start)
    import sklearn,scipy,platform
    run.atomic(run.RUN/'runtime.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,backend='cpu',inner_threads=1,workers=12))
    overrides=audit_inputs();independent_checks();run.atomic(run.RUN/'result_overrides.json',overrides);run.status(5,1,6,start)
    command('report');change_tables();command('audit');command('memorization_table');run.status(5,2,6,start)
    archive_obsolete_tables()
    for p in (diag.OUTPUT/'tables').glob('*'):
        if p.is_file() and p.suffix in ['.csv','.tex','.html']:shutil.copy2(p,run.ROOT/'run_v1/tables'/p.name)
    (run.ROOT/'run_v1/tables/autoregressive_settings.tex').write_text(selected_table(),encoding='utf-8')
    combined_nhanes();update_draft();update_entry_points();export_sections();run.status(5,3,6,start)
    preview();run.status(5,4,6,start);command('delivery')
    archive=run.ROOT/'run_v1/current_observed_results.zip'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,expected in json.loads(z.read('content_sha256.json')).items():
            import hashlib
            assert hashlib.sha256(z.read(name)).hexdigest()==expected
    run.atomic(run.RUN/'export_ready.json',dict(status='awaiting_visual_review',models=270,downstream_cells=270,table_rows=9,other_results_unchanged=True,finished_unix=time.time()))
    run.status(5,5,6,start)
    print('Numerical audits and exports complete; PDF visual review remains.',flush=True)
