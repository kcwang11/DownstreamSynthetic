"""New four-metric diagnostics for the fully autoregressive Remedy 1 law."""
import time
import numpy as np
from . import ar_experiment as run
from .full_autoregressive import FullAutoregressive
from . import conditional_memorization as old
from .conditional_revision_diagnostics import real_records
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.observed_memorization_w1 import exact_w1
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,PROFILES

OUTPUT=run.RUN/'diagnostics'


def folder(t):g,n,r=t;return OUTPUT/'cases'/old.label((*run.GROUPS[g],n,r))


def evaluate(t):
    g,n,r=t;dataset,outcome=run.GROUPS[g];target=folder(t);target.mkdir(parents=True,exist_ok=True);start=time.time()
    if (target/'metrics.json').exists():return run.read(target/'metrics.json')
    data=np.load(run.RUN/'data'/f'final_{run.key(g,n,r)}.npz');train,test,other=[data[k] for k in ['train','test','other']]
    heldout=np.concatenate((test,other));source=run.final_folder(t)/'model.npz';model=FullAutoregressive.load(source)
    train_score,test_score=model.score(train),model.score(heldout)
    roles=np.array(train_score['nll_roles']);response=roles=='response';zroles=roles=='z'
    seed=old.seed(g,n,r,0);q=model.generate(20000,seed)
    loc,sd=train.mean(0),train.std(0);sd=np.where(sd>1e-8,sd,1.)
    a,b,c=[(x-loc)/sd for x in (train,test,q)]
    previous=run.read(old.OLD/'published_copying_observed/partitions.json')
    partition_seed=next(x['seed'] for x in previous if (x['stage'],x['dataset'],x['outcome'],x['n'],x['replication'])==('original',dataset,outcome,n,r))
    km,tl,pl,history=partition(a,b,partition_seed)
    ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(c,10)]
    wd=[]
    for j in range(3):
        ix=[np.random.default_rng(old.seed(g,n,r,10+j,i)).choice(len(x),500,replace=False) for i,x in enumerate((train,test,q))]
        ta,tb,tq=[x[i] for x,i in zip((train,test,q),ix)]
        wd.append(dict(train_w1=exact_w1(ta,tq,dataset),test_w1=exact_w1(tb,tq,dataset),indices=[i.tolist() for i in ix]))
    tp,hp,qp=[physical(x,dataset,outcome) for x in (train,heldout,q)]
    counts={key:dict(generated=int(interval_mask(tp,qp,dataset,outcome,factor).sum()),heldout=int(interval_mask(tp,hp,dataset,outcome,factor).sum())) for key,factor in PROFILES.items()}
    path=target/'samples.npz'
    np.savez_compressed(path,generated=q,train_mse=train_score['mse'],test_mse=test_score['mse'],
        train_nll=train_score['native_nll'][:,response],test_nll=test_score['native_nll'][:,response],
        train_z_mse=train_score['z_mse'],test_z_mse=test_score['z_mse'],
        train_z_nll=train_score['native_nll'][:,zroles],test_z_nll=test_score['native_nll'][:,zroles])
    k=2 if g==0 else 3;zset=set(map(tuple,train[:,k:]))
    record=dict(dataset=dataset,outcome=outcome,g=g,n=n,replication=r,rank_transform=model.config['rank'],
        train_mse=float(train_score['mse'].mean()),test_mse=float(test_score['mse'].mean()),
        relative_mse_gap_percent=float(100*(test_score['mse'].mean()/train_score['mse'].mean()-1)),
        train_nll=float(train_score['native_nll'][:,response].mean()),test_nll=float(test_score['native_nll'][:,response].mean()),
        nll_gap=float(test_score['native_nll'][:,response].mean()-train_score['native_nll'][:,response].mean()),
        train_z_mse=float(train_score['z_mse'].mean()),test_z_mse=float(test_score['z_mse'].mean()),
        train_z_nll=float(train_score['native_nll'][:,zroles].mean()),test_z_nll=float(test_score['native_nll'][:,zroles].mean()),
        train_mse_by_factor=train_score['mse'].mean(0).tolist(),test_mse_by_factor=test_score['mse'].mean(0).tolist(),
        train_w1=float(np.mean([x['train_w1'] for x in wd])),test_w1=float(np.mean([x['test_w1'] for x in wd])),
        ct_mean=float(np.mean(ct)),ct_draws=ct,partition_seed=partition_seed,partition_cells=km.n_clusters,partition_history=history,
        tolerance_matches=counts['primary']['generated'],generated_records_searched=len(q),heldout_tolerance_matches=counts['primary']['heldout'],
        heldout_records_searched=len(heldout),tolerance_sensitivity=counts,
        generated_training_z_fraction=float(np.mean([tuple(z) in zset for z in q[:,k:]])),
        heldout_training_z_fraction=float(np.mean([tuple(z) in zset for z in heldout[:,k:]])),
        model_path=str(source),model_sha256=run.sha(source),training_sha256=old.fingerprint(train),test_sha256=old.fingerprint(heldout),
        samples_source=str(path),samples_sha256=run.sha(path),generation_seed=seed,w1_sampling=wd,
        selection_sha256=run.sha(run.RUN/'selections_frozen.json'),fully_generated_Z=True,empirical_Z_resampling=False,seconds=time.time()-start)
    run.atomic(target/'metrics.json',record);return record


def report():
    old.RUN=OUTPUT;rows=old.summarize()
    for name in ['conditional_memorization_observed.tex','conditional_results.html']:
        p=OUTPUT/'tables'/name;s=p.read_text()
        s=s.replace("MSE measures error of each Gaussian-mixture factor's conditional mean in its fitted training-standardized target units, using observed preceding residual coordinates; it is not DDPM denoising MSE.",
            "MSE measures response-factor prediction error using observed preceding variables, in each model's fitted training-standardized coordinates, after its fitted numeric rank transformation when selected. It is not DDPM denoising MSE; levels across different rank-transform families are not directly comparable.")
        s=s.replace('Both generators resample training covariates $Z$ by design, so closeness to training records can reflect this reuse.',
            'All covariates $Z$ and responses are generated by fitted autoregressive factors; observed covariate rows are not resampled.')
        s=s.replace('Both generators resample training covariates Z by design, so closeness to training records can reflect this reuse.',
            'All covariates Z and responses are generated by fitted autoregressive factors; observed covariate rows are not resampled.')
        s=s.replace('Negative C_T indicates copying direction; it does not separate resampled covariates from conditional-response copying.',
            'Negative C_T indicates copying direction for fully generated records.')
        s=s.replace('using observed preceding residual coordinates',
            'using observed preceding variables after the fitted numeric rank transformation when selected')
        s=s.replace('There is no universal acceptable-gap threshold.',
            'MSE and native likelihood levels are not compared across different transformation families. There is no universal acceptable-gap threshold.')
        p.write_text(s,encoding='utf-8')
    # Native NLL is no longer a density in original response units for rank
    # models. Label it correctly rather than retaining the old residual caption.
    p=OUTPUT/'tables/conditional_nll_observed.tex';s=p.read_text()
    s=s.replace('The density is evaluated using observed preceding residuals and includes the fitted target-scale Jacobian in experiment units.',
        'The native factor loss is evaluated using observed preceding variables in fitted standardized coordinates, after the numeric rank transformation when selected. Its levels are not compared across different transform families.')
    p.write_text(s,encoding='utf-8')
    zrows=[]
    for g,(dataset,outcome) in enumerate(run.GROUPS):
        for n in [500,2000,8000]:
            rr=[run.read(folder((g,n,r))/'metrics.json') for r in range(30)]
            row=dict(dataset=dataset,outcome=outcome,n=n,models=30,rank_transform=rr[0]['rank_transform'])
            for key in ['train_z_mse','test_z_mse','train_z_nll','test_z_nll','generated_training_z_fraction']:
                row[key]=float(np.mean([r[key] for r in rr]))
            zrows.append(row)
    old.write_csv(OUTPUT/'tables/autoregressive_z_diagnostics.csv',zrows)
    lines=[r'\begin{table}[!h]',r'\centering\small',r'\begin{tabular}{|l|r|l|rr|rr|}',r'\hline',
        r'Dataset & $n$ & Transform & \multicolumn{2}{c|}{Numeric $Z$ MSE} & \multicolumn{2}{c|}{$Z$ native NLL}\\',
        r' & & & Training & Test & Training & Test\\',r'\hline']
    for r in zrows:
        name='Housing' if r['dataset']=='housing' else 'NHANES '+r['outcome'].upper()
        lines.append(' & '.join([name,str(r['n']),'Rank' if r['rank_transform'] else 'Standard']+[f'{r[k]:.4f}' for k in ['train_z_mse','test_z_mse','train_z_nll','test_z_nll']])+r'\\')
    lines += [r'\hline',r'\end{tabular}',r'\caption{Supplementary covariate-factor losses for the full autoregressive Remedy 1 generators. MSE averages the numeric covariate factors; native NLL includes numeric and categorical covariate factors. Numeric factors are scored in fitted standardized coordinates after the rank transformation where selected. Loss levels are not compared across transformation families.}',r'\label{tab:autoregressive-z-diagnostics}',r'\end{table}']
    (OUTPUT/'tables/autoregressive_z_diagnostics.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return rows


def main_run(workers):
    verify_reference()
    tasks=[(g,n,r) for g in range(3) for n in [500,2000,8000] for r in range(30)]
    run.batch(4,tasks,evaluate,workers,lambda t:folder(t)/'metrics.json')
    report()
    (OUTPUT/'METHODS.txt').write_text(
        'Fully learned autoregressive Remedy 1 diagnostics\n\n'
        'All Z coordinates and responses are drawn sequentially from fitted factors. No observed Z row is selected. '
        'Categorical groups use softmax over legal levels; numeric factors use Gaussian mixtures. '
        'Standard and fitted rank-transform families were compared on development records before coefficient analysis.\n\n'
        'The main MSE is response-factor conditional-mean error using observed preceding variables, in fitted standardized numeric coordinates. '
        'Selected rank models are scored after their training-fitted numeric rank transform. '
        'Native response and Z factor NLL and numeric Z MSE are supplementary. '
        'Native losses are not compared across transformation families and do not include an original-coordinate rank-transform Jacobian.\n\n'
        'W1 uses the same generated sample against matched training and test samples of 500 records, repeated three times per model. '
        'The original experiment ground distance is retained. '
        'CT uses the pinned, unmodified authors code, training-standardized complete records, and ten generated blocks of 2000 records. '
        'Negative CT is the copying direction; a large positive value can reflect insufficient distributional fit. '
        'Tolerance lookup uses 20000 generated complete records per model, original recording-based numeric tolerances, and exact categorical coordinates. '
        'Every matching coordinate must belong to the same training record. Half- and double-tolerance sensitivity and held-out match baselines are saved.\n\n'
        'Reporting references exclude development and training records by the existing experiment split rules. '
        'They were inspected in earlier diagnostics and are not an untouched test set. '
        'No universal acceptable threshold or anonymity guarantee is asserted. '
        'Each nine-row summary averages 30 models per row; tolerance counts pool 600000 generated records per row.\n',encoding='utf-8')
    run.atomic(OUTPUT/'complete.json',dict(status='complete',models=270,fully_autoregressive=True,empirical_z_resampling=False))
