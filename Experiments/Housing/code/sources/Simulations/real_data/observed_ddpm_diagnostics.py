"""HISTORICAL custom-inference implementation; copying decisions superseded.

Use published_copying.py for current copying evaluation. Existing loss results
are retained. This module remains only to reproduce the historical outputs.

The scientific comparison is to beta_hat_real. No population-truth experiment
is evaluated. Existing observed Housing results are reused without changing them.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from .ddpm_memorization import epsilon_losses, summarize, fingerprint, write_csv, BANDS
from .ddpm_copying import evaluate, holm
from ..nhanes_design import context as nc
from ..nhanes_design.models import decode_z

ROOT = Path(__file__).with_name('results')
BASE = 2026112301


def seed(*parts):
    return int(np.random.SeedSequence([BASE,*parts]).generate_state(1)[0])


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class NhanesSampler:
    """Same ancestral sampler and categorical decoding as the saved model.

    CPU execution reproduces the original sampler exactly at a fixed seed. CUDA
    uses its own Gaussian RNG for new diagnostic draws, with the same law.
    """
    def __init__(self, fitted, device):
        self.model = fitted.net.to(device).eval()
        self.location, self.scale, self.groups = fitted.location, fitted.scale, fitted.groups
        self.betas, self.bars = fitted.betas.to(device), fitted.bars.to(device)
        self.device = torch.device(device)

    @torch.no_grad()
    def generate(self, size, draw_seed):
        result = []
        rng = torch.Generator(device=self.device).manual_seed(int(draw_seed))
        for first in range(0,size,8192):
            current = torch.randn((min(8192,size-first),len(self.location)),generator=rng,device=self.device)
            for step in reversed(range(len(self.betas))):
                eps = self.model(current,torch.full((len(current),),step,dtype=torch.long,device=self.device))
                bar,beta = self.bars[step],self.betas[step]
                x0 = (current-torch.sqrt(1-bar)*eps)/torch.sqrt(bar)
                previous = self.bars[step-1] if step else torch.tensor(1.,device=self.device)
                current = torch.sqrt(previous)*beta/(1-bar)*x0+torch.sqrt(1-beta)*(1-previous)/(1-bar)*current
                if step:
                    current += torch.sqrt(beta*(1-previous)/(1-bar))*torch.randn(current.shape,generator=rng,device=self.device)
            result.append(current.cpu().numpy().astype(float)*self.scale+self.location)
        values = np.vstack(result)
        values[:,3:] = decode_z(values[:,3:],self.groups)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite diagnostic generation')
        return values


def load_nhanes(outcome,n,rep,device):
    folder = nc.RUN/'cases'/f'observed_{outcome}_n{n}_r{rep}'
    model_file = folder/'joint.joblib'
    fitted = joblib.load(model_file)
    data = nc.load_data()
    order = np.random.default_rng(nc.seed(70,rep)).permutation(data['pool'])
    train_indices = order[:n]
    train = nc.values(data,train_indices,outcome)
    saved = joblib.load(folder/'context.joblib')
    assert nc.fingerprint(train)==saved['training_sha256']
    np.testing.assert_allclose(fitted.location,train.mean(0),rtol=0,atol=1e-12)
    scale = train.std(0)
    np.testing.assert_allclose(fitted.scale,np.where(scale>1e-8,scale,1),rtol=0,atol=1e-12)
    holdout_indices = np.random.default_rng(seed(rep,1)).permutation(data['holdout'])
    assert len(holdout_indices)==4000
    assert not set(holdout_indices)&set(train_indices)
    assert not set(holdout_indices)&set(data['construction'])
    holdout = nc.values(data,holdout_indices,outcome)
    # The first loaded model verifies CPU sampler equivalence on real weights.
    if outcome==0 and n==500 and rep==0:
        native = fitted.generate(32,seed(99))
        np.testing.assert_array_equal(native,NhanesSampler(fitted,'cpu').generate(32,seed(99)))
    selection = json.loads((nc.RUN/'selection'/f'observed_{outcome}.json').read_text())
    provenance = dict(model_path=str(model_file),model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                      train_indices=train_indices.tolist(),holdout_indices=holdout_indices.tolist(),
                      train_person_ids=data['person_id'][train_indices].tolist(),holdout_person_ids=data['person_id'][holdout_indices].tolist(),
                      construction_indices=data['construction'].tolist(),training_sha256=fingerprint(train),
                      holdout_sha256=fingerprint(holdout),beta_hat_real=saved['beta_real'].tolist(),
                      selected_ddpm=selection['ddpm'],target='beta_hat_real',
                      selection='separate construction/development reserve; fixed updates; no final-holdout early stopping')
    return NhanesSampler(fitted,device),train,holdout,provenance


def reuse_housing(destination):
    loss_root = ROOT/'ddpm_memorization_full'
    copy_root = ROOT/'ddpm_copying_full'
    assert (loss_root/'complete.json').exists() and (copy_root/'complete.json').exists()
    manifests = [r for r in json.loads((copy_root/'manifest.json').read_text()) if r['experiment']=='housing']
    assert len(manifests)==90
    for row in manifests:
        file = Path(row['model_path'])
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row['model_sha256']
    copied = {}
    for label,file,source in [('loss','summary.csv',loss_root),('timesteps','timesteps.csv',loss_root),
                              ('models','models.csv',copy_root),('tests','three_sample_tests.csv',copy_root),
                              ('extraction','extraction.csv',copy_root)]:
        rows = [r for r in read_csv(source/file) if r['experiment']=='housing']
        for row in rows:
            row['dataset']='housing';row['outcome']='medhouseval';row['experiment']='observed'
        write_csv(destination/f'housing_{label}.csv',rows)
        copied[label]=rows
    (destination/'housing_manifest.json').write_text(json.dumps(manifests,indent=2))
    return copied


def adjust(rows):
    for source in ('ddpm','negative_control','exact_control','near_control'):
        subset = [r for r in rows if r['source']==source]
        for row,value in zip(subset,holm([float(r['p']) for r in subset])):
            row['p_holm']=float(value)


def finish(root,housing,loss,models,tests,extraction):
    loss = housing['loss']+loss
    tests = housing['tests']+tests
    extraction = housing['extraction']+extraction
    # Recompute correction over the requested scope only, not the former scope.
    adjust(tests);adjust(extraction)
    summaries=[]
    for dataset,outcome in [('housing','medhouseval'),('nhanes','hdl'),('nhanes','sbp')]:
        for n in (500,2000,8000):
            identity=lambda r:r['dataset']==dataset and r['outcome']==outcome and int(r['n'])==n
            l=[r for r in loss if identity(r) and r['band']=='all']
            assert len(l)==30
            t=[r for r in tests if identity(r) and r['source']=='ddpm']
            e=[r for r in extraction if identity(r) and r['source']=='ddpm']
            q=[r for r in e if r['definition']=='calibrated_ratio_q0.01']
            exact=[r for r in e if r['definition']=='exact']
            summaries.append(dict(dataset=dataset,outcome=outcome,n=n,models=30,
                mean_train_loss=float(np.mean([float(r['train_loss']) for r in l])),
                mean_test_loss=float(np.mean([float(r['test_loss']) for r in l])),
                mean_relative_loss_gap_percent=float(np.mean([100*float(r['relative_gap']) for r in l])),
                sd_relative_loss_gap_percent=float(np.std([100*float(r['relative_gap']) for r in l],ddof=1)),
                positive_loss_gap_models=sum(float(r['gap_test_minus_train'])>0 for r in l),
                global_copying_detections=sum(r['test']=='global' and float(r['p_holm'])<.05 for r in t),
                stratified_copying_detections=sum(r['test']=='stratified' and float(r['p_holm'])<.05 for r in t),
                local_copying_detections=len({int(r['replication']) for r in t if r['test'].startswith('cell_') and float(r['p_holm'])<.05}),
                exact_hits=sum(int(r['generated_hits']) for r in exact),
                near_generated_percent=float(np.mean([100*float(r['generated_rate']) for r in q])),
                near_test_percent=float(np.mean([100*float(r['test_rate']) for r in q])),
                near_excess_detections=sum(float(r['p_holm'])<.05 for r in q)))
    write_csv(root/'loss_summary.csv',loss)
    write_csv(root/'three_sample_tests.csv',tests)
    write_csv(root/'extraction.csv',extraction)
    write_csv(root/'across_replications.csv',summaries)
    assert len(loss)==270*5 and all(r['experiment']=='observed' for r in loss)
    controls=[]
    for source in ('negative_control','exact_control','near_control'):
        subset=[r for r in tests if r['source']==source]
        controls.append(dict(source=source,global_detections=sum(r['test']=='global' and float(r['p_holm'])<.05 for r in subset),
                             local_model_detections=len({(r['dataset'],r['outcome'],int(r['n']),int(r['replication'])) for r in subset if r['test'].startswith('cell_') and float(r['p_holm'])<.05})))
    validation=dict(status='passed',scope='observed Housing and NHANES; target beta_hat_real',models=270,
                    reused_housing_models=90,new_nhanes_models=180,
                    three_sample_family_size=sum(r['source']=='ddpm' for r in tests),
                    extraction_family_size=sum(r['source']=='ddpm' for r in extraction),controls=controls)
    (root/'validation.json').write_text(json.dumps(validation,indent=2))
    lines=['Observed Housing and NHANES: DDPM memorization diagnostics','',
           'Scope: comparison to beta_hat_real only. Housing: 90 models. NHANES: HDL and SBP, 90 models each.',
           'Housing records are reused from completed observed-data diagnostics; no generator was refitted.',
           'Holm corrections are recomputed across these 270 models, separately for three-sample and extraction families.',
           'Near flags use an independent-calibration first-percentile cutoff. Flags are unusual proximity, not proven copies.',
           'Detection criterion: one-sided Holm-adjusted p<.05. Non-detection is not proof of absence.', '',
           'dataset / outcome / n / mean relative loss gap / global detections / local detections / near generated vs real']
    for row in summaries:
        lines.append(f"{row['dataset']} / {row['outcome']} / {row['n']} / {row['mean_relative_loss_gap_percent']:.3f}% / "
                     f"{row['global_copying_detections']}/30 / {row['local_copying_detections']}/30 / {row['near_generated_percent']:.3f}% vs {row['near_test_percent']:.3f}%")
        print(json.dumps(row),flush=True)
    lines+=['',f"Exact five-coordinate (Housing) or 21-coordinate (NHANES) matches across all generated records: {sum(r['exact_hits'] for r in summaries)}.",
            'NHANES denoising is evaluated before categorical decoding. Copying is evaluated after the original categorical decoding and continuous-Z clipping.',
            'NHANES loss uses all 4000 holdout people; copying uses 2000 test and 2000 calibration people. Negative controls compare separate 1000-person halves of the test set.',
            'No holdout person was used in model training or construction/development selection.',
            'There is no literature-wide acceptable copy rate. Compare near flags with independent real baselines; proximity tests do not certify privacy or downstream-estimator accuracy.',
            'The small-n loss gaps and copying tests measure distinct behavior. See OBSERVED_DDPM_DIAGNOSTICS.txt for methods and limitations.']
    (root/'report.txt').write_text('\n'.join(lines)+'\n')
    return validation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'observed_ddpm_diagnostics')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    root=args.output;root.mkdir(parents=True,exist_ok=False);(root/'nhanes_cases').mkdir()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    started=time.perf_counter()
    config=dict(scope='observed only; Housing and NHANES; beta_hat_real',n=[500,2000,8000],replications=30,
                nhanes_outcomes=['hdl','sbp'],loss_noise_draws=4,loss_timesteps=200,generated_records_per_model=20000,
                nhanes_loss_holdout=4000,nhanes_copy_test=2000,nhanes_calibration=2000,
                nhanes_negative_control_reference=1000,nhanes_negative_control_queries=1000,
                metric='Euclidean in saved training-standardized coordinates',device=args.device,base_seed=BASE,
                reuse_housing='read existing observed-data rows and verify saved-model hashes',
                correction='Holm across observed Housing and both NHANES outcomes, separately for three-sample and extraction families')
    (root/'config.json').write_text(json.dumps(config,indent=2))
    housing=reuse_housing(root)
    loss=[];timesteps=[];models=[];tests=[];extraction=[];manifests=[]
    with threadpool_limits(limits=1):
        for outcome,name in enumerate(('hdl','sbp')):
            for n in (500,2000,8000):
                for rep in range(30):
                    t=time.perf_counter()
                    generator,train,holdout,provenance=load_nhanes(outcome,n,rep,args.device)
                    identity=dict(dataset='nhanes',outcome=name,experiment='observed',n=n,replication=rep)
                    values=[]
                    for split,matrix in enumerate((train,holdout)):
                        values.append(epsilon_losses(generator.model,matrix,generator.location,generator.scale,generator.bars,
                                                     draws=4,seed=seed(outcome,n,rep,10+split)))
                    for band,(lo,hi) in BANDS.items():
                        loss.append(dict(**identity,band=band,train_records=n,test_records=len(holdout),**summarize(*values,slice(lo,hi))))
                    for step in range(200):
                        timesteps.append(dict(**identity,timestep=step,**summarize(*values,slice(step,step+1))))
                    test,calibration=holdout[:2000],holdout[2000:]
                    clean=(train-generator.location)/generator.scale
                    tree=cKDTree(clean)
                    local_scale=tree.query(clean,k=51,workers=1)[0][:,1:].mean(1)
                    assert (local_scale>0).all()
                    partition=KMeans(n_clusters=10,n_init=10,random_state=seed(outcome,n,rep,20)).fit(clean)
                    generated=generator.generate(20000,seed(outcome,n,rep,21))
                    rng=np.random.default_rng(seed(outcome,n,rep,22))
                    exact=train[rng.integers(n,size=2000)].copy()
                    # Preserve legal categorical values in the near-copy control.
                    near=exact.copy();near[:,:7]+=.001*rng.normal(size=(2000,7))*generator.scale[:7]
                    for source,points in [('ddpm',generated),('negative_control',test[1000:]),('exact_control',exact),('near_control',near)]:
                        reference=test[:1000] if source=='negative_control' else test
                        metrics,local,copies,details=evaluate(train,reference,calibration,points,generator.location,generator.scale,partition,tree,local_scale)
                        tests.extend([dict(**identity,source=source,test='global',cell=-1,p=metrics['global_p'],z=metrics['global_z'],delta=metrics['global_delta']),
                                      dict(**identity,source=source,test='stratified',cell=-1,p=metrics['stratified_p'],z=metrics['stratified_z'],delta=None)])
                        tests.extend(dict(**identity,source=source,test=f"cell_{r['cell']}",cell=r['cell'],p=r['p'],z=r['z'],delta=r['delta']) for r in local)
                        extraction.extend(dict(**identity,source=source,**r) for r in copies)
                        if source=='ddpm':
                            models.append(dict(**identity,**metrics))
                            g=details[2];order=np.argsort(g['ratio'])[:20]
                            pairs=[]
                            for index in order:
                                target=int(g['index'][index])
                                row=dict(generated_index=int(index),training_index=target,training_person_id=provenance['train_person_ids'][target],
                                         distance=float(g['distance'][index]),local_ratio=float(g['ratio'][index]),exact=bool(np.array_equal(points[index],train[target])))
                                row.update({f'generated_{j}':float(v) for j,v in enumerate(points[index])})
                                row.update({f'training_{j}':float(v) for j,v in enumerate(train[target])})
                                pairs.append(row)
                            stem=f'{name}_n{n}_rep{rep}'
                            write_csv(root/'nhanes_cases'/f'{stem}_nearest.csv',pairs)
                            np.savez_compressed(root/'nhanes_cases'/f'{stem}.npz',train=train,holdout=holdout,generated=generated,
                                                generated_ratio=g['ratio'],generated_distance=g['distance'],generated_training_index=g['index'],
                                                cluster_centers=partition.cluster_centers_,location=generator.location,scale=generator.scale)
                    manifests.append(dict(**identity,**provenance,generated_sha256=fingerprint(generated),
                                          generation_seed=seed(outcome,n,rep,21),loss_train_seed=seed(outcome,n,rep,10),loss_test_seed=seed(outcome,n,rep,11)))
                    write_csv(root/'nhanes_loss.csv',loss)
                    write_csv(root/'nhanes_timesteps.csv',timesteps)
                    write_csv(root/'nhanes_models.csv',models)
                    write_csv(root/'nhanes_tests_unadjusted.csv',tests)
                    write_csv(root/'nhanes_extraction_unadjusted.csv',extraction)
                    (root/'nhanes_manifest.json').write_text(json.dumps(manifests,indent=2))
                    print(json.dumps(dict(**identity,completed=len(models),relative_loss_gap=loss[-5]['relative_gap'],delta=models[-1]['global_delta'],seconds=time.perf_counter()-t)),flush=True)
    validation=finish(root,housing,loss,models,tests,extraction)
    (root/'complete.json').write_text(json.dumps(dict(**validation,wall_seconds=time.perf_counter()-started),indent=2))


if __name__=='__main__':main()
