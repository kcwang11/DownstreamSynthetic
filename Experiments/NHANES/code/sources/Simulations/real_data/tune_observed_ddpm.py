"""Observed-only DDPM regularization search and separate confirmation pilot.

Run after observed_ddpm_diagnostics completes. No coefficient experiments are
rerun and no original fit is overwritten. Settings freeze before confirmation.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from .observed_ddpm_diagnostics import ROOT,read_csv,seed
from .ddpm_memorization import epsilon_losses,summarize,write_csv,fingerprint,BANDS
from .ddpm_copying import evaluate,holm
from .data import load_california_housing_split
from ..nhanes_design import context as nc
from ..nhanes_design.models import decode_z

CANDIDATES=[dict(width=32,weight_decay=.01,dropout=0.),
            dict(width=64,weight_decay=.01,dropout=.1),
            dict(width=64,weight_decay=.1,dropout=.2),
            dict(width=128,weight_decay=.01,dropout=.1)]
CANDIDATES=[dict(c,horizon=4000) for c in CANDIDATES]+[dict(width=128,weight_decay=.001,dropout=.05,horizon=12000)]
CHECKPOINTS=(250,500,1000,2000,4000)


class RegularizedDenoiser(nn.Module):
    def __init__(self,dimension,width,dropout):
        super().__init__()
        self.register_buffer('frequencies',torch.exp(torch.linspace(0,np.log(1000),16)))
        layers=[];features=dimension+32
        for _ in range(3):
            layers.extend((nn.Linear(features,width),nn.SiLU(),nn.Dropout(dropout)));features=width
        layers.append(nn.Linear(width,dimension));self.net=nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)

    def forward(self,x,t):
        angles=2*torch.pi*t[:,None].float()/199*self.frequencies[None,:]
        return self.net(torch.cat((x,torch.sin(angles),torch.cos(angles)),1))


@dataclass
class TunedDdpm:
    model:object
    location:np.ndarray
    scale:np.ndarray
    betas:object
    bars:object
    dataset:str
    groups:object

    @torch.no_grad()
    def generate(self,size,draw_seed):
        device=self.betas.device
        rng=torch.Generator(device=device).manual_seed(draw_seed)
        parts=[]
        self.model.eval()
        for start in range(0,size,4096):
            x=torch.randn((min(4096,size-start),len(self.location)),generator=rng,device=device)
            for step in range(199,-1,-1):
                epsilon=self.model(x,torch.full((len(x),),step,device=device,dtype=torch.long))
                bar,beta=self.bars[step],self.betas[step]
                x0=(x-(1-bar).sqrt()*epsilon)/bar.sqrt()
                previous=self.bars[step-1] if step else torch.tensor(1.,device=device)
                x=previous.sqrt()*beta/(1-bar)*x0+(1-beta).sqrt()*(1-previous)/(1-bar)*x
                if step:x+=torch.sqrt(beta*(1-previous)/(1-bar))*torch.randn(x.shape,generator=rng,device=device)
            parts.append(x.cpu().numpy().astype(float)*self.scale+self.location)
        values=np.concatenate(parts)
        if self.dataset=='nhanes':values[:,3:]=decode_z(values[:,3:],self.groups)
        assert np.isfinite(values).all()
        return values


def fit(train,validation,config,dataset,groups,fit_seed,device,checkpoints,callback=None):
    """Fixed cosine horizon and private RNG; validation only observes checkpoints."""
    location=train.mean(0);raw_scale=train.std(0);scale=np.where(raw_scale>1e-8,raw_scale,1.)
    data=torch.as_tensor((train-location)/scale,dtype=torch.float32,device=device)
    with torch.random.fork_rng(devices=[] if device=='cpu' else [0]):
        torch.manual_seed(fit_seed)
        model=RegularizedDenoiser(train.shape[1],config['width'],config['dropout']).to(device)
        optimizer_class=torch.optim.Adam if config.get('optimizer')=='Adam' else torch.optim.AdamW
        optimizer=optimizer_class(model.parameters(),lr=.001,weight_decay=config['weight_decay'])
        betas=torch.linspace(1e-4,.02,200,device=device);bars=torch.cumprod(1-betas,0)
        rng=torch.Generator(device=device).manual_seed(fit_seed)
        for update in range(1,max(checkpoints)+1):
            model.train()
            indices=torch.randint(len(train),(512,),generator=rng,device=device)
            t=torch.randint(200,(512,),generator=rng,device=device)
            noise=torch.randn((512,train.shape[1]),generator=rng,device=device)
            a=bars[t,None];noisy=a.sqrt()*data[indices]+(1-a).sqrt()*noise
            optimizer.param_groups[0]['lr']=.001*.5*(1+math.cos(math.pi*(update-1)/(config.get('horizon',4000)-1)))
            optimizer.zero_grad(set_to_none=True)
            objective=((model(noisy,t)-noise)**2).mean()
            if not torch.isfinite(objective):raise ValueError('nonfinite training loss')
            objective.backward();optimizer.step()
            if update in checkpoints and callback is not None:
                generator=TunedDdpm(model.eval(),location,scale,betas,bars,dataset,groups)
                a=epsilon_losses(model,train,location,scale,bars,draws=2,seed=seed(fit_seed,40))
                b=epsilon_losses(model,validation,location,scale,bars,draws=2,seed=seed(fit_seed,41))
                metrics=summarize(a,b,slice(None))
                val_rows=b.astype(float).mean((0,1))
                callback(update,generator,dict(**metrics,validation_mean_se=float(val_rows.std(ddof=1)/np.sqrt(len(val_rows)))))
    return TunedDdpm(model.eval(),location,scale,betas,bars,dataset,groups)


def matrices(dataset,outcome,n):
    """Development people excluded from all three confirmation training samples."""
    if dataset=='nhanes':
        data=nc.load_data();o=0 if outcome=='hdl' else 1
        reserve_indices=data['construction'].copy()
        dev=nc.values(data,reserve_indices,o)
        confirmation=[]
        groups=json.loads((nc.RUN.parent/'cohort_manifest.json').read_text())['categorical_z_groups']
        for rep in range(3):
            train_indices=np.random.default_rng(nc.seed(70,rep)).permutation(data['pool'])[:n]
            hold_indices=np.random.default_rng(seed(800,rep)).permutation(data['holdout'])
            assert not set(reserve_indices)&set(train_indices) and not set(reserve_indices)&set(hold_indices)
            confirmation.append((nc.values(data,train_indices,o),nc.values(data,hold_indices,o),
                                 dict(training_indices=train_indices.tolist(),holdout_indices=hold_indices.tolist())))
    else:
        full=load_california_housing_split(save_artifacts=False).full.matrix_xy_z()
        # Only this n is being tuned; all three confirmation training sets excluded.
        from .within_sample_kernel import BASE_SEED,_seed
        trains=[np.random.default_rng(_seed(BASE_SEED,n,rep,1)).choice(len(full),n,replace=False) for rep in range(3)]
        available=np.setdiff1d(np.arange(len(full)),np.unique(np.concatenate(trains)))
        reserve_indices=np.random.default_rng(seed(801,n)).choice(available,4000,replace=False)
        dev=full[reserve_indices];confirmation=[];groups=[]
        for rep,train_indices in enumerate(trains):
            available=np.setdiff1d(np.arange(len(full)),np.r_[train_indices,reserve_indices])
            hold_indices=np.random.default_rng(seed(802,n,rep)).choice(available,4000,replace=False)
            assert not set(reserve_indices)&set(train_indices) and not set(reserve_indices)&set(hold_indices)
            confirmation.append((full[train_indices],full[hold_indices],dict(training_indices=train_indices.tolist(),holdout_indices=hold_indices.tolist())))
    return dev,reserve_indices,confirmation,groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics',type=Path,default=ROOT/'observed_ddpm_diagnostics')
    parser.add_argument('--output',type=Path,default=ROOT/'observed_ddpm_retuning_v3')
    parser.add_argument('--reuse-development',type=Path)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    assert (args.diagnostics/'complete.json').exists(),'Finish observed diagnostics first'
    root=args.output;root.mkdir(parents=True,exist_ok=False);(root/'models').mkdir();(root/'arrays').mkdir()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    summaries=read_csv(args.diagnostics/'across_replications.csv')
    # Redo groups with copying evidence, rather than interpreting every small
    # positive denoising gap as proof of generated-record copying.
    redo=[r for r in summaries if any(int(r[field])>0 for field in
                                    ('global_copying_detections','local_copying_detections','near_excess_detections'))]
    write_csv(root/'groups_requiring_attention.csv',redo)
    protocol=dict(scope='observed Housing and NHANES; beta_hat_real only',candidates=CANDIDATES,
                  checkpoints=list(CHECKPOINTS),supplemental_checkpoints=[8000,12000],learning_rate=.001,batch_size=512,cosine_horizon='candidate-specific 4000 or 12000',
                  development_splits=2,confirmation_replications=[0,1,2],generated_per_confirmation=20000,
                  optimizer='AdamW; decoupled weight decay',development_generation_records=8000,
                  selection='Screen out candidate/update pairs with detected development copying in either split. Among the remainder within one SE of the best validation loss, select the smallest development gap. If none meet the copying screen, report failure. No selection for a zero gap by accepting unit-loss models.',
                  caveat='Development tests are selection screens, not confirmatory p-values. A nonzero denoising gap can remain. Final holdout is not used to choose settings.',
                  unchanged='Original models and coefficient results are read-only; full coefficient/release sweeps are outside this tuning pilot.')
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[];selected=[];contexts={}
    if args.reuse_development:
        old_protocol=json.loads((args.reuse_development/'protocol.json').read_text())
        assert old_protocol['optimizer']=='AdamW; decoupled weight decay'
        assert not (args.reuse_development/'selections_frozen.json').exists(),'Reuse development only before confirmation begins'
        for raw in read_csv(args.reuse_development/'development.csv'):
            row=dict(raw)
            for key in ('n','split','candidate','updates','development_copying_rejections'):row[key]=int(row[key])
            for key in row:
                if key not in ('dataset','outcome','n','split','candidate','updates','development_copying_rejections','noise_draw_gaps'):
                    row[key]=float(row[key])
            rows.append(row)
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        for g,group in enumerate(redo):
            dataset,outcome,n=group['dataset'],group['outcome'],int(group['n'])
            dev,reserve,confirmation,groups=matrices(dataset,outcome,n)
            contexts[g]=(confirmation,groups)
            (root/f'{dataset}_{outcome}_n{n}_splits.json').write_text(json.dumps(dict(reserve_indices=reserve.tolist(),confirmation=[r[2] for r in confirmation]),indent=2))
            for split in range(2):
                order=np.random.default_rng(seed(810,g,split)).permutation(len(dev))
                train=dev[order[:n]];valid=dev[order[n:n+1000]]
                calibration=dev[order[n+1000:n+2000]]
                assert len(valid)==1000 and len(calibration)==1000
                location=train.mean(0);scale=np.where(train.std(0)>1e-8,train.std(0),1.)
                clean=(train-location)/scale;tree=cKDTree(clean)
                local_scale=tree.query(clean,k=51,workers=1)[0][:,1:].mean(1)
                partition=KMeans(n_clusters=10,n_init=10,random_state=seed(812,g,split)).fit(clean)
                for candidate,config in enumerate(CANDIDATES):
                    checkpoints=CHECKPOINTS if config['horizon']==4000 else CHECKPOINTS+(8000,12000)
                    completed=[r for r in rows if r['dataset']==dataset and r['outcome']==outcome and r['n']==n and r['split']==split and r['candidate']==candidate]
                    if {r['updates'] for r in completed}==set(checkpoints):continue
                    # If an interrupted candidate lacks checkpoints, rerun that
                    # candidate and replace its incomplete development records.
                    rows[:]=[r for r in rows if r not in completed]
                    def callback(update,generator,metrics):
                        generated=generator.generate(8000,seed(813,g,split))
                        copying,local,copies,_=evaluate(train,valid,calibration,generated,generator.location,generator.scale,partition,tree,local_scale)
                        pvalues=[copying['global_p'],copying['stratified_p']]+[r['p'] for r in local]+[r['p'] for r in copies if r['definition'].startswith('calibrated_')]
                        metrics.update(development_delta=copying['global_delta'],development_copying_rejections=int(sum(holm(pvalues)<.05)))
                        rows.append(dict(dataset=dataset,outcome=outcome,n=n,split=split,candidate=candidate,updates=update,**metrics))
                    fit(train,valid,config,dataset,groups,seed(811,g,split,candidate),args.device,checkpoints,callback)
                    write_csv(root/'development.csv',rows)
                    print(json.dumps(dict(event='candidate_complete',dataset=dataset,outcome=outcome,n=n,split=split,candidate=candidate)),flush=True)
            choices=[]
            for candidate in range(len(CANDIDATES)):
                checkpoints=CHECKPOINTS if CANDIDATES[candidate]['horizon']==4000 else CHECKPOINTS+(8000,12000)
                for updates in checkpoints:
                    subset=[r for r in rows if r['dataset']==dataset and r['outcome']==outcome and r['n']==n and r['candidate']==candidate and r['updates']==updates]
                    gap=float(np.mean([r['gap_test_minus_train'] for r in subset]))
                    se=float(np.sqrt(sum(r['row_se_gap']**2+r['noise_mc_se_gap']**2 for r in subset))/len(subset))
                    choices.append(dict(candidate=candidate,updates=updates,validation_loss=float(np.mean([r['test_loss'] for r in subset])),
                                        validation_se=float(np.sqrt(sum(r['validation_mean_se']**2 for r in subset))/len(subset)),
                                        development_gap=gap,development_gap_se=se,
                                        copying_rejections=sum(r['development_copying_rejections'] for r in subset),
                                        screen_pass=all(r['development_copying_rejections']==0 for r in subset)))
            eligible=[r for r in choices if r['screen_pass']]
            if not eligible:
                selected.append(dict(dataset=dataset,outcome=outcome,n=n,status='no_candidate_passed',choices=choices));continue
            best=min(eligible,key=lambda r:r['validation_loss'])
            close=[r for r in eligible if r['validation_loss']<=best['validation_loss']+best['validation_se']]
            winner=min(close,key=lambda r:(max(r['development_gap'],0),r['validation_loss'],r['updates']))
            selected.append(dict(dataset=dataset,outcome=outcome,n=n,status='selected',**winner,hyperparameters=CANDIDATES[winner['candidate']],choices=choices))
            (root/'selections_in_progress.json').write_text(json.dumps(selected,indent=2))
        # Every group choice is frozen before reading any confirmation loss or generation results.
        (root/'selections_frozen.json').write_text(json.dumps(selected,indent=2))
        confirmation_rows=[];tests=[];extraction=[]
        for g,selection in enumerate(selected):
            if selection['status']!='selected':continue
            dataset,outcome,n=selection['dataset'],selection['outcome'],selection['n']
            confirmation,groups=contexts[g]
            for rep,(train,holdout,provenance) in enumerate(confirmation):
                model=fit(train,None,selection['hyperparameters'],dataset,groups,seed(820,g,rep),args.device,[selection['updates']])
                stem=f'{dataset}_{outcome}_n{n}_rep{rep}'
                torch.save(dict(generator=model,selection=selection,provenance=provenance),root/'models'/f'{stem}.pt')
                a=epsilon_losses(model.model,train,model.location,model.scale,model.bars,draws=4,seed=seed(821,g,rep))
                b=epsilon_losses(model.model,holdout,model.location,model.scale,model.bars,draws=4,seed=seed(822,g,rep))
                loss=summarize(a,b,slice(None))
                # Fair baseline comparison: the same real records and added noise.
                if dataset=='housing':
                    original=torch.load(ROOT/'within_sample_ddpm_models'/f'n{n}_rep{rep}.pt',weights_only=False,map_location=args.device)['generator']
                    original_net,original_bars=original.model,original.alpha_bars
                else:
                    import joblib
                    original=joblib.load(nc.RUN/'cases'/f"observed_{0 if outcome=='hdl' else 1}_n{n}_r{rep}"/'joint.joblib')
                    original_net,original_bars=original.net.to(args.device),original.bars.to(args.device)
                np.testing.assert_allclose(original.location,model.location,rtol=0,atol=1e-12)
                old_a=epsilon_losses(original_net,train,original.location,original.scale,original_bars,draws=4,seed=seed(821,g,rep))
                old_b=epsilon_losses(original_net,holdout,original.location,original.scale,original_bars,draws=4,seed=seed(822,g,rep))
                original_loss=summarize(old_a,old_b,slice(None))
                loss.update(original_train_loss=original_loss['train_loss'],original_test_loss=original_loss['test_loss'],
                            original_relative_gap=original_loss['relative_gap'],
                            test_loss_change_percent=100*(loss['test_loss']/original_loss['test_loss']-1))
                clean=(train-model.location)/model.scale;tree=cKDTree(clean)
                local_scale=tree.query(clean,k=51,workers=1)[0][:,1:].mean(1)
                partition=KMeans(n_clusters=10,n_init=10,random_state=seed(823,g,rep)).fit(clean)
                generated=model.generate(20000,seed(824,g,rep))
                metrics,local,copies,details=evaluate(train,holdout[:2000],holdout[2000:],generated,model.location,model.scale,partition,tree,local_scale)
                identity=dict(dataset=dataset,outcome=outcome,n=n,replication=rep)
                confirmation_rows.append(dict(**identity,updates=selection['updates'],width=selection['hyperparameters']['width'],**loss,**metrics))
                tests.extend([dict(**identity,test='global',p=metrics['global_p']),dict(**identity,test='stratified',p=metrics['stratified_p'])])
                tests.extend(dict(**identity,test=f"cell_{r['cell']}",p=r['p']) for r in local)
                extraction.extend(dict(**identity,**r) for r in copies)
                np.savez_compressed(root/'arrays'/f'{stem}.npz',train=train,holdout=holdout,generated=generated,
                                    generated_ratio=details[2]['ratio'],generated_distance=details[2]['distance'])
                write_csv(root/'confirmation.csv',confirmation_rows)
                print(json.dumps(dict(event='confirmation_complete',**identity,relative_loss_gap=loss['relative_gap'],delta=metrics['global_delta'])),flush=True)
        for records in (tests,extraction):
            for row,p in zip(records,holm([r['p'] for r in records])):row['p_holm']=float(p)
        if tests:write_csv(root/'confirmation_copying.csv',tests)
        if extraction:write_csv(root/'confirmation_extraction.csv',extraction)
        findings=[]
        for selection in selected:
            dataset,outcome,n=selection['dataset'],selection['outcome'],selection['n']
            matches=lambda r:r['dataset']==dataset and r['outcome']==outcome and r['n']==n
            c=[r for r in confirmation_rows if matches(r)]
            if not c:
                findings.append(dict(dataset=dataset,outcome=outcome,n=n,status='no_candidate_passed'));continue
            t=[r for r in tests if matches(r)];e=[r for r in extraction if matches(r)]
            copying=sum(r['p_holm']<.05 for r in t)
            near=sum(r['p_holm']<.05 for r in e if r['definition'].startswith('calibrated_'))
            mean_gap=float(np.mean([r['relative_gap'] for r in c]))
            absolute_gap=float(np.mean([r['gap_test_minus_train'] for r in c]))
            gap_se=float(np.sqrt(sum(r['row_se_gap']**2+r['noise_mc_se_gap']**2 for r in c))/len(c))
            gap_pass=absolute_gap<=1.645*gap_se
            status=('no_overfitting_detected' if gap_pass else 'loss_gap_still_detected') if copying==0 and near==0 else 'copying_still_detected'
            findings.append(dict(dataset=dataset,outcome=outcome,n=n,status=status,
                                 confirmation_models=len(c),updates=selection['updates'],**selection['hyperparameters'],
                                 mean_relative_loss_gap_percent=100*mean_gap,
                                 mean_absolute_gap=absolute_gap,descriptive_gap_se=gap_se,loss_gap_screen_pass=gap_pass,
                                 copying_rejections=copying,calibrated_near_rejections=near,
                                 mean_test_loss=float(np.mean([r['test_loss'] for r in c])),
                                 original_relative_loss_gap_percent=float(np.mean([100*r['original_relative_gap'] for r in c])),
                                 mean_test_loss_change_percent=float(np.mean([r['test_loss_change_percent'] for r in c]))))
        write_csv(root/'findings.csv',findings)
        lines=['Observed DDPM retuning: development search and confirmation pilot','',
               'Only observed Housing and NHANES. Targets remain beta_hat_real. No original fit or coefficient result was changed.',
               'Groups requiring attention are those with adjusted copying evidence in the original full diagnostics.',
               'Candidate/checkpoint choices use only development data and freeze before confirmation. Confirmation uses original training samples at replications 0,1,2.',
               'No detected copying is not proof of no memorization. Inspect the remaining denoising gaps and validation losses.', '',]
        for finding in findings:lines.append(json.dumps(finding));print(json.dumps(finding),flush=True)
        (root/'report.txt').write_text('\n'.join(lines)+'\n')
        (root/'complete.json').write_text(json.dumps(dict(groups=len(redo),confirmation_models=len(confirmation_rows),wall_seconds=time.perf_counter()-started),indent=2))


if __name__=='__main__':main()
