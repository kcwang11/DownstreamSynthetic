"""Paired downstream fits and separate Z/response diagnostics; no selection."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import shutil
import time
import numpy as np
import ot
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import NearestNeighbors
from . import housing_ddpm_full30 as p
from . import conditional_diffusion_common as c
from .housing_ddpm_a5a_metrics import conditional_w1
from Simulations.real_data.data import TabularSample
from Simulations.real_data.nuisance import cross_fitted_nuisance_predictions,PRIMARY_NUISANCE_SETTINGS
from Simulations.real_data.observed_memorization_w1 import exact_w1,cost_matrix
from Simulations.real_data.published_copying import partition,reference_score,verify_reference
from Simulations.real_data.recording_precision_lookup import physical,interval_mask,PROFILES


def initialize_evaluation():
    verify_reference();proto=c.read(p.RUN/'protocol.json');paths=[]
    (p.RUN/'geometry').mkdir(exist_ok=True)
    for n in [500,2000,8000]:
        source=c.ROOT/'housing_ddpm_a5a_retry_20261123/run_v1/means'/f'dev_n{n}'/'reference_geometry.json'
        shutil.copy2(source,p.RUN/'geometry'/f'n{n}.json');paths.append(source)
        for r in [0,1]:
            k=p.key(n,r)
            for folder,names in [(p.OLD/'mean_models'/k/'boosted',['means.joblib','residuals.npz','complete.json']),
                    (p.OLD/'z_models'/f'd0_n{n}_r{r}',['model.npz','losses.npz','complete.json']),
                    (p.OLD/'z_draws'/k,['diagnostic.npz','release.npz']),
                    (p.OLD/'models/boosted_residual'/k,['model.npz','losses.npz','complete.json'])]:
                paths.extend(folder/name for name in names)
            paths.extend([p.OLD/'draws/boosted_residual'/f'{k}.npz',p.OLD/'analysis/boosted_residual/cells'/f'{k}_m{20*n}.json',
                p.OLD/'analysis/boosted_residual/cells'/f'{k}_m{20*n}.npz',c.ROOT/'housing_ddpm_a5a_retry_20261123/run_v1/old_comparison'/f'{k}.json'])
    for path in paths:
        if str(path) in proto['input_sha256']:assert proto['input_sha256'][str(path)]==c.sha(path)
        else:proto['input_sha256'][str(path)]=c.sha(path)
    proto['evaluation_inputs_registered_unix']=time.time();c.atomic(p.RUN/'protocol.json',proto)


def physical_values(x,z_only):
    if z_only:x=np.column_stack((np.ones((len(x),2)),x))
    return physical(x,'housing','medhouseval')


def diagnostics(n,r,train,test,other,q,release,anchor,z_only):
    w=[]
    for draw in anchor['w1_sampling']:
        a,b,g=[x[ix] for x,ix in zip([train,test,q],draw['indices'])]
        if z_only:
            mass=np.full(500,1/500);w.append([float(ot.emd2(mass,mass,cdist(a,g),numThreads=1)),float(ot.emd2(mass,mass,cdist(b,g),numThreads=1))])
        else:w.append([exact_w1(a,g,'housing'),exact_w1(b,g,'housing')])
    location=train.mean(0);scale=np.maximum(train.std(0),1e-8)
    a,b,g,control=[(x-location)/scale for x in [train,test,q,other]]
    km,tl,pl,history=partition(a,b,anchor['partition_seed'])
    ct=[reference_score(a,b,block,tl,pl,km.predict(block))['ct'] for block in np.split(g,10)]
    rng=np.random.default_rng(c.seed(2026112391,n,r,int(z_only)));null=[]
    for _ in range(20):
        block=control[rng.integers(len(control),size=2000)];null.append(reference_score(a,b,block,tl,pl,km.predict(block))['ct'])
    tp,qp,hp,rp=[physical_values(x,z_only) for x in [train,q,np.vstack((test,other)),release]]
    counts={name:dict(generated=int(interval_mask(tp,qp,'housing','medhouseval',factor).sum()),heldout=int(interval_mask(tp,hp,'housing','medhouseval',factor).sum())) for name,factor in PROFILES.items()}
    release_matches=int(interval_mask(tp,rp,'housing','medhouseval').sum());tw,vw=np.mean(w,0)
    record=dict(train_w1=float(tw),test_w1=float(vw),w1_gap_percent=float(100*(vw/tw-1)),ct=float(np.mean(ct)),ct_draws=ct,
        ct_floor=float(np.quantile(null,.05)),real_control_ct_draws=null,tolerance_matches=counts['primary']['generated'],heldout_matches=counts['primary']['heldout'],
        generated_records=len(q),heldout_records=len(hp),tolerance_sensitivity=counts,actual_release_matches=release_matches,actual_release_records=len(release),partition_seed=anchor['partition_seed'])
    if r==2:
        ix=anchor['w1_sampling'][0]['indices'];ta,tb,tq=[x[j] for x,j in zip([train,test,q],ix)]
        for actual,truth in zip(w[0],[ta,tb]):
            cost=cdist(truth,tq) if z_only else cost_matrix(truth,tq,'housing');ii,jj=linear_sum_assignment(cost)
            np.testing.assert_allclose(cost[ii,jj].mean(),actual,rtol=1e-11,atol=1e-12)
    if r<2 and not z_only:
        old=c.read(p.OLD/'diagnostics/boosted_residual'/f'{p.key(n,r)}.json')
        np.testing.assert_allclose([record['train_w1'],record['test_w1'],record['ct']],[old['train_w1'],old['test_w1'],old['ct_mean']],rtol=1e-11,atol=1e-12)
        assert record['tolerance_matches']==old['tolerance_matches']
    return record


def analyze_case(case):
    n,r=case;k=p.key(n,r);out=p.RUN/'analysis'/f'{k}.json';out.parent.mkdir(exist_ok=True)
    if out.exists():return c.read(out)
    start=time.time();spec=c.read(p.RUN/'analysis_manifest.json')[k];train,test,other=c.data(0,n,r)
    model=c.read(p.RUN/'models'/k/'complete.json');zmodel=c.read(p.RUN/'Z'/k/'complete.json')
    path=p.RUN/'models'/k/'draws.npz';arrays=np.load(path);q,release=arrays['generated'],arrays['release'];z=np.load(p.RUN/'Z'/k/'draws.npz')
    assert q.shape==(20000,5) and release.shape==(20*n,5)
    np.testing.assert_array_equal(q[:,2:],z['diagnostic']);np.testing.assert_array_equal(release[:,2:],z['release'])
    if r<2:
        old=c.read(p.OLD/'analysis/boosted_residual/cells'/f'{k}_m{20*n}.json')
        with np.load(p.OLD/'analysis/boosted_residual/cells'/f'{k}_m{20*n}.npz') as a:prediction=a['predictions'];np.testing.assert_array_equal(a['matrix'],release)
        assert old['target_beta']==spec['target_beta'] and old['analysis_seed']==spec['analysis_seed']
    else:
        px,py=cross_fitted_nuisance_predictions(TabularSample.from_matrix_xy_z(release),learner='hist_gradient_boosting',settings=PRIMARY_NUISANCE_SETTINGS,
            fold_seed=spec['analysis_seed'],learner_seed=spec['analysis_seed'],folds=5);prediction=np.column_stack((px,py))
    residual=release[:,:2]-prediction;beta=float((residual[:,0]@residual[:,1])/(residual[:,0]@residual[:,0]))
    replay=float(np.linalg.lstsq(residual[:,0,None],residual[:,1],rcond=None)[0][0]);np.testing.assert_allclose(beta,replay,rtol=1e-12,atol=1e-12)
    target=float(spec['target_beta'][0]);np.savez_compressed(out.with_suffix('.npz'),matrix=release,predictions=prediction)
    anchor=c.read(p.BASE/'diagnostics/joint_ddpm'/f'{k}.json')
    response_diag=diagnostics(n,r,train,test,other,q,release,anchor,False)
    z_diag=diagnostics(n,r,train[:,2:],test[:,2:],other[:,2:],q[:,2:],release[:,2:],anchor,True)
    for d,native in [(response_diag,model['native']),(z_diag,zmodel['native'])]:
        d['train_mse']=native['train_mse'];d['test_mse']=native['test_mse'];d['mse_gap_percent']=100*(d['test_mse']/d['train_mse']-1)
    response_diag['mse_kind']='Residual DDPM denoising MSE; OOF training residuals and held-out full-mean residuals'
    z_diag['mse_kind']='Marginal DDPM denoising MSE on real Z'
    geometry=c.read(p.RUN/'geometry'/f'n{n}.json');reference=np.load(p.BASE/'fidelity_references'/f'{k}.npz')['reference']
    cw=conditional_w1(reference,arrays['query_z'],arrays['conditional_draws'],train[:,2:].mean(0),train[:,2:].std(0),geometry)
    if r==2:
        weight=np.array([1.,1.,geometry['age_weight']]);sd=train[:,2:].std(0);loc=train[:,2:].mean(0)
        nn=NearestNeighbors(n_neighbors=128).fit((reference[:,2:]-loc)/sd*weight);index=nn.kneighbors((arrays['query_z'][:4]-loc)/sd*weight,return_distance=False)
        for j in range(4):
            cost=cdist(reference[index[j,:64],:2],arrays['conditional_draws'][j],metric='cityblock');ii,jj=linear_sum_assignment(cost)
            np.testing.assert_allclose(cost[ii,jj].mean(),cw['per_query_W1']['64'][j],rtol=1e-11,atol=1e-12)
    record=dict(g=0,dataset='housing',outcome=0,n=n,replication=r,m=20*n,method='conditional',estimate=[beta],target_beta=[target],
        difference=beta-target,mean_squared_coordinate_error=(beta-target)**2,release_seed=spec['release_seed'],analysis_seed=spec['analysis_seed'],
        release_source=str(path),release_file_sha256=c.sha(path),samples_sha256=c.sha(out.with_suffix('.npz')),selection_sha256=c.sha(p.RUN/'selections_frozen.json'),
        source_Z_model_sha256=zmodel['model_sha256'],source_response_model_sha256=model['model_sha256'],response_diagnostics=response_diag,Z_diagnostics=z_diag,
        raw_conditional_mean=model['raw_conditional_mean'],approximate_conditional_W1=cw,explicitly_reused_pilot_fit=r<2,seconds=time.time()-start)
    if r<2:np.testing.assert_allclose(record['estimate'],old['estimate'],rtol=1e-12,atol=1e-12)
    c.atomic(out,record);print('Full30 analyzed',n,r,round(beta,6),round(time.time()-start,1),flush=True)
    return record


def finish():
    from .housing_ddpm_full30_export import finish as export
    export()


initialize_evaluation()
