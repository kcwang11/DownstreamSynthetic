"""Held-out nearest-neighbor approximation of the user's A5a integral."""
import numpy as np
import ot
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors


def energy(neighbors,truth,scale):
    a=neighbors/scale;target=truth/scale
    first=np.linalg.norm(a-target[:,None,:],axis=2).mean(1)
    # Deterministic pairing estimates the spread term without a quadratic array.
    second=np.linalg.norm(a[:,:len(a[0])//2,:]-a[:,len(a[0])//2:2*(len(a[0])//2),:],axis=2).mean(1)
    return float(np.mean(first-.5*second))


def reference_geometry(reference,location,scale,seed=61027):
    """Choose geometry using only real construction-reference data, not a generator."""
    rows=[]
    for age in [.1,.3,1.]:
        weight=np.array([1.,1.,age]);z=(reference[:,2:]-location)/scale*weight
        for k in [32,64,128]:
            scores=[]
            for train,test in KFold(3,shuffle=True,random_state=seed).split(z):
                nn=NearestNeighbors(n_neighbors=k).fit(z[train])
                index=nn.kneighbors(z[test],return_distance=False)
                response_scale=reference[train,:2].std(0)
                neighbors=reference[train,:2][index]/response_scale
                truth=reference[test,:2]/response_scale
                first=np.linalg.norm(neighbors-truth[:,None,:],axis=2).mean(1)
                spread=np.array([cdist(values,values).mean() for values in neighbors])
                scores.append(float(np.mean(first-.5*spread)))
            rows.append(dict(age_weight=age,k=k,energy=float(np.mean(scores))))
    # Freeze age geometry; keep k64 as the comparable primary OT sample size.
    best=min(rows,key=lambda x:x['energy'])
    return dict(age_weight=best['age_weight'],primary_k=64,sensitivity_k=[32,64,128],CV=rows,
                explanation='Age weight selected by3-fold real-only conditional energy;all weights strictly positive. Primary k64 fixed across generator candidates;32/128 assess smoothing sensitivity.')


def conditional_w1(reference,query_z,generated,location,scale,geometry):
    """generated has shape(number of generated-Z queries,draws per query,2)."""
    assert generated.ndim==3 and generated.shape[0]==len(query_z) and generated.shape[2]==2
    weight=np.array([1.,1.,geometry['age_weight']]);a=(reference[:,2:]-location)/scale*weight
    b=(query_z-location)/scale*weight;ks=geometry['sensitivity_k']
    nn=NearestNeighbors(n_neighbors=max(ks)).fit(a);radius,index=nn.kneighbors(b)
    result={};per_query={}
    for k in ks:
        values=[];mass_a=np.full(k,1/k);mass_b=np.full(generated.shape[1],1/generated.shape[1])
        for i in range(len(query_z)):
            truth=reference[index[i,:k],:2]
            cost=cdist(truth,generated[i],metric='cityblock')
            distance,info=ot.emd2(mass_a,mass_b,cost,numItermax=1000000,numThreads=1,log=True)
            assert info['result_code']==1 and info['warning'] is None
            values.append(float(distance))
        result[str(k)]=float(np.mean(values));per_query[str(k)]=values
    k=geometry['primary_k']
    return dict(approx_A5a_W1=result[str(k)],neighbor_sensitivity=result,
        query_average_SE=float(np.std(per_query[str(k)],ddof=1)/np.sqrt(len(query_z))),
        query_count=len(query_z),generated_response_draws_per_query=generated.shape[1],reference_records=len(reference),
        reference_k=k,age_weight=geometry['age_weight'],mean_neighbor_radius=float(radius[:,k-1].mean()),
        p90_neighbor_radius=float(np.quantile(radius[:,k-1],.9)),max_neighbor_radius=float(radius[:,k-1].max()),
        per_query_W1=per_query,
        interpretation='Approximation using nearby held-out real response pairs,not population conditional W1 or verification of the A5a asymptotic rate. All queries drawn from the fitted Z model are retained,including sparse-reference regions. Query SE describes integration variation,not smoothing bias or reference-estimation error.')


def mean_scores(draws,truth,scale):
    """Squared error of the actual generated conditional mean, MC-variance corrected."""
    count=draws.shape[0]
    error=(draws-truth[None,:,:])/scale
    per=(error.sum(0)**2-(error**2).sum(0))/(count*(count-1))
    return per.mean(0),per
