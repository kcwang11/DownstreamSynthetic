import numpy as np
import torch
from sklearn.model_selection import KFold
from Simulations.nhanes_design import context as nc
from Simulations.spline_frozen_extension.model import fit_fold
from real_data import coefficient, fit_groupsort

def spline_coefficient(matrix,g,k,params,fold_seed,config):
    m=len(matrix)
    spline=config["spline"]
    preds=np.empty((m,k))
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=fold_seed).split(matrix)):
        for j in range(k):
            model,_=fit_fold(matrix[a,k:],matrix[a,j],spline[j],nc.seed(1510,fold_seed,fold,j))
            # Original evaluation passes the covariates and predictions through float32 tensors.
            with torch.no_grad():
                preds[b,j]=model(torch.tensor(matrix[b,k:],dtype=torch.float32)).cpu().numpy()
    return coefficient(matrix,g,params,fold_seed,preds)

def network_coefficient(args,spec,matrix,g,k,params,fold_seed):
    predictions=fit_groupsort(args,spec,fold_seed,matrix,k)
    return coefficient(matrix,g,params,fold_seed,predictions)
