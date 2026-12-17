import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized
from Simulations.real_data.constrained import tensor_hat_basis,adjacent_difference_matrix
from Simulations.nhanes_design.models import spline_basis


class Regression:
    def __init__(self,config,coef,diagnostics):self.config=config;self.coef=coef;self.diagnostics=diagnostics
    def predict(self,z):return np.asarray(basis(z,self.config)[0]@self.coef).ravel()
    def __call__(self,z):return torch.tensor(self.predict(z.numpy()),dtype=torch.float32)


def basis(z,config):
    k=config['intervals']
    if config['dataset']=='housing':
        difference,axes=adjacent_difference_matrix(k)
        return tensor_hat_basis(z,k),difference,axes
    return spline_basis(z,k)


def fit(z,y,config,max_iterations=10000,certify=True):
    design,difference,axes=basis(z,config);dimension=design.shape[1]
    divisor=1 if config['dataset']=='housing' else 4
    slope=np.asarray(config['bounds'])[axes]/(divisor*config['intervals'])
    # Tensor weights sum to1. NHANES has10 continuous terms, intercept,
    # and at most5 active categorical contrasts on its legal input domain.
    coefficient_bound=40. if config['dataset']=='housing' else 40./16
    constraint=sparse.vstack((difference,sparse.eye(dimension)),format='csr')
    limits=np.r_[slope,np.full(dimension,coefficient_bound)]
    gram=(design.T@design/len(z)+1e-6*sparse.eye(dimension)).tocsc()
    rhs=np.asarray(design.T@y).ravel()/len(z);ct=constraint.T.tocsr();ctc=(ct@constraint).tocsc()
    rho=.05;solve=factorized(gram+rho*ctc)
    coef=np.zeros(dimension);projected=np.zeros(len(limits));dual=projected.copy();converged=False
    for iteration in range(max_iterations):
        coef=solve(rhs+rho*(ct@(projected-dual)));value=constraint@coef;previous=projected.copy()
        projected=np.clip(value+dual,-limits,limits);dual+=value-projected
        primal=float(np.max(np.abs(value-projected)));dual_residual=float(np.max(np.abs(rho*(ct@(projected-previous)))))
        if primal<1e-5 and dual_residual<1e-5:converged=True;break
        if (iteration+1)%25==0:
            old=rho
            if dual_residual>10*max(primal,1e-12):rho=max(rho/2,1e-6)
            elif primal>10*max(dual_residual,1e-12):rho=min(rho*2,10.)
            if old!=rho:dual*=old/rho;solve=factorized(gram+rho*ctc)
    violation=float(np.maximum(np.abs(constraint@coef)-limits,0).max())
    if certify and (not converged or violation>2e-5):raise ValueError(f'Spline convergence/constraint failure: {iteration+1},{violation}')
    diagnostics=dict(iterations=iteration+1,converged=converged,max_constraint_violation=violation,
                     target_location=0.,target_scale=1.,dimension=dimension,
                     ridge=1e-6,prediction_bound=40.,bounds=config['bounds'])
    return Regression(config,coef,diagnostics)


def fit_fold(z,y,config,random_seed):
    fitted=fit(z,y,config)
    return fitted,fitted.diagnostics
