"""Separately regularized conditional means for the gated Remedy 1 repair."""
from dataclasses import dataclass
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,SplineTransformer


@dataclass
class SplineMean:
    continuous: int
    knots: int
    penalty: float
    interactions: bool

    def features(self,z):
        b=self.spline.transform(z[:,:self.continuous]);columns=[b,z[:,self.continuous:]]
        if self.interactions:
            width=b.shape[1]//self.continuous
            for j in range(self.continuous):
                for k in range(j):
                    columns.append((b[:,j*width:(j+1)*width,None]*b[:,None,k*width:(k+1)*width]).reshape(len(z),-1))
        return np.column_stack(columns)

    def fit(self,z,y):
        self.spline=SplineTransformer(n_knots=self.knots,degree=2,knots='uniform',include_bias=False,extrapolation='linear').fit(z[:,:self.continuous])
        self.regression=make_pipeline(StandardScaler(),Ridge(alpha=len(z)*self.penalty,solver='cholesky')).fit(self.features(z),y)
        return self

    def predict(self,z):return self.regression.predict(self.features(z))


def configurations(n):
    result=[dict(family='constant')]
    result += [dict(family='ridge',penalty=p) for p in [.01,.1]]
    result += [dict(family='spline',knots=4,penalty=p,interactions=i) for i in [False,True] for p in [.001,.01,.1]]
    result += [dict(family='boosted',max_iter=u,learning_rate=.03,max_leaf_nodes=3,min_samples_leaf=max(50,n//8),l2_regularization=100.) for u in [20,50,100]]
    result += [dict(family='boosted',max_iter=50,learning_rate=.03,max_leaf_nodes=3,min_samples_leaf=max(100,n//4),l2_regularization=1000.),
               dict(family='boosted',max_iter=100,learning_rate=.03,max_leaf_nodes=7,min_samples_leaf=max(100,n//10),l2_regularization=1000.)]
    return result


def build(config,n,continuous,seed):
    c=dict(config);family=c.pop('family')
    if family=='constant':return DummyRegressor(strategy='mean')
    if family=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=n*c['penalty'],solver='cholesky'))
    if family=='spline':return SplineMean(continuous,**c)
    if family=='boosted':return HistGradientBoostingRegressor(**c,early_stopping=False,random_state=seed)
    if family=='legacy':return HistGradientBoostingRegressor(**c,early_stopping=False,random_state=seed)
    raise ValueError(family)


def fit_means(matrix,configs,seed):
    k=2 if matrix.shape[1]==5 else 3;z=matrix[:,k:];continuous=3 if k==2 else 4;prediction=np.empty((len(matrix),k));means=[]
    for fold,(a,b) in enumerate(KFold(5,shuffle=True,random_state=seed).split(z)):
        for j,c in enumerate(configs):prediction[b,j]=build(c,len(a),continuous,(seed+17*fold+j)%2147483647).fit(z[a],matrix[a,j]).predict(z[b])
    for j,c in enumerate(configs):means.append(build(c,len(z),continuous,(seed+171+j)%2147483647).fit(z,matrix[:,j]))
    return means,matrix[:,:k]-prediction
