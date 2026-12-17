"""Original partition, copying statistic and recording tolerances."""
import warnings
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from .vendor.meehan_data_copying import data_copying_tests as authors, baselines as author_baselines

def partition(train,test,random_state):
    """Fit on T only; reduce cells if the paper's occupancy requirement fails.

    Start at k=5, used in the authors' moons experiment. Neither generated
    records nor C_T scores influence this input-preparation choice.
    """
    history=[]
    for cells in range(5,0,-1):
        km=KMeans(n_clusters=cells,n_init=10,random_state=random_state).fit(train)
        tlabels=km.labels_;plabels=km.predict(test)
        tcounts=np.bincount(tlabels,minlength=cells);pcounts=np.bincount(plabels,minlength=cells)
        history.append(dict(cells=cells,train_counts=tcounts.tolist(),test_counts=pcounts.tolist()))
        if min(tcounts.min(),pcounts.min())>=21:
            return km,tlabels,plabels,history
    raise ValueError('not enough records for populated reference partition')

def reference_score(train,test,generated,tlabels,plabels,qlabels):
    """Call the authors' implementation, including its continuity correction."""
    tau=20/len(generated)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Conversion of an array with ndim > 0',category=DeprecationWarning)
        warnings.filterwarnings('ignore',message='.*product.*deprecated',category=DeprecationWarning)
        score=float(authors.C_T(test,plabels,generated,qlabels,train,tlabels,tau))
        # The reference baseline assumes all labels appear in Q. Do not modify
        # it to repair that assumption: record missing-bin cases explicitly.
        if len(np.unique(qlabels))==len(np.unique(plabels)):
            over,under=author_baselines.binning_test(generated,qlabels,test,plabels)
        else:
            over=under=None
    if not np.isfinite(score):raise ValueError('nonfinite authors C_T')
    return dict(ct=score,ndb_over_fraction=None if over is None else float(over),
                ndb_under_fraction=None if under is None else float(under),
                represented_cells=int(np.sum(np.bincount(qlabels,minlength=int(tlabels.max())+1)>20)))
def physical(values, dataset, outcome):
    """Undo experiment scaling; activity returns to derived MET-minutes/week.

    Undoing clipping recovers only the clipped value, not the pre-clipping value.
    Categories are copied without rounding, thresholding, or decoding.
    """
    result = np.array(values, dtype=float, copy=True)
    if dataset == 'housing':
        transform = json.loads((ROOT / 'z_transform.json').read_text())
        lo, hi = np.array(transform['minimum']), np.array(transform['maximum'])
        result[:, 1] *= 100000  # sklearn stores the target in $100,000 units.
        result[:, 2:5] = result[:, 2:5] * (hi - lo) + lo
    else:
        scaling = json.loads((NHANES / 'cohort_manifest.json').read_text())['scaling']
        loc, scale = np.array(scaling['xy_location']), np.array(scaling['xy_scale'])
        which = [0, 1, 2 if outcome == 'hdl' else 3]
        result[:, :3] = result[:, :3] * scale[which] + loc[which]
        lo, hi = np.array(scaling['z_cont_min']), np.array(scaling['z_cont_max'])
        result[:, 3:7] = result[:, 3:7] * (hi - lo) + lo
        result[:, 6] = np.expm1(result[:, 6]) * 60
    if not np.isfinite(result).all():
        raise ValueError('nonfinite inverse transformation')
    return result

def radii(dataset, outcome, category=None):
    if dataset == 'housing':
        # Finest common public grids, including $14999/$500001 price codes.
        return np.array([.00005, .5, .005, .005, .5])
    # The exact cycle contrasts are the last five of the fourteen categories.
    # Baseline=2007; first contrast=2009; last four=2011 and later.
    early = not np.any(np.asarray(category)[-4:] == 1)
    return np.array([.005 if early else .05, .05,
                     .5 if outcome == 'hdl' else 1/6, .5, .005, .5, 2.])

def interval_mask(reference, queries, dataset, outcome, factor=1., price_radius=None):
    """At least one SAME reference row must meet EVERY numeric/category condition."""
    d = 5 if dataset == 'housing' else 7
    result = np.zeros(len(queries), dtype=bool)
    categories = np.unique(reference[:, d:], axis=0) if dataset == 'nhanes' else [np.empty(0)]
    for category in categories:
        ti = np.all(reference[:, d:] == category, axis=1)
        qi = np.all(queries[:, d:] == category, axis=1)
        if not qi.any():
            continue
        radius = radii(dataset, outcome, category) * factor
        if price_radius is not None:
            assert dataset == 'housing'
            radius[1] = price_radius
        origin = reference[ti, :d].mean(axis=0)
        a = (reference[ti, :d] - origin) / radius
        b = (queries[qi, :d] - origin) / radius
        distance, _ = cKDTree(a).query(b, k=1, p=np.inf, workers=1)
        # Only floating-point arithmetic guard; no data-dependent substantive radius.
        guard = 128 * np.finfo(float).eps * max(1., np.max(np.abs(a)), np.max(np.abs(b)))
        result[qi] = distance <= 1. + guard
    return result
